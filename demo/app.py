"""pedlung local demo: outline the lungs on a pediatric chest X-ray, in your browser, on your own computer.

    python demo/app.py                         # opens http://127.0.0.1:8765 in your browser
    python demo/app.py --port 9000 --no-browser
    python demo/app.py --device cpu            # force CPU (default: GPU if PyTorch sees one)
    python demo/app.py --weights D:/models/pedlung_v0.1_seed0.pt

By default the server listens only on 127.0.0.1, so only this computer can reach it. On a remote server, keep that
default and use an SSH tunnel (see demo/README.md). Images are processed in memory and never saved, logged or sent
anywhere. Requirements and setup: demo/README.md. Research use only: not a medical device.

Design note: answers are kept small (a few KB). When the browser can show the file itself, the page displays your own
file and the server returns only a transparent outline layer and the numbers; a server-made preview is sent only for
files a browser cannot show (DICOM, most TIFFs). Some antivirus "web shields" stall large local HTTP answers.
"""
from __future__ import annotations

import argparse
import base64
import io
import json
import re
import sys
import threading
import urllib.parse
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

HERE = Path(__file__).resolve().parent
SAMPLES = HERE / "samples"
MAX_BYTES = 60 * 1024 * 1024
OUTLINE_SIDE = 1000   # outline layer size (longest side, pixels); the browser scales it to the displayed film
PREVIEW_SIDE = 640    # server-made preview for DICOM/TIFF (longest side, pixels)
BLUE, GREY = (0, 114, 178), (156, 163, 175)


def load_segmenter(device=None, weights=None):
    try:
        import pedlung
    except ImportError:
        sys.path.insert(0, str(HERE.parent / "pedlung"))
        try:
            import pedlung
        except ImportError as e:
            sys.exit(f"Could not import pedlung ({e}). Install it first: pip install -e pedlung  (see demo/README.md)")
    try:
        return pedlung, pedlung.load(weights=weights, device=device)
    except FileNotFoundError as e:
        sys.exit(f"pedlung weights not found ({e}). Download pedlung_v0.1_seed0.pt from the repository's release page "
                 "into pedlung/weights/, or pass --weights PATH (see demo/README.md).")


def read_upload(data: bytes, name: str):
    """Bytes -> (float image in [0, 1], file properties, is_dicom). DICOM is recognised by its 'DICM' marker."""
    import numpy as np
    from pedlung.predict import read_image
    props = {"file name": name, "file size (bytes)": len(data)}
    if len(data) > 132 and data[128:132] == b"DICM":
        try:
            import pydicom
        except ImportError:
            raise ValueError("This is a DICOM file. Reading DICOM needs pydicom: pip install pydicom") from None
        d = pydicom.dcmread(io.BytesIO(data))
        a = d.pixel_array.astype(np.float32)
        if a.ndim != 2:
            raise ValueError("This DICOM holds more than one 2-D image (a series or colour data); use a single X-ray.")
        if getattr(d, "PhotometricInterpretation", "") == "MONOCHROME1":
            a = a.max() - a
        props.update({"format": "DICOM", "colour": "greyscale", "bit depth": int(getattr(d, "BitsStored", 16))})
        img, dicom = read_image(a), True
    else:
        from PIL import Image, ImageOps
        try:
            im = Image.open(io.BytesIO(data))
            im.load()
        except Exception:
            raise ValueError("This does not look like an image file (PNG, JPEG, TIFF, BMP or DICOM).") from None
        props.update({"format": (im.format or "?").upper(),
                      "colour": "colour" if im.mode in ("RGB", "RGBA", "P", "CMYK") else "greyscale",
                      "bit depth": 16 if im.mode.startswith("I;16") else 32 if im.mode in ("I", "F") else 8})
        im = ImageOps.exif_transpose(im)  # browsers rotate by the EXIF tag too, so the outline lines up with the view
        img, dicom = read_image(im), False
    h, w = img.shape
    props.update({"width (px)": w, "height (px)": h, "aspect ratio (w/h)": round(w / h, 3),
                  "bytes per pixel": round(len(data) / (w * h), 3)})
    return img, props, dicom


def _b64(im, fmt, **kw) -> str:
    buf = io.BytesIO()
    im.save(buf, fmt, **kw)
    return base64.b64encode(buf.getvalue()).decode()


def outline_layer(shape, res) -> str:
    """Transparent PNG (base64) with both lung outlines in blue and the lung box in grey; usually 2-4 KB."""
    import numpy as np
    from PIL import Image, ImageDraw
    from scipy.ndimage import binary_dilation, binary_erosion
    h, w = shape
    s = min(1.0, OUTLINE_SIDE / max(h, w))
    W, H = max(1, round(w * s)), max(1, round(h * s))
    t = max(1, round(max(W, H) / 400))
    lay = np.zeros((H, W), np.uint8)
    for m in (res.right_lung, res.left_lung):
        mm = np.asarray(Image.fromarray(m.astype(np.uint8) * 255).resize((W, H), Image.NEAREST)) > 0
        lay[binary_dilation(mm & ~binary_erosion(mm), iterations=t)] = 1
    out = Image.fromarray(lay, "P")
    out.putpalette([0, 0, 0, *BLUE, *GREY])
    if res.lung_box:
        x0, y0, x1, y1 = (v * s for v in res.lung_box)
        ImageDraw.Draw(out).rectangle([x0, y0, x1, y1], outline=2, width=max(1, t // 2))
    return _b64(out, "PNG", transparency=0, optimize=True)


def preview_jpeg(img) -> str:
    import numpy as np
    from PIL import Image
    h, w = img.shape
    s = min(1.0, PREVIEW_SIDE / max(h, w))
    im = Image.fromarray((np.clip(img, 0, 1) * 255).astype(np.uint8)).resize((max(1, round(w * s)), max(1, round(h * s))),
                                                                            Image.LANCZOS)
    return _b64(im, "JPEG", quality=80, optimize=True)


QC_TEXT = {"C1_both_lungs": "Two lungs found", "C2_one_piece": "Each lung is one piece",
           "C3_sides": "Lungs on the expected sides", "C4_area": "Lung area in a plausible range",
           "consistency": "Same answer on slightly changed copies of the image", "ok": "All checks passed"}


class Handler(BaseHTTPRequestHandler):
    seg = None
    lock = threading.Lock()  # one image at a time: keeps memory flat when several tabs send images at once

    def log_message(self, fmt, *args):  # keep the terminal quiet: no file names or addresses logged
        pass

    def _send(self, code, body: bytes, ctype: str):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        self.wfile.write(body)

    def _json(self, code, obj):
        self._send(code, json.dumps(obj).encode(), "application/json")

    def do_GET(self):
        if self.path in ("/", "/index.html"):
            return self._send(200, (HERE / "index.html").read_bytes(), "text/html; charset=utf-8")
        m = re.fullmatch(r"/samples/([A-Za-z0-9_.-]+\.jpe?g)", self.path)
        if m and (SAMPLES / m.group(1)).is_file():
            return self._send(200, (SAMPLES / m.group(1)).read_bytes(), "image/jpeg")
        self._send(404, b"not found", "text/plain")

    def do_POST(self):
        if self.path != "/segment":
            return self._send(404, b"not found", "text/plain")
        try:
            n = int(self.headers.get("Content-Length", 0))
        except ValueError:
            n = 0
        if n <= 0 or n > MAX_BYTES:
            return self._json(413, {"error": "The file is empty or larger than 60 MB."})
        data = self.rfile.read(n)
        name = urllib.parse.unquote(self.headers.get("X-File-Name", "image"))[:200]
        want_preview = self.headers.get("X-Want-Preview", "1") == "1"
        try:
            img, props, dicom = read_upload(data, name)
            with self.lock:
                res = self.seg.predict(img, qc=True)
            qc = []
            for k, label in QC_TEXT.items():
                v = res.qc.get(k)
                if v is None:
                    continue
                passed = bool(v >= 0.9) if k == "consistency" else bool(v)
                qc.append({"check": label, "passed": passed, "value": round(float(v), 3) if k == "consistency" else None})
            body = {"outline": outline_layer(img.shape, res), "qc": qc, "properties": props,
                    "lung_area_percent": round(100 * float((res.right_lung | res.left_lung).mean()), 1),
                    "right_lung_percent": round(100 * float(res.right_lung.mean()), 1),
                    "left_lung_percent": round(100 * float(res.left_lung.mean()), 1)}
            if want_preview or dicom:
                body["preview"] = preview_jpeg(img)
            self._json(200, body)
        except ValueError as e:
            self._json(400, {"error": str(e)})
        except Exception as e:
            self._json(500, {"error": f"Processing failed ({type(e).__name__}). Is this a chest X-ray image?"})


def main() -> int:
    ap = argparse.ArgumentParser(description="pedlung local demo (research use only)")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--host", default="127.0.0.1",
                    help="address to listen on (default 127.0.0.1 = this computer only). Anything else exposes the demo "
                         "to your network with no password and no encryption: see demo/README.md")
    ap.add_argument("--device", choices=["cpu", "cuda"], help="default: cuda if PyTorch sees a GPU, else cpu")
    ap.add_argument("--weights", help="path to pedlung_v0.1_seed0.pt (default: pedlung/weights/)")
    ap.add_argument("--no-browser", action="store_true")
    a = ap.parse_args()
    print("loading pedlung (a few seconds)...", flush=True)
    _, Handler.seg = load_segmenter(a.device, a.weights)
    try:
        srv = ThreadingHTTPServer((a.host, a.port), Handler)
    except OSError as e:
        sys.exit(f"Could not listen on {a.host}:{a.port} ({e}). Is the demo already running? Try --port 8766.")
    local = a.host in ("127.0.0.1", "localhost", "::1")
    url = f"http://{'127.0.0.1' if local else a.host}:{a.port}"
    print(f"pedlung demo running at {url}  (model on {Handler.seg.device}; press Ctrl+C to stop)", flush=True)
    if not local:
        print("WARNING: listening on a network address. Anyone who can reach this port can send images to it; there is "
              "no password and no encryption. Prefer the default host and an SSH tunnel (demo/README.md).", flush=True)
    if not a.no_browser and local:
        threading.Timer(1.0, lambda: webbrowser.open(url)).start()
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("\nstopped")
    return 0


if __name__ == "__main__":
    sys.exit(main())
