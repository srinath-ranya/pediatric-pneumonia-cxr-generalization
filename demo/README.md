# Where are the lungs? A local demo of pedlung 🫁

Drop a child's chest X-ray into a web page and watch **pedlung** outline both lungs, check its own answer and show
the file properties that can give a dataset's labels away. The page runs in your browser and the model runs on
your own laptop or server: no cloud, no account, nothing uploaded anywhere else.

> **Research demo, not a medical device.** It outlines lungs; it does not diagnose anything. Do not use it for
> decisions about a patient.

You get:

- the X-ray with both lung outlines and the lung box drawn on it, with a switch to flick them on and off;
- the lung area (both lungs, and right and left separately) as a share of the image;
- pedlung's self-checks: two lungs found, one piece each, on the expected sides, a plausible area, and the same
  answer on slightly altered copies of the image;
- the file's properties (format, size, bytes per pixel and more), with a note on why they matter;
- two sample films to try if you have no X-ray to hand.

## What you need

| | Laptop or desktop | Server (Linux, shared machine, cloud VM) |
| --- | --- | --- |
| Operating system | Windows 10/11, macOS 12+ or Linux | Any Linux that runs PyTorch |
| Python | 3.10 or newer | 3.10 or newer |
| PyTorch | 2.x with torchvision; the CPU-only build is enough | 2.x with torchvision; CPU or CUDA |
| GPU | Not needed | Optional; used automatically if PyTorch sees one |
| Memory (RAM) | 2 GB free (the demo uses about 0.8 GB) | 2 GB free |
| Disk | About 1–1.5 GB: PyTorch CPU build plus 98 MB of weights | Same; a CUDA build of PyTorch needs about 3 GB |
| Browser | Any current Chrome, Edge, Firefox or Safari | On your own computer, through an SSH tunnel (below) |
| Network | Only to install packages and download the weights once | Same; plus SSH access to the server |

**How fast is it?** Measured on our laptop (Intel Core i7-13650HX, NVIDIA RTX 4060 Laptop GPU, PyTorch 2.5.1). Your numbers will
differ.

| | Per X-ray, with self-checks | Model loading at start |
| --- | --- | --- |
| CPU, 4 threads | about 0.2 s | about 3.5 s |
| CPU, 1 thread | about 0.6 s | about 3.5 s |
| GPU (RTX 4060 Laptop) | about 0.08 s, using 0.2 GB of GPU memory | about 3.5 s |

A modest laptop is plenty. Images of any size are accepted up to 60 MB per file: PNG, JPEG, TIFF, BMP, 16-bit PNG,
and DICOM (with `pydicom`).

## Set it up (once)

From the top folder of this repository:

```bash
# 1. PyTorch. Skip this step if you already have it.
#    CPU only (smallest, works everywhere):
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
#    With an NVIDIA GPU, use the command for your CUDA version from https://pytorch.org/get-started/locally/

# 2. The segmenter package (adds numpy, pillow and scipy if missing)
pip install -e pedlung

# 3. Optional: DICOM support
pip install pydicom
```

4. **Weights.** Download `pedlung_v0.1_seed0.pt` (98 MB) from this repository's
   [release v0.2](https://github.com/srinath-ranya/pediatric-pneumonia-cxr-generalization/releases/tag/v0.2)
   ([direct download](https://github.com/srinath-ranya/pediatric-pneumonia-cxr-generalization/releases/download/v0.2/pedlung_v0.1_seed0.pt))
   and put it in
   `pedlung/weights/`. pedlung checks the file against `pedlung/weights/SHA256SUMS` when it loads. If you keep it
   elsewhere, pass `--weights PATH` when you start the demo.

We suggest a fresh virtual environment (`python -m venv .venv` or a conda environment), so these packages do not
change anything else on your machine.

## Run it on your own computer

```bash
python demo/app.py
```

After a few seconds your browser opens at <http://127.0.0.1:8765>. Drop an X-ray on the page, or press one of the
sample buttons. Press **Ctrl+C** in the terminal to stop.

## Run it on a server

The demo has **no password and no encryption**, so keep it listening only on the server itself (the default) and
reach it through an SSH tunnel. The images then travel inside your encrypted SSH connection.

On the server:

```bash
python demo/app.py --no-browser            # add --device cuda to insist on the GPU
```

On your own computer, open the tunnel and leave that terminal open:

```bash
ssh -N -L 8765:127.0.0.1:8765 you@your-server
```

Then open <http://127.0.0.1:8765> in your own browser. Windows 10 and 11 include `ssh` in PowerShell. To keep the
demo running after you log out of the server, start it inside `tmux` or `screen`.

**Opening it to a network (`--host`).** `python demo/app.py --host 0.0.0.0` makes the demo reachable by anyone who
can reach that port. Do this only on a network you trust, never on the open internet, and remember that it serves
whoever connects. If several people need it, put it behind a web server that adds a login and HTTPS (for example
nginx or Caddy with basic authentication), and allow uploads of at least 60 MB there. One image is processed at a
time; others wait their turn.

## Options

| Option | What it does | Default |
| --- | --- | --- |
| `--port 9000` | Use another port (for example if 8765 is taken) | 8765 |
| `--device cpu` or `--device cuda` | Force CPU or GPU | GPU if PyTorch sees one, else CPU |
| `--weights PATH` | Where the weights file is | `pedlung/weights/pedlung_v0.1_seed0.pt` |
| `--no-browser` | Do not open a browser (use on servers) | opens one |
| `--host ADDRESS` | Address to listen on; see the warning above | `127.0.0.1` (this computer only) |

## Privacy

- Images are processed in memory and dropped after each answer. Nothing is written to disk, and nothing is logged
  (not even file names or addresses).
- The page loads nothing from the internet: no fonts, scripts or trackers. It works offline.
- With the default settings, only the computer the demo runs on can reach it.

## If something goes wrong

| What you see | What to do |
| --- | --- |
| `Could not import pedlung` | Run `pip install -e pedlung` from the repository's top folder, in the same Python environment. |
| `pedlung weights not found` | Put `pedlung_v0.1_seed0.pt` in `pedlung/weights/`, or pass `--weights PATH`. |
| `Could not listen on 127.0.0.1:8765` | The demo is already running, or something else uses the port: try `--port 8766`. |
| "This is a DICOM file. Reading DICOM needs pydicom" | `pip install pydicom` |
| The page waits, then says "No answer from the demo program" | Check that the terminal still shows the demo running. Some antivirus "web shields" stall connections to local programs. The page retries once, and the demo keeps its answers small (a few KB) to avoid this. If it keeps happening, allow `127.0.0.1` in the antivirus settings or try another browser. |
| A self-check fails | The image may not be a frontal chest X-ray, may be rotated, or may be unusual. Treat that outline with suspicion. |
| The outline looks wrong on an adult X-ray | pedlung was trained on children aged 1 to 5. On adults it has not been checked against human-drawn outlines (the model card reports only its self-check pass rates there). |

## What it is and what it is not

pedlung is a U-Net (ResNet-34 encoder, 24 million parameters) trained on 4,176 children's X-rays from the Kermany
dataset, with human-reviewed lung outlines from V7 Labs. On 618 held-out films it matches those outlines with a
median Dice of 0.97, against 0.92 for the adult-trained TorchXRayVision segmenter. Its outlines include the heart
shadow and the lung behind it, because that is how the training outlines were drawn. Read
[pedlung/MODEL_CARD.md](../pedlung/MODEL_CARD.md) for the full evaluation and its limits.

## Licences

- Demo code: MIT (see [LICENSE](../LICENSE)).
- pedlung weights: CC BY 4.0 (see [pedlung/WEIGHTS_LICENSE.md](../pedlung/WEIGHTS_LICENSE.md)).
- Sample films in `samples/`: Kermany et al. (2018), CC BY 4.0; see [samples/README.md](samples/README.md).
