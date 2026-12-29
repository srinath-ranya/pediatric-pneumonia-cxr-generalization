"""Distillation from the fine-tuned vision transformers, then INT8 (D-046). Same rules as scripts/pcxr_distill.py
(D-043: loss, temperature, recipe, scoring), with these settings fixed before any run:
  Teacher   the three D-044 vision transformers with the highest validation macro AUC (seed mean), 3 seeds each,
            logits averaged over the 9 networks.
  Students  DeiT-Tiny (image 224; transformer student, D-044 transformer recipe), MobileNetV3-Small (image 224) and
            ResNet-18 (image 112; the INT8-friendly CNN of D-043). Plain counterparts: the D-040/D-044 runs.
  INT8      static post-training for the CNN students (D-043 recipe), dynamic Linear INT8 for DeiT-Tiny (D-045).

    python scripts/pcxr_distill_vit.py teacher | train | quantize | report
Outputs: runs/pcxr/distill_vit/, reports/pcxr_distill_vit_<stamp>.md (+ .json).
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pcxr_distill as d  # noqa: E402
import pcxr_finetune as f  # noqa: E402

d.OUT = f.ROOT / "runs" / "pcxr" / "distill_vit"
d.BIG = tuple(e for e in f.EXPS if f.is_vit(e))
d.STUDENTS = ("deit_tiny-img224", "mobilenet_v3_small-img224", "resnet18-img112")
d.INT8_EXTRA = ()
d.TITLE_TAG, d.REPORT_PREFIX = "D-046, transformer teacher", "pcxr_distill_vit"

if __name__ == "__main__":
    d.main()
