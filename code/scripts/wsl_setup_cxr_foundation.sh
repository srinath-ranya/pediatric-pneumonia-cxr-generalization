#!/usr/bin/env bash
# WSL Ubuntu 24.04 environment for CXR Foundation (D-129). RUN BY THE OWNER INSIDE WSL; Claude does not run this.
#
# What it does: one Python venv, ~/wavescreen-tf, used only for scripts/fm_cxrf_feats.py. Nothing is installed into
# Ubuntu's system Python, the existing ~/MasterClass_AI/aimc venv, or any Windows environment. Model weights are not
# downloaded here: they were downloaded on Windows into models/ on E: (scripts/fm_google_download.py).
#
# Versions: TensorFlow 2.22.1 (+ NVIDIA CUDA/cuDNN pip wheels) and tensorflow-text 2.22.0 were resolved by a pip
# dry run inside WSL on 2026-12-27 (34 packages); tensorflow-hub 0.16.1, tf-keras 2.22.0 and pypng 0.20220715.0 by a
# dry run on Windows against the same TensorFlow version. The GPU driver comes from Windows (581.86 seen in WSL).
#
# Run the steps one by one (copy-paste), or:  bash scripts/wsl_setup_cxr_foundation.sh
set -euo pipefail

# 1. venv support for Ubuntu's Python 3.12 (asks for your sudo password)
sudo apt update
sudo apt install -y python3.12-venv

# 2. the environment
python3 -m venv ~/wavescreen-tf
source ~/wavescreen-tf/bin/activate
python -m pip install --upgrade pip

# 3. packages (pinned)
pip install "tensorflow[and-cuda]==2.22.1" "tensorflow-text==2.22.0" "tensorflow-hub==0.16.1" "tf-keras==2.22.0" \
            "pypng==0.20220715.0"
# tensorflow_hub 0.16.1 imports pkg_resources, which new venvs (Python 3.12+) lack and setuptools >= 81 dropped
# (added 2026-12-27 after the owner's import check failed with "No module named 'pkg_resources'")
pip install "setuptools<81"
pip check

# 4. checks: TensorFlow sees the GPU, the weights and inputs on E: are readable
python -c "import tensorflow as tf, tensorflow_text, tensorflow_hub; print('TF', tf.__version__); print('GPU', tf.config.list_physical_devices('GPU'))"
ls $WAVESCREEN_DATA/models/hf/hub/models--google--cxr-foundation/snapshots/

# 5. then, from the project folder (results are written to runs/ on E:):
cd /path/to/this/repository
python scripts/fm_cxrf_feats.py inspect               # prints the model signatures and the five input sets
python scripts/fm_cxrf_feats.py text                  # 6 prompt embeddings (downloads the BERT tokenizer to models/tfhub)
python scripts/fm_cxrf_feats.py images --limit 200    # timing trial; prints s/image and the estimated full run
# python scripts/fm_cxrf_feats.py images             # full run: all 74,298 images, resumable (run after the trial)
