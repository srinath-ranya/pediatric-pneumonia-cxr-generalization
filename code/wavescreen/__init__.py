"""WaveScreen wavelet-input models (step 3): fixed wavelet front-ends + small backbones.

The front-end takes the same 3x224x224 ImageNet-normalised tensor as every other model in lcrp, recovers the grayscale
image and applies a fixed (non-trainable) wavelet transform, so lcrp.cv, lcrp.cv_report and lcrp.measure work
unchanged and the transform's cost is part of every FLOP and latency number.
"""
