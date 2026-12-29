#!/bin/bash
# External evaluation on IQ-OTH/NCCD (D-029, protocol docs/external_eval_protocol.md): normal (negative) vs malignant
# (positive), benign reported separately; groups = slice-order case segments; slice and case level.
set -e
cd "$(dirname "$0")/.."
PY=/c/ProgramData/anaconda3/envs/AI-ML/python.exe
OUT=reports/iqoth_eval_20261124
mkdir -p $OUT runs/final/pred
MAP="malignant=positive,normal=negative,benign=report"
for tag in ghm56_cnns sym4_56_cnns_e200 ghm2_28_cnn ghm2_28_cnns resnet50_s6 mnv3s_s6_e100; do
  runs=$(ls -d runs/final/*_${tag}_s0 runs/final/*_${tag}_s100 runs/final/*_${tag}_s200)
  $PY -W ignore -m lcrp.predict --runs $runs --manifest splits/iqoth_eval_manifest.csv \
      --root datasets/IQ-OTH-NCCD --out runs/final/pred/iqoth_$tag
done
for tag in ghm56_cnns sym4_56_cnns_e200 ghm2_28_cnn ghm2_28_cnns resnet50_s6 mnv3s_s6_e100; do
  d=runs/final/pred/iqoth_$tag
  cmp=""
  case $tag in resnet50_s6|mnv3s_s6_e100) ;; *) cmp="--compare runs/final/pred/iqoth_resnet50_s6/pred_ensemble.csv";; esac
  $PY -W ignore -m lcrp.evaluate --pred $d/pred_ensemble.csv --seed-preds $(ls $d/pred_2*.csv) --task normal_vs_cancer \
      --label-map $MAP --group-col group --patient-col group --prior-from $(ls -d runs/final/*_${tag}_s0) $cmp \
      --title "IQ-OTH/NCCD: $tag" --out $OUT/$tag > /dev/null
  echo "evaluated $tag"
done
echo DONE
