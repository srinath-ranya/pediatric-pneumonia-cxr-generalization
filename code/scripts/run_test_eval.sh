#!/bin/bash
# One-time evaluation of the frozen models on the untouched Kaggle-orig-clean test split (D-028, protocol
# docs/external_eval_protocol.md). Writes runs/final/pred/kaggle_test_<tag>/ and reports/test_eval_20261124/<tag>.md.
set -e
cd "$(dirname "$0")/.."
PY=/c/ProgramData/anaconda3/envs/AI-ML/python.exe
OUT=reports/test_eval_20261124
mkdir -p $OUT runs/final/pred
for tag in ghm56_cnns sym4_56_cnns_e200 ghm2_28_cnn ghm2_28_cnns resnet50_s6 mnv3s_s6_e100; do
  runs=$(ls -d runs/final/*_${tag}_s0 runs/final/*_${tag}_s100 runs/final/*_${tag}_s200)
  $PY -W ignore -m lcrp.predict --runs $runs --manifest splits/kaggle_orig_clean_test_manifest.csv \
      --root datasets/Kaggle-orig-clean --out runs/final/pred/kaggle_test_$tag
done
for tag in ghm56_cnns sym4_56_cnns_e200 ghm2_28_cnn ghm2_28_cnns resnet50_s6 mnv3s_s6_e100; do
  d=runs/final/pred/kaggle_test_$tag
  prior=$(ls -d runs/final/*_${tag}_s0)
  cmp=""
  case $tag in resnet50_s6|mnv3s_s6_e100) ;; *) cmp="--compare runs/final/pred/kaggle_test_resnet50_s6/pred_ensemble.csv";; esac
  $PY -W ignore -m lcrp.evaluate --pred $d/pred_ensemble.csv --seed-preds $(ls $d/pred_2*.csv) --task kaggle4 \
      --group-col group --prior-from $prior $cmp --title "Kaggle test split: $tag" --out $OUT/$tag > /dev/null
  echo "evaluated $tag"
done
for tag in ghm56_cnns sym4_56_cnns_e200 ghm2_28_cnn ghm2_28_cnns; do
  $PY -W ignore -m lcrp.evaluate --pred runs/final/pred/kaggle_test_$tag/pred_ensemble.csv --task kaggle4 --group-col group \
      --prior-from $(ls -d runs/final/*_${tag}_s0) --compare runs/final/pred/kaggle_test_mnv3s_s6_e100/pred_ensemble.csv \
      --title "Kaggle test split: $tag vs MobileNetV3-Small" --out $OUT/${tag}_vs_mnv3s > /dev/null
  echo "compared $tag vs mnv3s"
done
echo DONE
