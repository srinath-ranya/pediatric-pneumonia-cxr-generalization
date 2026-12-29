#!/bin/bash
# Second use of the Kaggle test split (D-031): resize controls and paired wavelet-vs-resize differences.
set -e
cd "$(dirname "$0")/.."
PY=/c/ProgramData/anaconda3/envs/AI-ML/python.exe
OUT=reports/test_eval_20261124
for tag in resize56_cnns resize28_cnn resize28_cnns; do
  runs=$(ls -d runs/final/*_${tag}_s0 runs/final/*_${tag}_s100 runs/final/*_${tag}_s200)
  $PY -W ignore -m lcrp.predict --runs $runs --manifest splits/kaggle_orig_clean_test_manifest.csv \
      --root datasets/Kaggle-orig-clean --out runs/final/pred/kaggle_test_$tag
  d=runs/final/pred/kaggle_test_$tag
  $PY -W ignore -m lcrp.evaluate --pred $d/pred_ensemble.csv --seed-preds $(ls $d/pred_2*.csv) --task kaggle4 \
      --group-col group --prior-from $(ls -d runs/final/*_${tag}_s0) --title "Kaggle test split: $tag (control)" --out $OUT/$tag > /dev/null
  echo "evaluated $tag"
done
for pair in "ghm56_cnns resize56_cnns" "sym4_56_cnns_e200 resize56_cnns" "ghm2_28_cnn resize28_cnn" "ghm2_28_cnns resize28_cnns"; do
  set -- $pair
  $PY -W ignore -m lcrp.evaluate --pred runs/final/pred/kaggle_test_$1/pred_ensemble.csv --task kaggle4 --group-col group \
      --prior-from $(ls -d runs/final/*_${1}_s0) --compare runs/final/pred/kaggle_test_$2/pred_ensemble.csv \
      --title "Kaggle test split: $1 vs $2" --out $OUT/${1}_vs_$2 > /dev/null
  echo "compared $1 vs $2"
done
echo DONE
