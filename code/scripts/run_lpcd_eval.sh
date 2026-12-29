#!/bin/bash
# External evaluation on Lung-PET-CT-Dx (D-029, protocol docs/external_eval_protocol.md incl. its Lung-PET-CT-Dx
# addendum): task cancer3 (A/E/G, B excluded), groups = TCIA patients, slice and patient level.
# Lung window primary, mediastinal window sensitivity. Comparisons (lung only): wavelet - ResNet-50, wavelet - resize.
set -e
cd "$(dirname "$0")/.."
PY=/c/ProgramData/anaconda3/envs/AI-ML/python.exe
ROOT=<data>/Lung-PET-CT-Dx/png
OUT=reports/lpcd_eval_20261124
mkdir -p $OUT runs/final/pred
MAP="A=adenocarcinoma,E=large_cell,G=squamous_cell,B=exclude"
TAGS="ghm56_cnns sym4_56_cnns_e200 ghm2_28_cnn ghm2_28_cnns resnet50_s6 mnv3s_s6_e100 resize56_cnns resize28_cnn resize28_cnns"
for win in lung mediastinal; do
  for tag in $TAGS; do
    runs=$(ls -d runs/final/*_${tag}_s0 runs/final/*_${tag}_s100 runs/final/*_${tag}_s200)
    $PY -W ignore -m lcrp.predict --runs $runs --manifest splits/lpcd_manifest.csv \
        --root $ROOT/$win --out runs/final/pred/lpcd_${win}_$tag
    echo "predicted $win $tag"
  done
done
ctrl() { case $1 in ghm56_cnns|sym4_56_cnns_e200) echo resize56_cnns;; ghm2_28_cnn) echo resize28_cnn;;
         ghm2_28_cnns) echo resize28_cnns;; esac; }
for win in lung mediastinal; do
  for tag in $TAGS; do
    d=runs/final/pred/lpcd_${win}_$tag
    $PY -W ignore -m lcrp.evaluate --pred $d/pred_ensemble.csv --seed-preds $(ls $d/pred_2*.csv) --task cancer3 \
        --label-map $MAP --group-col group --patient-col group --prior-from $(ls -d runs/final/*_${tag}_s0) \
        --title "Lung-PET-CT-Dx ($win window): $tag" --out $OUT/${win}_$tag > /dev/null
    c=$(ctrl $tag)
    if [ $win = lung ] && [ -n "$c" ]; then
      for ref in resnet50_s6 $c; do
        $PY -W ignore -m lcrp.evaluate --pred $d/pred_ensemble.csv --task cancer3 --label-map $MAP --group-col group \
            --patient-col group --prior-from $(ls -d runs/final/*_${tag}_s0) \
            --compare runs/final/pred/lpcd_lung_$ref/pred_ensemble.csv \
            --title "Lung-PET-CT-Dx (lung): $tag vs $ref" --out $OUT/lung_${tag}_vs_$ref > /dev/null
      done
    fi
    echo "evaluated $win $tag"
  done
done
echo DONE
