# The shortcut test

**In one sentence:** it checks whether the labels in an image dataset can be predicted from the files themselves
(image size, file size, compression, colour format) without looking at what the images show.

## Why this matters

A model learns whatever separates the classes in its training data. If, in your dataset, the pneumonia X-rays are
smaller images than the normal ones, a model can learn "small image means pneumonia". It will then score very well on
that dataset, and fail on X-rays from anywhere else, where image size has nothing to do with the diagnosis. This is
called **shortcut learning**, and it is one of the most common reasons medical imaging models look better in papers than
in practice.

Shortcuts like this are invisible when you look at the images. They only show up when you test for them. This tool does
that test in a minute or two, before you train anything.

## What it does

1. Reads, for every image, **file properties only**: width, height, aspect ratio, pixel count, file size, bytes per
   pixel (how strongly the image is compressed), colour or greyscale, bit depth and file format. It does not look at
   the picture.
2. Trains a simple classifier (a random forest) to predict the label from those properties, and scores every image
   with a model that did not see it (5-fold cross-validation), or, if you give a separate test folder, trains on one
   folder and scores the other.
3. Also scores **each property on its own**: for example, "does width alone separate the classes?"
4. Reports the results as **AUC**, with 95% confidence intervals, and a verdict.

**AUC** is a number between 0.5 and 1. 0.5 means the file properties tell you nothing about the label (what you want);
1.0 means they predict it perfectly (a serious shortcut). As a guide: 0.6 is a noticeable signal, 0.7 a strong one.

## How to run it

You need Python 3.9 or newer with `numpy`, `pillow` and `scikit-learn` (`pip install numpy pillow scikit-learn`), and
`pydicom` if your images are DICOM files. Arrange your images with one folder per class:

```
my_dataset/
  normal/      image001.png, image002.png, ...
  pneumonia/   image101.png, ...
```

Then:

```bash
python tools/shortcut_test.py my_dataset
```

Useful options:

| Option | What it does |
| --- | --- |
| `--test other_folder` | Train on `my_dataset`, score `other_folder` (for example your train and test splits). |
| `--merge pneumonia=bacterial,viral` | Combine classes before testing. |
| `--positive pneumonia` | Score this class against all others (otherwise every class is scored in turn). |
| `--group-regex "person(\d+)_"` | Patient ID from the file name, so one patient's images stay together (strongly recommended when patients have several images). |
| `--groups-csv groups.csv` | Same, from a CSV with columns `file,group`. |
| `--intensity` | Also test four whole-image brightness summaries (mean, spread, border brightness, share of near-black pixels). These can reveal different scanners or processing, but they do touch the image content, so they are reported separately. Slower: every image is decoded. |
| `--json report.json` | Save the full results. |

The tool only reads your files; it writes nothing unless you ask for `--json`, and it sends nothing anywhere.

## How to read the output

Example: the Kermany pediatric pneumonia dataset after our cleaning (duplicates and patient overlap removed), trained
on the training split and scored on the test split:

```
python tools/shortcut_test.py Kermany-clean/train --test Kermany-clean/test \
    --merge pneumonia=bacterial,viral --positive pneumonia --group-regex "person(\d+)_"

== file properties (width, height, aspect_ratio, ...)
   pneumonia vs rest: AUC 0.818 (95% CI 0.780-0.855)  ->  strong shortcut

== each property on its own (pneumonia vs rest; direction learned from train; 0.5 = no information)
   width              AUC 0.952 (95% CI 0.935-0.968); pneumonia has lower values
   pixel_count        AUC 0.941 (95% CI 0.920-0.959); pneumonia has lower values
   ...
Verdict (file properties): strong shortcut (best lower 95% bound 0.935)
```

What this says: on this dataset, **the width of the image alone** separates pneumonia from normal almost perfectly
(AUC 0.95). A model trained on these images does not need to learn anything about lungs to score well on this test
set. That is why we recommend judging Kermany-trained models on X-rays from other hospitals.

**A second shortcut, found by this tool.** Run on the Kermany training split alone (cross-validation), file size per
pixel gives AUC 0.999: in the training split, normal images were saved with much lighter JPEG compression (about 0.25
bytes per pixel, against 0.08 for pneumonia images). In the test split all classes were saved the same way. So a model
trained on Kermany can learn compression artefacts in training that then do not hold at test time.

The verdicts:

| Verdict | Meaning (lower end of the best 95% interval) | What to do |
| --- | --- | --- |
| **strong shortcut** | 0.70 or more | Expect inflated accuracy on this dataset. Test on data from another source before trusting a model; consider resizing and re-encoding all images the same way. |
| **shortcut** | 0.60 to 0.70 | Treat high accuracy with caution; check which property drives it. |
| **weak signal** | 0.55 to 0.60 | Small but measurable. Check by source or scanner; try `--intensity`. |
| **no clear shortcut** | below 0.55 | Good, but see the limits below. |

The verdict uses the *lower* end of the confidence interval, so a small dataset needs a clearer signal before the tool
raises an alarm. These thresholds are rules of thumb, not statistical tests.

**Why can one property beat the combined model?** The combined model learns exact cut-offs on one split. If the
other split was collected differently (as with Kermany's test split), those cut-offs transfer badly, while a simple
direction ("larger images are normal") still works. The tool reports both and takes the stronger.

## What it cannot tell you

- **Only file-level shortcuts.** It will not find text markers, rulers, hospital logos, patient positioning or
  differences in what part of the body is shown. A clean result does not mean the dataset is free of shortcuts.
- **Not whether your model used the shortcut.** A model may or may not exploit a shortcut that exists; it only shows
  the shortcut is available. Testing on outside data is the way to find out.
- **Groups matter.** Without `--group-regex` or `--groups-csv`, images of the same patient can fall on both sides of a
  fold, which can make results look stronger than they are.
- **Resizing does not always fix it.** Removing size differences by resizing can leave compression or brightness
  differences behind; run the test again on the processed images.

## Method details

Random forest with 500 trees, at least 5 samples per leaf, balanced class weights, seed 0. Five-fold cross-validation,
stratified by class and grouped by patient when groups are given. AUC 95% intervals from 2,000 bootstrap resamples
(resampling patients when groups are given). Single properties: the direction (higher or lower values for the class)
is learned from the training data and applied unchanged to the scored data. The code is short and commented:
[`tools/shortcut_test.py`](shortcut_test.py).

Research use only. Part of the study in this repository; see [notes/01](../notes/01-kermany-benchmark.md) for how the
size shortcut affects Kermany results.
