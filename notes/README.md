# Technical notes

> **Research only.** Nothing here is a medical device or has been tested for clinical use. Do not use these models or results to make decisions about patients.

Short write-ups of each study, generated from aggregate result files so the numbers match the runs. Each note gives the question, the code that answers it, the result and its caveats. AUC is pneumonia vs normal, in %, with 95% bootstrap confidence intervals; differences are paired bootstraps, and a difference is called clear only when its interval excludes zero.

| Note | Topic |
| --- | --- |
| [01](01-kermany-benchmark.md) | The Kermany benchmark, cleaned and reproduced |
| [02](02-external-test.md) | Kermany-trained models at another hospital |
| [03](03-multisite-distillation.md) | Training on several hospitals, and distillation |
| [04](04-size-ladder.md) | How small can the model be? |
| [05](05-google-foundation-models.md) | Google's medical foundation models |
| [06](06-lung-crops.md) | Do lung crops help? |
| [07](07-pediatric-segmenter.md) | A pediatric lung segmenter |
| [08](08-datasets.md) | The datasets, described |
| [09](09-multiple-testing-and-limits.md) | Multiple testing and overall limitations |
| [10](10-what-didnt-work.md) | What didn't work |

Read 01, 02 and 09 first: they set the limits on everything else.

Not covered by the notes yet: the lung-cancer CT work (LCRP reproduction, Kaggle CT audit) and the wavelet-input model benchmarks; their code is in `code/lcrp/`, `code/wavescreen/` and `code/bench/`.
