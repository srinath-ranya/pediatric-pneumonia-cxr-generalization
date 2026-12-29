# Contributing to pedlung

Thank you for helping. The project needs, in order of value:

1. **Reference outlines on openly licensed pediatric chest films**, especially infants under 1 year, portable AP films,
   films with lines and tubes, and children with consolidation or effusion.
2. **Failure reports**: images (or descriptions, if the image cannot be shared) where pedlung's output is wrong.
3. Code: bug fixes, tests, other input formats.

## Outlines

- Use `tools/outliner/outliner.html` and follow [OUTLINING_PROTOCOL.md](OUTLINING_PROTOCOL.md).
- Only outline images whose licence allows redistribution of derived annotations (for example CC BY or CC0
  datasets). Do not submit outlines of images from restricted-access datasets (for example credentialed PhysioNet
  datasets) unless their data-use agreement explicitly allows it; for those, share only aggregate results.
- Never include patient identifiers. Outline files hold coordinates only, but check the `notes` field.
- In your pull request, give: the source dataset and its licence, the image identifiers in that dataset, your role
  (for example pediatric radiologist, radiology resident, trained non-clinician), whether you want to be credited,
  and whether you outlined blind to the diagnosis.
- Contributed outlines are released under CC BY 4.0 unless the source dataset requires otherwise.

## Failure reports

Open an issue with the image source (public dataset ID if possible), what is wrong (missed lung, wrong side, spills onto
the abdomen or neck, etc.), and the `results.csv` row from `python -m pedlung`.

## Code

- Keep `predict()` outputs backward compatible; add fields rather than rename them.
- Run `python -m pytest tests` before opening a pull request.
- Any change to preprocessing or thresholds must come with a re-run of `eval/evaluate_v7.py` on the test split,
  reported in the pull request.

## Conduct

Be respectful. Clinical claims need evidence; this is a research tool.
