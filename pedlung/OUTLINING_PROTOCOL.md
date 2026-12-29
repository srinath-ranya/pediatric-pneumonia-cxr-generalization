# Outlining protocol (pedlung outliner 1.0)

How to draw reference outlines on pediatric chest radiographs with `tools/outliner/outliner.html`. The page runs
entirely in your browser from a local file. Nothing is uploaded.

## Before you start

- Use only images you are allowed to annotate and share under your ethics approval and data-use agreements.
  Remove patient identifiers (names, IDs, dates burned into the image) first.
- Give the files neutral codes (for example `O001.png`). Do not show the diagnosis or age in the file name, so that
  the outlines are drawn blind to the label.
- Put the images in `<folder>/images/` (PNG or JPEG). The outlines go to `<folder>/outlines/`.
- To measure your own repeatability, include a few repeated images under different codes.

## Layer 1: chest box (required)

Draw one axis-aligned rectangle around the whole rib cage:

| Edge | Where |
| --- | --- |
| Top | Just above the lung apices (usually at or just above the first ribs and clavicles). |
| Left and right | The outer edges of the ribs at their widest point. |
| Bottom | The lowest point of the diaphragm domes or costophrenic angles, whichever is lower. |

Mark the box "unsure" if the patient is rotated or the film is cut off.

## Layer 2: anatomical outlines (optional)

Draw closed polygons only where you are reasonably confident. Set each to "sure", "unsure" or "not visible".

| Label | Structure | Boundary |
| --- | --- | --- |
| `right_lung` | Patient's right lung (**left side of the image**) | Apex to costophrenic angle and diaphragm dome, inside the ribs. **Include dense, consolidated or collapsed lung**: draw where the lung *is*, not only where it looks dark. Exclude the heart and mediastinum; follow the visible heart border where they overlap. |
| `left_lung` | Patient's left lung (**right side of the image**) | As for the right lung. |
| `heart` | Cardiac silhouette | Outer border of the heart shadow, closed along the diaphragm below and at the hilar level above. |
| `mediastinum` | Central shadow above the heart | From the thoracic inlet down to the top of the heart. **Include the thymus in infants.** |
| `trachea` (optional) | Tracheal air column | Thoracic inlet to carina, if visible. |

A wobble of a few pixels does not matter; aim for the right shape and extent.

Note: the released pedlung model was trained on V7 Labs outlines, whose "Lung" label includes most of the heart
shadow. Outlines drawn with this protocol separate lung and heart. Compare like with like (lungs + heart vs pedlung).

## Layer 3: rib points (optional)

After the box exists, the tool shows dashed guide lines at 1/4 and 3/4 of the box width. On each side, click the middle
of each visible rib where it crosses the guide line, from top to bottom.

## Saving

With Chrome or Edge, **Open sample folder** writes one JSON per image to `outlines/`, automatically when you move on,
with a backup in the browser. In other browsers use **Open images…** and **Download all**. Press **H** for the
controls.

Saved fields: `chest_box` {x0, y0, x1, y1} with `chest_box_confidence`; `structures` (each {points, closed}) with
`confidence` and `not_visible`; `ribs` {right, left} as lists of [x, y] from top to bottom; `unusable`; `notes`;
`seconds`. All coordinates are pixels of the original image.

## Contributing outlines

See CONTRIBUTING.md. Outlines can be contributed only for images whose licence allows redistribution of derived
annotations (for example CC BY datasets), and only with the annotator's consent to be credited (or not) as they choose.
