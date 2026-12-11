# Illumination levels of DroneVehicle

`test_levels.csv` and `trainval_levels.csv` give the illumination level of every image pair of the DroneVehicle
dataset, per split, as used in the paper.

| file | rows | key |
|---|---:|---|
| `test_levels.csv` | 8,980 | `stem` (image file name without extension) |
| `trainval_levels.csv` | 19,459 | `split` + `stem` (the same file name occurs in more than one split) |

## Columns

- `scene` -- the level used in the paper: `Day`, `Night`, `Dark night` or `Unknown`.
- `review_a`, `review_b` -- the levels of the two independent review passes.
- `adjudication` -- `adjudicated` when the two passes disagreed and the image was re-examined at full resolution;
  empty otherwise.
- `scene_provenance` -- how the level was produced (`project_reconstruction_independent_ai_visual_review`).

## How the levels were produced

Every image was classified from the ambient illumination of its RGB image only, by the definitions of the
DroneVehicle paper: *Night* -- artificial lighting provides usable illumination; *Dark night* -- usable lighting is
lacking or very limited; *Day* -- natural daylight provides the main illumination (overcast sky or shadows do not
make an image Night); *Unknown* -- twilight, exposure or time of day cannot be told apart, or the image is
insufficient to decide. The white borders were removed and the valid 640 x 512 area was judged.

Each image was classified twice, independently, by an AI agent. The images on which the two passes disagreed were
re-examined at full resolution. No model output, annotation difficulty or brightness threshold entered the labels,
and all levels were fixed before any detector was evaluated on the test split. The review is an AI annotation, not a
human or an official annotation; the review records describe the two reviewers as independent Codex sub-agents and
name no model.

## Night subset

The paper uses the night subset of each split: the `Night` and `Dark night` rows.

| split | all | Night | Dark night | Day | Unknown |
|---|---:|---:|---:|---:|---:|
| training | 17,990 | 7,306 | 3,894 | 6,519 | 271 |
| validation | 1,469 | 541 | 321 | 593 | 14 |
| test | 8,980 | 4,901 | 1,069 | 2,973 | 37 |

## Reproducing the levels

The levels can be reproduced approximately, not exactly.

- A threshold of 10.8 on the mean gray level (0-255) of the RGB image separates night from dark night on 5,565 of
  the 5,970 test images of the night subset (93.2%); the other 407 follow the review.
- A single pass by a different model (MiniMax-M4), given only the definitions above, reproduced 109 of 120 randomly
  sampled test images (90.8%); 7 of the 11 differences are night images called dark night. That pass used
  480 x 384 thumbnails, one pass and no adjudication.
- The two review passes agreed with each other on 6,941 of the 8,980 test images (77.3%).

Use the files in this directory to reproduce the paper's populations exactly. The DroneVehicle images themselves
are not redistributed here.

## Checksums

```
c23f8f1975fc02a4d17bd28f82b2df705adf938e9f47d7c94f1c783123821fab  test_levels.csv
f66e0ff81b0f68790f68b043e6cc646202993427c3e8d0961fa594e151dbeab5  trainval_levels.csv
```
