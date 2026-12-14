# Data Contract and Splits

The [illumination release](../illumination_levels/) contains the per-image levels and classification prompt.
Obtain the datasets and initial model weights separately. The public scripts expect prepared images and YOLO
detection labels. They select images from the released CSVs without running a vision-language model.

## DroneVehicle (Main Benchmark — Vehicle Detection)

- **Official splits retained:** Training (`17,990` pairs), Validation (`1,469` pairs), and Test (`8,980` pairs).
- **Illumination-level nighttime subsets (`illumination_levels/`):** Each RGB image (after removing the 100-pixel white
  borders to obtain the valid `640 x 512` area) was classified in two independent passes with `GLM-5.3-Flash` from
  ambient illumination alone into `Day`, `Night`, `Dark night`, or `Unknown`, with disagreements re-examined at full
  resolution. All DroneVehicle models are trained and evaluated on the **nighttime subset** (`Night` + `Dark night`):
  - **Training nighttime subset:** `11,200` registered RGB--IR pairs (`7,306` Night + `3,894` Dark night), `211,356`
    union boxes (`34,936` added from infrared annotations).
  - **Validation nighttime subset (development only):** `862` pairs (`541` Night + `321` Dark night), `15,480` union
    boxes (`13,087` RGB + `2,393` added from infrared annotations). Used exclusively for development (recipe choices); no
    validation numbers are reported in the paper and no checkpoint selection is performed (fixed epoch 200 EMA endpoint).
  - **Official test nighttime subset (all reported DroneVehicle results):** `5,970` pairs (`4,901` Night + `1,069` Dark
    night), `115,321` union boxes (`96,070` RGB + `19,251` added from infrared annotations; 9.0% infrared-added on
    `Night` and 41.2% on `Dark night`). All main, per-class, component-analysis, and qualitative DroneVehicle results in
    the paper are evaluated on this `5,970`-image test nighttime subset, with `Night` versus `Dark night` stratifying
    test evaluation.
- **Five vehicle classes:** `car`, `freight car`, `truck`, `bus`, `van`.
- **Union ground truth:** Every RGB box is retained; an infrared box is added only if its IoU with **every** RGB box is
  below `0.5`, irrespective of class. Infrared box coordinates are used as-is.

## Preparing DroneVehicle for the public scripts

Retain the original five-digit file stems, including leading zeros. Each split has its own numbering.
Use one image per stem in each directory, with a `.jpg`, `.jpeg`, `.png` or `.bmp` extension. Provide the
registered, border-cropped `640 x 512` images. Convert the union boxes to horizontal YOLO labels in this same
coordinate frame. Each line is `class_id center_x center_y width height`, with coordinates normalized by the
cropped image width and height. Class IDs 0 through 4 follow the order above.

```text
data/DroneVehicle/
  train/rgb/images/   train/rgb/labels/    # union labels, e.g. 00001.jpg and 00001.txt
  train/ir/images/    train/ir/labels/     # same union labels, only needed for PMV
  val/rgb/images/     val/rgb/labels/      # union labels
  test/rgb/images/    test/rgb/labels/     # union labels, only needed for evaluation
```

The two training views share the same labels. On Linux or macOS, create the following link from the repository
root if the infrared label directory does not already exist. Alternatively, copy the union labels.

```bash
ln -s ../rgb/labels data/DroneVehicle/train/ir/labels
```

The training script selects `Night` and `Dark night` using the pair `(split, stem)` from
[`trainval_levels.csv`](../illumination_levels/trainval_levels.csv). It writes separate RGB train and validation
manifests and, for PMV, a paired IR train manifest. Only training pairs enter gradient updates. The RGB baseline
also uses union labels, so its preparation requires both sets of annotations even though it reads no IR images.

The evaluator reads [`test_levels.csv`](../illumination_levels/test_levels.csv) separately.
Use `--images-dir data/DroneVehicle/test/rgb/images` with a sibling `labels/` folder. Ultralytics reads those
labels by stem. The three expected box counts are 115,321 overall, 87,713 for Night and 27,608 for Dark night.
RGB annotations alone give only 96,070 boxes. These count checks cannot establish box-by-box equivalence.

## LLVIP (Second Benchmark — Pedestrian Detection)

- **Official split:** `12,025` registered visible--infrared training pairs and `3,463` test pairs containing `8,302`
  annotated pedestrians (one class).
- Images are resized from `1280 x 1024` to `640 x 512` pixels.
- The RGB baseline and PMV are trained separately on LLVIP for pedestrian detection using the same detector (`YOLO11n`),
  training recipe (HSV on, Mosaic off, 200 epochs, fixed final-epoch EMA), and evaluation protocol as on DroneVehicle.

## Dataset Citations

- **DroneVehicle:** Y. Sun, B. Cao, P. Zhu, and Q. Hu, *Drone-Based RGB-Infrared Cross-Modality Vehicle Detection Via
  Uncertainty-Aware Learning*, IEEE Trans. Circuits Syst. Video Technol., 2022.
- **LLVIP:** X. Jia, C. Zhu, M. Li, W. Tang, and W. Zhou, *LLVIP: A Visible-Infrared Paired Dataset for Low-Light
  Vision*, Proc. IEEE/CVF ICCV Workshops, 2021.
