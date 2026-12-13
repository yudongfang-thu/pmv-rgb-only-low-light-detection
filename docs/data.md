# Data Contract and Splits

The repository does not ship DroneVehicle or LLVIP images, detection labels, checkpoints, or internal campaign receipts.
The one exception is `illumination_levels/`, which ships the exact per-image illumination levels (`test_levels.csv`,
`trainval_levels.csv`) and classification prompt (`prompt.txt`) for DroneVehicle. The example configuration in
`configs/night_MV_H_s42.schema.yaml` documents every field expected by `release/train.py`.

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

## Expected Local Layout for Training (`release/train.py`)

```text
data/
  night_union/
    rgb_union.data.yaml          # student (RGB) dataset
    ir_union.data.yaml           # privileged (IR) dataset
    rgb_train.txt, rgb_val.txt
    ir_train.txt,  ir_val.txt
  contract/
    data_contract.json           # status + frozen inputs + manifests
    population.json              # frozen Night / Dark-night scene population
    rgb_to_infrared_train.json   # paired train mapping
weights/
  yolo11n.pt                     # COCO-pretrained initial weights
```

`release/train.py` binds the training/development contract files above by SHA256 (`frozen_inputs`,
`data_contract_sha256`, `population_sha256`). For your own copy of the data, generate these receipts and fill the
corresponding fields in `configs/night_MV_H_s42.schema.yaml`. For standalone evaluation on the official test nighttime
subset without campaign receipts, use `scripts/eval_test_night.py`.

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
