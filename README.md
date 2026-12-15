<p align="center">
  <img src="assets/banner.svg" alt="SmartPark Maroc - Moroccan license plate detection" width="100%">
</p>

# SmartPark Maroc

A CPU-first licence plate detector for Moroccan parking entrances. The current
pipeline takes an image, finds the plate, and crops it. Reading the characters is
the next stage.

**Status:** detector trained on 1,596 labelled images. OCR is not implemented yet.

![YOLO11n detection on a street photo, with the plate anonymised](assets/demo_detection.jpg)

## What works

- A validated YOLO dataset: 1,596 image/label pairs, split 1,277 train / 319 validation.
- A single-class YOLO11n detector trained for 50 epochs on a Tesla T4.
- Local CPU inference through a small wrapper around Ultralytics.
- A Streamlit app for upload, preview, and detection.
- A verification script for checking a checkpoint on one image.
- 12 tests covering the environment, image helpers, detector behaviour, and OCR interface.

The model weights and plate images are not committed. The images contain personal
data and the dataset licence has not been confirmed.

## Detection results

These numbers come from the 319-image validation split:

| Metric | Value |
|---|---:|
| Precision | 0.995 |
| Recall | 1.000 |
| mAP50 | 0.995 |
| mAP50-95 | 0.855 |

The split is random and comes from one dataset. This is not an accuracy estimate
for a real parking entrance, where night, motion blur, rain, and unusual angles
will matter. There is no independent test set yet.

## Run the app

Python 3.11 is recommended.

```bash
git clone https://github.com/mohamedait-abbou/SmartPark-computer-vision-project.git
cd SmartPark-computer-vision-project
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pytest
streamlit run app/app.py
```

Upload and preview work without weights. To run detection, put the trained
checkpoint at `models/plate_detector.pt` and enable **Run plate detection** in the
sidebar. The app never downloads weights automatically.

Check a checkpoint from the command line:

```bash
python scripts/verify_model.py --image path/to/car.jpg --confidence 0.25
```

## Training

```bash
yolo detect train \
  data=data/raw/plates/data.yaml \
  model=yolo11n.pt \
  epochs=50 \
  imgsz=416 \
  batch=2 \
  device=cpu
```

The published run used `imgsz=640`, `batch=16`, and a T4 GPU. The local command
above is a smaller CPU version for a quick check.

Dataset layout:

```text
data/raw/plates/
├── images/train/
├── images/val/
├── labels/train/
├── labels/val/
└── data.yaml
```

## Project layout

```text
app/          Streamlit interface
src/          detector wrapper, image helpers, OCR interface
scripts/      dataset preparation, Colab bundle, checkpoint verification
tests/        pytest suite
notebooks/    environment check
assets/       README images
docs/         setup notes
```

## What is still missing

- OCR for Moroccan plate characters.
- A proper test set with images from different cameras and weather conditions.
- CPU latency measurements on the target machine.
- Failure analysis by night, blur, angle, and occlusion.
- A code licence and a confirmed dataset licence.

The OCR module currently provides preprocessing and a plug-in interface only.

## Data and privacy

The dataset is not included. Read [`data/external/SOURCES.md`](data/external/SOURCES.md)
before rebuilding it. Do not commit readable plate images or the trained weights
to a public repository.
