# Waymo Open Dataset evaluation

`cogndn_eval/waymo_eval.py` runs the perception and cognition modules of Cognitive-NDN on real
front-camera frames of the Waymo Open Dataset (perception dataset, v2.0.1 Parquet) and scores them
against the Waymo labels and the logged motion of the Waymo car.

## 1. Get access and data

1. Register at <https://waymo.com/open/licensing/> with a Google account and accept the
   non-commercial licence.
2. Install the Google Cloud SDK and log in: `gcloud auth login`.
3. Download segments (only `camera_image` and `camera_box` are needed, about 1 GB per segment):

   ```bash
   scripts/waymo_download.sh 20 validation ~/waymo
   ```

## 2. Run

```bash
source env.sh
pip install "pyarrow==17.0.0" pandas   # once (newer pyarrow needs NumPy 2, which ROS Jazzy does not use)
ollama serve &                        # llava-phi3 as in the drives
python3 -m cogndn_eval.waymo_eval --root ~/waymo --out results_waymo \
        --segments 20 --frames-per-segment 10 --ocr
```

`--no-vla` runs only the detector (no Ollama needed). With 20 segments x 10 frames the run takes about
15 minutes on the RTX 4070 laptop (dominated by about 3.6 s per llava-phi3 answer).

## 3. What is measured

| Output | Meaning |
|---|---|
| `detector.csv` | YOLOv10n vs Waymo 2D labels per class (vehicle, pedestrian, cyclist, sign), IoU >= 0.5 |
| `summary.json` → `cognition.validity` | share of answers that parse into a valid Cognitive State |
| `latency_median_s`, `latency_p90_s` | model latency on real 672 px frames |
| `caution_when_hazard` / `caution_without_hazard` | share of `slow_down`/`stop` with and without a close pedestrian or cyclist label in the central path region |
| `caution_when_driver_braked` / `..._did_not_brake` | same, against the Waymo driver's logged deceleration (< -1 m/s^2 over 1 s) |
| `grounding_vs_yolo`, `grounding_vs_waymo_labels` | grounding score G of hazard claims in the rationale |
| `model_needs`, `sign_head_needs` | information needs stated on real scenes |
| `frames.csv` | every frame with the model's action and rationale |

Waymo has no zone graph, so the prompt uses three pseudo-zones `w0`, `w1`, `w2` (0, 40 and 80 m ahead).
The hazard reference is a rule on the labels (box centre in the middle 40 % of the width, height at least
12 % of the image), not a human judgement of the correct action.

`pytest src/cogndn_eval/test/test_waymo_eval.py` checks the pipeline on a synthetic segment written in
the same Parquet schema, so it runs without the dataset.
