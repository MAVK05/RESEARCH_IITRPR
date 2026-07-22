# Adaptive Grid + Gaussian Blob Emotion-Change Detection

A proof-of-concept pipeline that detects **when**, **where**, and (heuristically)
**what** facial expression change happens across video, webcam, still-image
pairs, or thermal images — using an adaptive quadtree grid combined with
Gaussian blob modeling of local facial/thermal activity, plus a rule-based
emotion classifier layered on top.

Main script: `code1.py`

---

## 1. Libraries Installed

| Library | Purpose | Install command |
|---|---|---|
| **opencv-python** (`cv2`) | Video/webcam capture, image I/O, face detection (Haar cascade), all visual annotation (grid boxes, blob dots, text, spike borders), saving annotated video | `pip install opencv-python --break-system-packages` |
| **numpy** | All numerical operations — grid math, Gaussian blob moment calculations, array handling, rolling statistics for spike detection | `pip install numpy --break-system-packages` |
| **matplotlib** | Three summary charts: change-score signal over time, emotion confidence bar chart, emotion label timeline | `pip install matplotlib --break-system-packages` |
| **mediapipe** | Face Landmarker (formerly "Face Mesh") — 468/478-point facial landmarks + blendshape expression scores. Installed for the **next planned upgrade** — not yet wired into `code1.py`'s current logic | `pip install mediapipe --break-system-packages` |
| **gdown** *(optional)* | Downloading images/files/folders directly from Google Drive via terminal, instead of manual browser download | `pip install gdown --break-system-packages` |

All-in-one install command used for the core pipeline:
```bash
pip install opencv-python numpy matplotlib mediapipe gdown --break-system-packages
```

No other third-party packages are required. `argparse`, `os` are part of the
Python standard library — no separate annotation or plotting library beyond
OpenCV + matplotlib was used anywhere in the pipeline.

---

## 2. Environment Notes

- Developed and run inside a conda environment named `eeg_env`. Always activate
  it before running the script:
  ```bash
  conda activate eeg_env
  # or: source ~/eeg_env/bin/activate
  ```
- The Haar cascade face detector (`cv2.data.haarcascades`) ships with
  `opencv-python` — no separate download needed.
- The MediaPipe Face Landmarker **Tasks API** (recommended over the legacy
  `mp.solutions.face_mesh`) additionally requires a one-time model download:
  ```bash
  wget -O face_landmarker.task -q \
    https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task
  ```

### Downloading sample images from Google Drive (gdown)
```bash
# single file — get the file ID from the share link (the part between /d/ and /view)
gdown "YOUR_FILE_ID" -O frame_000004.png

# whole folder at once
gdown --folder "https://drive.google.com/drive/folders/YOUR_FOLDER_ID" -O thermal_images/
```
Requires the Drive file/folder sharing to be set to "Anyone with the link."

---

## 3. Evolution: Raw Idea → Current Code

| Stage | What was added | Why |
|---|---|---|
| **v1 — Core concept** | Quadtree adaptive grid (`build_adaptive_grid`) + per-cell Gaussian blob fitting (`fit_gaussian_blob`) + frame-to-frame blob comparison (`blob_change_score`) | Establish the core idea: resolution concentrates where activity is, and each active patch is summarized as a compact 5-number Gaussian blob instead of raw pixels |
| **v2 — Aggregate signal** | `run_pipeline()` looped over frames, aggregated per-cell scores into one "change score" per frame, plotted with `plot_change_signal()` | Turn per-cell numbers into one interpretable time-series showing *when* something changed |
| **v3 — Visual feedback** | `draw_overlay()`: burns grid, blob centroids, and change score onto each frame; saves annotated video instead of requiring a live display | Made the adaptive grid and blobs actually visible; works headless over SSH |
| **v4 — Live spike detection** | Rolling-window (30-frame) mean/std threshold, red "CHANGE DETECTED" flash drawn live via `--show` | Live, demo-able signal instead of post-hoc-only detection |
| **v5 — Region description** | `region_label()` (3×3 proportional zone naming) + `describe_change()`: reports top contributing regions in plain English | Answer *where* the change happened, not just *that* it happened |
| **v6 — Still-image mode** | `compare_two_images()` + `--image1`/`--image2` flags | Support comparing two static photos directly, not just continuous video |
| **v7 — Thermal support** | `prepare_frame()` whole-image fallback, `--thermal` flag, `split_metric="max"` option | Visible-light face detection fails on thermal data; peak-activity grid splitting handles small, sparse thermal hotspots that mean-based splitting dilutes away |
| **v8 — Emotion classification** | `build_reference_zones()`, `fit_zone_blobs()`, `EMOTION_SIGNATURES`, `score_emotions()`, `classify_expression()`; baseline auto-capture + label smoothing + `EMOTION CHANGE: X -> Y` transition logging | Answer *what* emotion the change represents, and specifically detect transitions from one emotion to another |
| **v9 — Confidence visualization** | `plot_emotion_scores()` (bar chart of all 6 emotion scores per comparison) + `plot_emotion_timeline()` (step-plot of labels across a whole session) | Give a technical audience the full "confidence breakdown," not just the winning label, plus a whole-session view of when transitions happened |

---

## 4. What the Current Code (`code1.py`) Can Do

### Input modes
- **Webcam**: `--webcam`
- **Video file**: `--video path/to/file.mp4`
- **Two still images**: `--image1 a.jpg --image2 b.jpg`
- **Thermal images**: add `--thermal` (skips face detection, analyzes whole image, defaults to peak-activity grid splitting)

### Tunable parameters
- `--grid-threshold` — how much activity a cell needs before it subdivides (lower for thermal, e.g. 0.3–3)
- `--split-metric mean|max` — whether subdivision is driven by average activity (spread-out changes) or peak activity (small localized hotspots)
- `--max_frames` — how many frames to process from video/webcam
- `--show` — live on-screen window (needs a display, won't work over SSH)

### What it detects and reports
1. **Where** activity is concentrated (adaptive grid, finer where things move)
2. **How much** changed, as an aggregated score per frame, plotted over time
3. **When** a change is significant — live, using a rolling statistical baseline
4. **Which facial/thermal region** drove each spike (e.g. "left eyebrow/forehead")
5. **What emotion** the current expression most resembles vs. an auto-captured neutral baseline: `happy, sad, angry, surprised, fear, disgust, neutral`
6. **Emotion transitions**, e.g. `EMOTION CHANGE: neutral -> happy -> angry`, printed live and logged, with 5-frame smoothing to avoid flicker
7. **Minor/unconfirmed shifts** — an emerging-but-not-yet-confirmed emotion signature, tracked separately

### How annotation is actually done (no external annotation library)
- **`cv2.putText()`** — burns text (change score, emotion label) directly onto frame pixels
- **`cv2.rectangle()` / `cv2.circle()`** — draws the grid cell boxes, blob centroid dots, and the red spike-alert border
- **Plain `print()` + file I/O (`open()`/`.write()`)** — live terminal logging and persistent `.txt` logs of every change/transition
- **`matplotlib`** — the three summary charts (signal plot, confidence bar chart, timeline)

No separate annotation/plotting library was needed beyond OpenCV (drawing) and matplotlib (charts) — keeps the pipeline dependency-light.

### Outputs produced
| File | What it shows |
|---|---|
| `annotated_output.mp4` | Full video with grid, blobs, change score, spike alerts, live emotion label |
| `emotion_change_signal.png` | Change-score signal over time with spikes marked |
| `spike_frames/spike_frame_<N>.png` | Snapshot at each detected spike |
| `spike_frames/change_descriptions.txt` | Plain-English log of what changed at each spike |
| `spike_frames/emotion_history.txt` | Full per-frame emotion classification log |
| `image_comparison.png` | Side-by-side annotated before/after (image-pair mode) |
| `emotion_scores.png` | Bar chart: all 6 emotion scores for one comparison, winner highlighted |
| `emotion_timeline.png` | Step-plot: which emotion label was active at every frame of a session |

---

## 5. How the Pipeline Actually Works (code walkthrough)

1. **Face/frame prep** (`detect_face_box`, `prepare_frame`) — crop to a detected face, or fall back to the whole image (thermal mode)
2. **Adaptive grid** (`build_adaptive_grid`) — quadtree-subdivide based on local activity (mean or peak), up to 3 levels deep
3. **Gaussian blob fitting** (`fit_gaussian_blob`) — 5 numbers per cell: amplitude, centroid x/y, spread x/y, computed as intensity-weighted moments
4. **Change scoring** (`blob_change_score`) — compares one cell's blob between two states into a single distance number
5. **Region naming** (`region_label`, `describe_change`) — maps cells to plain-English zone names, ranks top contributors at a spike
6. **Emotion classification** — fixed 3×3 reference zones (`build_reference_zones`, `fit_zone_blobs`), hand-designed direction-of-movement signatures per emotion (`EMOTION_SIGNATURES`), scored against a neutral baseline (`score_emotions`, `classify_expression`)
7. **Visual annotation** (`draw_overlay`) — burns grid, blobs, score, and emotion label onto every frame; red border + text on a spike
8. **Two entry points**:
   - `compare_two_images()` — still-image pair mode, image1 = baseline
   - `run_pipeline()` — video/webcam mode, loops every frame, auto-captures baseline, smooths labels, logs transitions live
9. **Plotting** (`plot_change_signal`, `plot_emotion_scores`, `plot_emotion_timeline`) — the three matplotlib summary charts
10. **CLI** (`if __name__ == "__main__":`) — parses flags, routes to the correct entry point

**One-sentence summary:** it finds where a face (or thermal region) is changing using an activity-driven adaptive grid, summarizes each active patch as a compact Gaussian blob, tracks how those blobs shift over time to detect when and where a change happens, then compares the direction of those shifts against hand-designed emotion signatures to guess what emotion it represents — annotating all of this directly onto video/images and logging it to text files and charts.

---

## 6. Known Limitations (be upfront about these)

- The emotion classifier is **rule-based and hand-tuned**, not a trained model — it is **not** validated against a labeled dataset.
- `happy`/`neutral` are the most reliable categories; finer distinctions (`fear` vs `surprised`, `sad` vs `neutral`) can be confused, since several emotions share the same general zone activity (e.g. anger and surprise both activate eyebrow zones) and proportional zones can't fully disambiguate direction of movement without real landmarks.
- Face detection uses OpenCV's Haar cascade (visible-light only) — handled for thermal via `--thermal`'s whole-image fallback, but can still miss faces at odd angles or poor lighting even in normal video.

---

## 7. Planned Next Upgrade (not yet implemented)

`mediapipe` is installed but not yet integrated. The next step is to replace
the current proportional 3×3 zone approximation with **real facial landmark
coordinates** from MediaPipe's Face Landmarker (468–478 points) and its
built-in **blendshape scores** (e.g. `mouthSmileLeft`, `browDownLeft`,
`jawOpen`), which would let `EMOTION_SIGNATURES` be evaluated against actual
muscle-position data instead of estimated proportional regions — directly
addressing the angry-vs-surprised confusion noted above.