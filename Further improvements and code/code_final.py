"""
Adaptive Grid + Gaussian Blob Modeling for Emotion-Change Detection
--------------------------------------------------------------------

Proof-of-concept pipeline:

1. Read consecutive frames from a video (or webcam).
2. Build an ADAPTIVE GRID over the face region using a quadtree:
   cells with high local activity (frame-to-frame pixel change) get
   subdivided further; static cells stay coarse.
3. For each grid cell, fit a GAUSSIAN BLOB to the local activity map
   (amplitude, centroid x/y, spread sigma_x/sigma_y).
4. Compare blob parameters between consecutive frames using a
   closed-form KL-divergence-like distance to get a per-cell
   "change score".
5. Aggregate all cell change scores into a single "emotion change"
   signal over time, and flag frames where it spikes.

Dependencies: opencv-python, numpy, matplotlib
Install with:
    pip install opencv-python numpy matplotlib --break-system-packages

Usage:
    python adaptive_grid_gaussian_emotion.py --video path/to/video.mp4
    python adaptive_grid_gaussian_emotion.py --webcam
"""

import argparse
import cv2
import numpy as np
import matplotlib.pyplot as plt


# ----------------------------------------------------------------------
# 1. Face detection (Haar cascade -- ships with OpenCV, no extra download)
# ----------------------------------------------------------------------
FACE_CASCADE = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)


def detect_face_box(gray_frame):
    """Return (x, y, w, h) of the largest detected face, or None."""
    faces = FACE_CASCADE.detectMultiScale(gray_frame, scaleFactor=1.2, minNeighbors=5)
    if len(faces) == 0:
        return None
    # pick the largest face box
    return max(faces, key=lambda f: f[2] * f[3])


def prepare_frame(gray_frame, use_face_detection=True, size=128):
    """
    Crop+resize a grayscale frame down to a standard square for the pipeline.
    If use_face_detection=True, tries to find and crop to a face first (works
    for normal visible-light photos/video). If False -- or if no face is
    found -- falls back to using the WHOLE frame. This fallback is what you
    want for thermal images, since a visible-light face detector generally
    cannot find a face in thermal data (no eyes/nose/mouth texture, inverted
    or false-color intensity).
    Returns (resized_frame, was_face_detected).
    """
    if use_face_detection:
        box = detect_face_box(gray_frame)
        if box is not None:
            x, y, w, h = box
            crop = gray_frame[y:y + h, x:x + w]
            return cv2.resize(crop, (size, size)), True

    # no face detection requested, or none found -> use the whole frame
    return cv2.resize(gray_frame, (size, size)), False


# ----------------------------------------------------------------------
# 2. Adaptive grid (quadtree) driven by local activity
# ----------------------------------------------------------------------
class Cell:
    __slots__ = ("x", "y", "w", "h")

    def __init__(self, x, y, w, h):
        self.x, self.y, self.w, self.h = x, y, w, h


def build_adaptive_grid(activity_map, x=0, y=0, w=None, h=None,
                         depth=0, max_depth=3, min_size=12, threshold=15.0,
                         split_metric="mean"):
    """
    Recursively subdivide the activity_map into a quadtree.
    Cells with high activity get split further (finer resolution);
    low-activity cells stay coarse. Returns a flat list of Cell objects.

    split_metric controls how a cell's "activity level" is measured:
      - "mean": average activity across the cell. Good for changes spread
        across a whole region (e.g. a visible-light face moving/smiling).
      - "max": peak activity anywhere in the cell. Much better for SPARSE,
        LOCALIZED changes -- like a small hot/cold spot in a thermal image --
        since a small hotspot gets diluted into invisibility by "mean" once
        the cell is more than a little bigger than the hotspot itself.
    """
    if w is None:
        h, w = activity_map.shape

    cells = []
    region = activity_map[y:y + h, x:x + w]
    if region.size == 0:
        return cells

    if split_metric == "max":
        activity_level = float(np.max(region))
    else:
        activity_level = float(np.mean(region))

    should_split = (
        activity_level > threshold
        and depth < max_depth
        and w > min_size * 2
        and h > min_size * 2
    )

    if should_split:
        hw, hh = w // 2, h // 2
        # four sub-quadrants
        cells += build_adaptive_grid(activity_map, x, y, hw, hh,
                                      depth + 1, max_depth, min_size, threshold, split_metric)
        cells += build_adaptive_grid(activity_map, x + hw, y, w - hw, hh,
                                      depth + 1, max_depth, min_size, threshold, split_metric)
        cells += build_adaptive_grid(activity_map, x, y + hh, hw, h - hh,
                                      depth + 1, max_depth, min_size, threshold, split_metric)
        cells += build_adaptive_grid(activity_map, x + hw, y + hh, w - hw, h - hh,
                                      depth + 1, max_depth, min_size, threshold, split_metric)
    else:
        cells.append(Cell(x, y, w, h))

    return cells


# ----------------------------------------------------------------------
# 3. Fit a Gaussian blob to each grid cell
# ----------------------------------------------------------------------
def fit_gaussian_blob(intensity_map, cell):
    """
    Fit a simple Gaussian blob to the intensity distribution within a cell.
    Returns dict with amplitude (A), centroid (cx, cy), spread (sx, sy).
    Centroid/spread are computed as intensity-weighted moments -- a cheap
    and robust stand-in for full nonlinear Gaussian fitting.
    """
    region = intensity_map[cell.y:cell.y + cell.h, cell.x:cell.x + cell.w].astype(np.float64)
    total = region.sum()

    if total <= 1e-6:
        # no activity -> degenerate blob at cell center
        cx, cy = cell.w / 2.0, cell.h / 2.0
        return {"A": 0.0, "cx": cx, "cy": cy, "sx": 1.0, "sy": 1.0}

    ys, xs = np.indices(region.shape)
    cx = float((xs * region).sum() / total)
    cy = float((ys * region).sum() / total)

    sx = float(np.sqrt(((xs - cx) ** 2 * region).sum() / total)) + 1e-3
    sy = float(np.sqrt(((ys - cy) ** 2 * region).sum() / total)) + 1e-3

    amplitude = float(region.max())

    return {"A": amplitude, "cx": cx, "cy": cy, "sx": sx, "sy": sy}


# ----------------------------------------------------------------------
# 4. Compare blobs across frames -> per-cell "change score"
# ----------------------------------------------------------------------
def blob_change_score(blob_prev, blob_curr):
    """
    A simple, symmetric distance between two Gaussian blobs.
    Combines centroid shift, spread change, and amplitude change.
    (This is a lightweight stand-in for full KL divergence between
    two 2D Gaussians -- swap in the closed-form KL formula if you
    need something more principled.)
    """
    d_centroid = np.hypot(blob_curr["cx"] - blob_prev["cx"],
                           blob_curr["cy"] - blob_prev["cy"])
    d_spread = abs(blob_curr["sx"] - blob_prev["sx"]) + abs(blob_curr["sy"] - blob_prev["sy"])
    d_amplitude = abs(blob_curr["A"] - blob_prev["A"])

    # weights can be tuned / learned; kept simple here
    return 1.0 * d_centroid + 0.5 * d_spread + 0.02 * d_amplitude


# ----------------------------------------------------------------------
# 4b. Map grid cells to coarse facial-region labels (no landmark detector
#     needed -- uses simple proportional geography of a frontal face crop)
# ----------------------------------------------------------------------
def region_label(cell, face_w, face_h):
    """
    Classify a cell's center point into a coarse facial region based on its
    relative position within the face bounding box. This is an approximation
    (assumes a roughly frontal, centered face) -- swap in real landmarks
    (e.g. MediaPipe FaceMesh) for precise region boundaries.
    """
    cx = (cell.x + cell.w / 2.0) / face_w
    cy = (cell.y + cell.h / 2.0) / face_h

    # vertical band
    if cy < 0.33:
        vband = "eyebrow/forehead"
    elif cy < 0.62:
        vband = "eye/nose"
    else:
        vband = "mouth/chin"

    # horizontal side
    if cx < 0.40:
        hside = "left"
    elif cx > 0.60:
        hside = "right"
    else:
        hside = "center"

    return f"{hside} {vband}"


def describe_change(grid, blobs, scores, face_w, face_h, top_n=3, score_threshold=0.5):
    """
    Turn a list of (cell, blob, score) into a plain-English description of
    what changed, e.g. "center mouth/chin (score 14.2), left eye/nose (score 6.1)".
    Only cells above score_threshold are considered meaningful.
    Returns (description_string, list_of_top_regions).
    """
    ranked = sorted(zip(grid, blobs, scores), key=lambda t: t[2], reverse=True)
    ranked = [r for r in ranked if r[2] > score_threshold][:top_n]

    if not ranked:
        return "no significant localized change", []

    parts = []
    regions = []
    for cell, blob, score in ranked:
        label = region_label(cell, face_w, face_h)
        parts.append(f"{label} (score {score:.1f})")
        regions.append(label)

    return "change concentrated in: " + ", ".join(parts), regions


# ----------------------------------------------------------------------
# 4c. Emotion classification (heuristic, FACS-inspired)
# ----------------------------------------------------------------------
#
# IMPORTANT HONESTY NOTE for your professor / write-up:
# This is a hand-designed, rule-based classifier, NOT a trained model. It
# works by comparing the CURRENT face to a NEUTRAL BASELINE face (captured
# automatically from the first few stable frames, or provided explicitly),
# fitting a Gaussian blob to each of 9 fixed facial zones in both, and
# reading off the DIRECTION each zone's blob moved (up/down/left/right) plus
# its amplitude change. Each candidate emotion has a hand-picked "expected
# direction signature" across specific zones (loosely based on FACS action
# units), and we score how well the observed shifts match each signature.
#
# This will NOT be as accurate as a trained deep model (e.g. a CNN trained
# on FER2013/CASME/SAMM) -- treat it as a transparent, explainable baseline
# for a proof-of-concept demo, not a validated classifier. The most reliable
# categories are usually "smiling" and "neutral"; finer distinctions (fear
# vs. surprise, sadness vs. neutral) are genuinely hard without real facial
# landmarks, and you should say so if asked.

# 3x3 fixed reference zones over a 128x128 face crop (independent of the
# adaptive quadtree grid, so classification is stable even as that grid
# reshapes itself frame to frame)
def build_reference_zones(face_size=128):
    step = face_size // 3
    zones = {}
    names = [["left_forehead", "center_forehead", "right_forehead"],
             ["left_eye", "nose", "right_eye"],
             ["left_mouth", "center_mouth", "right_mouth"]]
    for row in range(3):
        for col in range(3):
            zones[names[row][col]] = Cell(col * step, row * step, step, step)
    return zones


REFERENCE_ZONES = build_reference_zones(128)

# hand-designed direction signatures per emotion: (zone_name, expected_dx_sign,
# expected_dy_sign, expected_dA_sign, weight). Signs: -1, 0 (don't care), +1.
# Image coordinates: +x = right, +y = down. dA = amplitude (activity) change.
EMOTION_SIGNATURES = {
    "happy": [
        ("left_mouth", -1, 0, +1, 1.0),    # left mouth corner pulls outward (left) + brightens
        ("right_mouth", +1, 0, +1, 1.0),   # right mouth corner pulls outward (right) + brightens
        ("center_mouth", 0, -1, +1, 0.5),  # mouth center lifts slightly, more texture (teeth/lips)
    ],
    "sad": [
        ("left_mouth", +1, +1, 0, 1.0),    # left corner droops inward+down
        ("right_mouth", -1, +1, 0, 1.0),   # right corner droops inward+down
        ("center_forehead", 0, -1, +1, 0.5),  # inner brow raises slightly (classic "sad brow")
    ],
    "angry": [
        ("left_forehead", 0, +1, +1, 1.0),   # brow lowers (moves down) + tenses
        ("right_forehead", 0, +1, +1, 1.0),
        ("center_mouth", 0, 0, +1, 0.5),     # lips tighten/press (activity up, little movement)
    ],
    "surprised": [
        ("left_forehead", 0, -1, +1, 1.0),   # brows raise (move up)
        ("right_forehead", 0, -1, +1, 1.0),
        ("center_mouth", 0, +1, +1, 1.0),    # jaw drops (mouth center moves down, opens)
    ],
    "fear": [
        ("left_forehead", 0, -1, +1, 0.8),
        ("right_forehead", 0, -1, +1, 0.8),
        ("left_mouth", -1, +1, +1, 0.6),     # mouth stretches sideways AND down (grimace)
        ("right_mouth", +1, +1, +1, 0.6),
    ],
    "disgust": [
        ("nose", 0, -1, +1, 1.0),            # nose wrinkles upward
        ("left_mouth", -1, -1, +1, 0.5),
        ("right_mouth", +1, -1, +1, 0.5),
    ],
}

EMOTION_CONFIRM_THRESHOLD = 2.0   # score needed to confidently call an emotion
EMOTION_MINOR_THRESHOLD = 0.6     # score needed to flag a "minor / partial" shift


def fit_zone_blobs(face_gray):
    """Fit a Gaussian blob to each of the 9 fixed reference zones for one face image."""
    face_f = face_gray.astype(np.float64)
    return {name: fit_gaussian_blob(face_f, cell) for name, cell in REFERENCE_ZONES.items()}


def score_emotions(baseline_blobs, current_blobs):
    """
    Compare current zone blobs to a neutral baseline and score every
    candidate emotion signature. Returns a dict {emotion: score}.
    """
    scores = {}
    for emotion, signature in EMOTION_SIGNATURES.items():
        total = 0.0
        for zone, exp_dx, exp_dy, exp_dA, weight in signature:
            b0, b1 = baseline_blobs[zone], current_blobs[zone]
            dx = b1["cx"] - b0["cx"]
            dy = b1["cy"] - b0["cy"]
            dA = b1["A"] - b0["A"]

            # normalize each component's contribution to roughly comparable scale
            match = 0.0
            if exp_dx != 0:
                match += weight * max(0.0, exp_dx * dx) / 3.0
            if exp_dy != 0:
                match += weight * max(0.0, exp_dy * dy) / 3.0
            if exp_dA != 0:
                match += weight * max(0.0, exp_dA * dA) / 20.0
            total += match
        scores[emotion] = total
    return scores


def classify_expression(baseline_blobs, current_blobs):
    """
    Returns (label, confidence_score, all_scores, is_minor).
    label is one of EMOTION_SIGNATURES.keys() or "neutral".
    is_minor=True means a candidate emotion is emerging but hasn't crossed
    the full confirmation threshold yet -- useful for reporting SUBTLE shifts
    (e.g. "a slight movement toward anger, not yet a confirmed expression").
    """
    scores = score_emotions(baseline_blobs, current_blobs)
    best_emotion = max(scores, key=scores.get)
    best_score = scores[best_emotion]

    if best_score >= EMOTION_CONFIRM_THRESHOLD:
        return best_emotion, best_score, scores, False
    elif best_score >= EMOTION_MINOR_THRESHOLD:
        return best_emotion, best_score, scores, True
    else:
        return "neutral", best_score, scores, False


def build_emotion_summary(previous_label, current_label, intensity):
    """Return a compact summary for the live overlay and console output."""
    if previous_label == current_label:
        return f"emotion: {current_label} | intensity {intensity:.2f}"
    return f"change: {previous_label} -> {current_label} | intensity {intensity:.2f}"


def compare_two_images(path1, path2, out_path="image_comparison.png",
                        use_face_detection=True, grid_threshold=15.0, split_metric="mean"):
    """
    Compare two still images (e.g. 'before' and 'after' expression photos,
    OR two thermal frames) using the same adaptive grid + Gaussian blob
    pipeline used for video.
    Set use_face_detection=False for thermal images (no visible-light face
    detector will work on thermal data) -- the whole image is used instead.
    grid_threshold controls how much activity is needed before a cell
    subdivides -- thermal images often have smaller raw intensity deltas
    than visible-light video, so try lowering this (e.g. 0.3-3) if no grid
    subdivision or blobs show up.
    split_metric: "mean" (default, good for changes spread across a region)
    or "max" (much better for small, sparse, localized hotspots -- typically
    the right choice for thermal images).
    Saves a side-by-side annotated comparison image and prints/returns a
    plain-English description of what changed and where.
    """
    img1 = cv2.imread(path1)
    img2 = cv2.imread(path2)
    if img1 is None:
        raise RuntimeError(f"Could not read image: {path1}")
    if img2 is None:
        raise RuntimeError(f"Could not read image: {path2}")

    gray1 = cv2.cvtColor(img1, cv2.COLOR_BGR2GRAY)
    gray2 = cv2.cvtColor(img2, cv2.COLOR_BGR2GRAY)

    face1, detected1 = prepare_frame(gray1, use_face_detection=use_face_detection)
    face2, detected2 = prepare_frame(gray2, use_face_detection=use_face_detection)

    if use_face_detection and not (detected1 and detected2):
        print("Note: no face detected in one or both images -- "
              "falling back to analyzing the WHOLE image instead of a face crop.")

    activity_map = cv2.absdiff(face2, face1).astype(np.float64)
    print(f"Activity map stats -- min: {activity_map.min():.1f}, "
          f"max: {activity_map.max():.1f}, mean: {activity_map.mean():.2f}")

    grid = build_adaptive_grid(activity_map, max_depth=3, min_size=12,
                                threshold=grid_threshold, split_metric=split_metric)
    if len(grid) == 1:
        print(f"Warning: grid never subdivided (threshold={grid_threshold}, "
              f"split_metric='{split_metric}'). Try lowering grid_threshold further, "
              f"or use split_metric='max' if the change is a small localized spot "
              f"rather than spread across a whole region.")

    # to get "before" and "after" blob state for each cell, fit each image's OWN
    # intensity separately, since the activity map only tells us WHERE change
    # happened, not the two actual states being compared
    blobs_before = [fit_gaussian_blob(face1.astype(np.float64), c) for c in grid]
    blobs_after = [fit_gaussian_blob(face2.astype(np.float64), c) for c in grid]

    scores = [blob_change_score(pb, cb) for pb, cb in zip(blobs_before, blobs_after)]
    frame_change = float(np.mean(scores))

    description, top_regions = describe_change(grid, blobs_after, scores, face_w=128, face_h=128)

    # emotion classification: treat image1 as the neutral/baseline expression
    baseline_zone_blobs = fit_zone_blobs(face1)
    current_zone_blobs = fit_zone_blobs(face2)
    emotion_label, emotion_score, all_emotion_scores, is_minor = classify_expression(
        baseline_zone_blobs, current_zone_blobs
    )

    if emotion_label == "neutral":
        emotion_text = "no confident emotion detected (looks close to neutral/baseline)"
    elif is_minor:
        emotion_text = f"minor/partial shift toward '{emotion_label}' (score {emotion_score:.2f}, below confirmation threshold)"
    else:
        emotion_text = f"expression classified as '{emotion_label}' (confidence score {emotion_score:.2f})"

    emotion_summary = build_emotion_summary("baseline", emotion_label, emotion_score)
    ranked_emotions = sorted(all_emotion_scores.items(), key=lambda kv: kv[1], reverse=True)
    ranked_str = ", ".join(f"{e}: {s:.2f}" for e, s in ranked_emotions)

    vis1 = draw_overlay(face1, grid, blobs_before, frame_change, is_spike=False,
                         emotion_summary=build_emotion_summary("baseline", "baseline", 0.0))
    vis2 = draw_overlay(face2, grid, blobs_after, frame_change, is_spike=True,
                         description=f"{emotion_label}: {description}",
                         emotion_summary=emotion_summary)

    combined = np.hstack([vis1, vis2])
    cv2.imwrite(out_path, combined)

    print(f"Overall change score: {frame_change:.1f}")
    print(description)
    print(f"Emotion (image1 = baseline -> image2): {emotion_text}")
    print(f"Emotion summary: {emotion_summary}")
    print(f"All emotion scores: {ranked_str}")
    plot_emotion_scores(all_emotion_scores, title=f"Emotion Breakdown: {path1} -> {path2}")
    print(f"Saved side-by-side comparison to {out_path}")
    print("NOTE: this is a heuristic, rule-based classifier -- treat 'smiling' and 'neutral' "
          "as most reliable, finer distinctions (fear vs surprise, sad vs neutral) as approximate.")

    return frame_change, description, top_regions, emotion_label, all_emotion_scores


# ----------------------------------------------------------------------
# 5. Visualization helpers (work without a display / over SSH)
# ----------------------------------------------------------------------
def draw_overlay(face_gray, grid, blobs, frame_change, is_spike=False, description="",
                  emotion_label=None, emotion_summary=None, upscale=4):
    """
    Build an annotated, upscaled BGR frame showing:
      - the adaptive grid cells (green rectangles)
      - each cell's Gaussian blob centroid (dot, brighter = stronger activity)
      - the aggregated change score as text
      - a red flashing border + "CHANGE DETECTED" label + WHAT changed when is_spike=True
    upscale makes the 128x128 face big enough to actually see detail.
    """
    vis = cv2.cvtColor(face_gray, cv2.COLOR_GRAY2BGR)
    vis = cv2.resize(vis, (face_gray.shape[1] * upscale, face_gray.shape[0] * upscale),
                      interpolation=cv2.INTER_NEAREST)

    for c, b in zip(grid, blobs):
        x0, y0 = c.x * upscale, c.y * upscale
        x1, y1 = (c.x + c.w) * upscale, (c.y + c.h) * upscale
        cv2.rectangle(vis, (x0, y0), (x1, y1), (0, 255, 0), 1)

        cx = int((c.x + b["cx"]) * upscale)
        cy = int((c.y + b["cy"]) * upscale)
        radius = max(2, int(min(b["sx"], b["sy"]) * upscale * 0.3))
        intensity = int(min(255, b["A"] * 3))  # brighter dot = stronger local activity
        cv2.circle(vis, (cx, cy), radius, (0, 0, intensity if intensity > 30 else 30), -1)

    cv2.putText(vis, f"change score: {frame_change:.1f}", (5, 18),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 1)

    if emotion_summary is not None:
        color = (0, 200, 0) if "neutral" in emotion_summary else (0, 165, 255)
        cv2.putText(vis, emotion_summary[:80], (5, 38),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
    elif emotion_label is not None:
        color = (0, 200, 0) if emotion_label == "neutral" else (0, 165, 255)
        cv2.putText(vis, f"emotion: {emotion_label}", (5, 38),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)

    if is_spike:
        h_v, w_v = vis.shape[:2]
        cv2.rectangle(vis, (0, 0), (w_v - 1, h_v - 1), (0, 0, 255), 6)
        cv2.putText(vis, "CHANGE DETECTED", (5, h_v - 34),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
        if description:
            cv2.putText(vis, description[:60], (5, h_v - 12),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 0, 255), 1)

    return vis


# ----------------------------------------------------------------------
# 6. Main pipeline
# ----------------------------------------------------------------------
def run_pipeline(source, max_frames=300, show_video=False,
                  save_video_path="annotated_output.mp4",
                  save_spike_frames=True, spike_frames_dir="spike_frames"):
    """
    save_video_path: if not None, writes an annotated video (grid + blobs +
        change score burned into every frame) to this path. Works with no
        display, so this is the right choice over SSH.
    save_spike_frames: if True, after processing, saves a labeled snapshot
        image for each detected spike into spike_frames_dir, so you can
        literally see the face at each flagged change point.
    """
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video source: {source}")

    prev_gray_face = None
    prev_blobs = None
    baseline_zone_blobs = None   # captured from the first ~5 stable frames, assumed neutral

    change_signal = []      # aggregated change score per frame
    annotated_frames = []   # stores each annotated visualization (for video + spike export)
    spike_flags = []        # True/False per frame, decided live using a rolling window
    descriptions = []       # (frame_idx, description_string) for each detected spike
    emotion_history = []    # (frame_idx, label, score, is_minor) for every classified frame
    confirmed_label = "neutral"   # smoothed/confirmed label, only changes after label persists
    pending_label = None
    pending_count = 0
    emotion_summary = "emotion: neutral | intensity 0.00"
    LABEL_CONFIRM_FRAMES = 5      # how many consecutive frames a new label must hold to "count"
    frame_idx = 0

    writer = None  # created lazily once we know the annotated frame size
    rolling_window = 30  # how many recent frames define "normal" for live spike detection

    while frame_idx < max_frames:
        ret, frame = cap.read()
        if not ret:
            break

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        box = detect_face_box(gray)

        if box is not None:
            x, y, w, h = box
            face = gray[y:y + h, x:x + w]
            face = cv2.resize(face, (128, 128))  # normalize size

            if prev_gray_face is not None:
                # activity map = absolute frame difference (drives grid adaptivity)
                activity_map = cv2.absdiff(face, prev_gray_face).astype(np.float64)

                grid = build_adaptive_grid(activity_map, max_depth=3,
                                            min_size=12, threshold=15.0)

                curr_blobs = [fit_gaussian_blob(activity_map, c) for c in grid]

                if prev_blobs is not None and len(prev_blobs) == len(curr_blobs):
                    scores = [blob_change_score(pb, cb)
                              for pb, cb in zip(prev_blobs, curr_blobs)]
                    frame_change = float(np.mean(scores))
                else:
                    frame_change = 0.0

                change_signal.append(frame_change)
                prev_blobs = curr_blobs

                # live spike detection using only recently-seen frames (no future info)
                recent = change_signal[-rolling_window:]
                is_spike = False
                if len(recent) >= 10:  # need a few frames before "normal" is meaningful
                    r_mean, r_std = np.mean(recent), np.std(recent)
                    if r_std > 1e-6 and frame_change > r_mean + 2.0 * r_std:
                        is_spike = True
                spike_flags.append(is_spike)

                description = ""
                if is_spike:
                    description, top_regions = describe_change(
                        grid, curr_blobs, scores, face_w=128, face_h=128
                    )
                    descriptions.append((frame_idx, description))
                    print(f"[frame {frame_idx}] {description}")

                # ---- emotion classification ----
                # capture the neutral baseline once we've seen a few stable
                # (low-activity) frames, assuming the person starts near-neutral
                if baseline_zone_blobs is None and frame_idx >= 5 and frame_change < 5.0:
                    baseline_zone_blobs = fit_zone_blobs(face)
                    print(f"[frame {frame_idx}] Captured neutral baseline for emotion classification.")

                if baseline_zone_blobs is not None:
                    current_zone_blobs = fit_zone_blobs(face)
                    raw_label, raw_score, all_scores, is_minor = classify_expression(
                        baseline_zone_blobs, current_zone_blobs
                    )
                    emotion_history.append((frame_idx, raw_label, raw_score, is_minor))

                    # smoothing: only "confirm" a label change after it persists
                    # for LABEL_CONFIRM_FRAMES in a row, to avoid flicker from noise
                    if raw_label == pending_label:
                        pending_count += 1
                    else:
                        pending_label = raw_label
                        pending_count = 1

                    if pending_count >= LABEL_CONFIRM_FRAMES and pending_label != confirmed_label:
                        previous_label = confirmed_label
                        confirmed_label = pending_label
                        emotion_intensity = max(raw_score, float(frame_change))
                        emotion_summary = build_emotion_summary(previous_label, confirmed_label,
                                                                 emotion_intensity)
                        print(f"[frame {frame_idx}] EMOTION CHANGE: {previous_label} -> {confirmed_label} "
                              f"(intensity {emotion_intensity:.2f})")
                    elif baseline_zone_blobs is not None:
                        emotion_intensity = max(raw_score, float(frame_change))
                        emotion_summary = build_emotion_summary(confirmed_label, confirmed_label,
                                                                 emotion_intensity)

                vis = draw_overlay(face, grid, curr_blobs, frame_change,
                                    is_spike=is_spike, description=description,
                                    emotion_label=confirmed_label,
                                    emotion_summary=emotion_summary)
                annotated_frames.append(vis)

                if writer is None and save_video_path is not None:
                    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                    h_v, w_v = vis.shape[:2]
                    writer = cv2.VideoWriter(save_video_path, fourcc, 15.0, (w_v, h_v))
                if writer is not None:
                    writer.write(vis)

                if show_video:
                    cv2.imshow("Adaptive Grid + Gaussian Blobs (press q to quit)", vis)
                    if cv2.waitKey(1) & 0xFF == ord("q"):
                        break
            else:
                # first frame with a detected face: initialize
                grid = build_adaptive_grid(
                    np.zeros_like(face, dtype=np.float64), max_depth=3,
                    min_size=12, threshold=15.0
                )
                prev_blobs = [fit_gaussian_blob(np.zeros_like(face, dtype=np.float64), c)
                              for c in grid]
                change_signal.append(0.0)
                spike_flags.append(False)
                annotated_frames.append(cv2.cvtColor(cv2.resize(face, (512, 512)), cv2.COLOR_GRAY2BGR))

            prev_gray_face = face

        frame_idx += 1

    cap.release()
    if writer is not None:
        writer.release()
        print(f"Saved annotated video to {save_video_path}")
    if show_video:
        cv2.destroyAllWindows()

    change_signal = np.array(change_signal)
    spike_flags = np.array(spike_flags)

    if save_spike_frames and len(change_signal) > 0:
        import os
        os.makedirs(spike_frames_dir, exist_ok=True)
        spikes = np.where(spike_flags)[0]
        for s in spikes:
            out_path = os.path.join(spike_frames_dir, f"spike_frame_{s}.png")
            cv2.imwrite(out_path, annotated_frames[s])
        if len(spikes) > 0:
            print(f"Saved {len(spikes)} spike snapshot(s) to {spike_frames_dir}/")

        if descriptions:
            log_path = os.path.join(spike_frames_dir, "change_descriptions.txt")
            with open(log_path, "w") as f:
                for fidx, desc in descriptions:
                    f.write(f"frame {fidx}: {desc}\n")
            print(f"Saved change descriptions to {log_path}")

        if emotion_history:
            import os as _os
            emo_log_path = _os.path.join(spike_frames_dir, "emotion_history.txt")
            with open(emo_log_path, "w") as f:
                for fidx, label, score, is_minor in emotion_history:
                    tag = " (minor/unconfirmed)" if is_minor else ""
                    f.write(f"frame {fidx}: {label} (score {score:.2f}){tag}\n")
            print(f"Saved full per-frame emotion history to {emo_log_path}")

    if baseline_zone_blobs is None:
        print("Note: no neutral baseline was captured (face may have been moving too much "
              "in the first few frames), so emotion labels were not computed for this run.")

    return change_signal, descriptions, emotion_history


def plot_change_signal(change_signal, spike_threshold_std=2.0):
    """Plot the change signal and mark frames that spike above threshold."""
    mean, std = change_signal.mean(), change_signal.std()
    threshold = mean + spike_threshold_std * std
    spikes = np.where(change_signal > threshold)[0]

    plt.figure(figsize=(10, 4))
    plt.plot(change_signal, label="Emotion change score")
    plt.axhline(threshold, color="red", linestyle="--", label="Spike threshold")
    plt.scatter(spikes, change_signal[spikes], color="red", zorder=5, label="Detected change events")
    plt.xlabel("Frame")
    plt.ylabel("Aggregated blob change score")
    plt.title("Adaptive Grid + Gaussian Blob: Emotion Change Signal")
    plt.legend()
    plt.tight_layout()
    plt.savefig("emotion_change_signal.png", dpi=150)
    print(f"Saved plot to emotion_change_signal.png")
    print(f"Detected {len(spikes)} change event(s) at frames: {spikes.tolist()}")


def plot_emotion_scores(all_emotion_scores, title="Emotion Score Breakdown", out_path="emotion_scores.png"):
    """
    Bar chart of every candidate emotion's score for a single frame/comparison.
    This is the strongest visual proof for a technical audience: it shows
    the classifier's full 'confidence breakdown', not just the winning label,
    so colleagues can see HOW clearly one emotion won over the alternatives.
    """
    emotions = list(all_emotion_scores.keys())
    scores = [all_emotion_scores[e] for e in emotions]
    best_idx = int(np.argmax(scores))
    colors = ["#ff7f0e" if i == best_idx else "#4c72b0" for i in range(len(emotions))]

    plt.figure(figsize=(7, 4))
    bars = plt.bar(emotions, scores, color=colors)
    plt.axhline(EMOTION_CONFIRM_THRESHOLD, color="green", linestyle="--",
                label=f"confirm threshold ({EMOTION_CONFIRM_THRESHOLD})")
    plt.axhline(EMOTION_MINOR_THRESHOLD, color="gray", linestyle=":",
                label=f"minor threshold ({EMOTION_MINOR_THRESHOLD})")
    plt.ylabel("Signature match score")
    plt.title(title)
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    print(f"Saved emotion score breakdown to {out_path}")


def plot_emotion_timeline(emotion_history, out_path="emotion_timeline.png"):
    """
    Timeline of the raw classified label (before smoothing) across every
    frame of a video/webcam run. Good for showing a colleague the whole
    session at a glance -- e.g. a flat 'neutral' baseline with clear blocks
    of 'happy' or 'angry' appearing exactly when the expression happened.
    """
    if not emotion_history:
        print("No emotion history to plot.")
        return

    frames = [h[0] for h in emotion_history]
    labels = [h[1] for h in emotion_history]
    unique_labels = sorted(set(labels))
    label_to_y = {label: i for i, label in enumerate(unique_labels)}
    y_vals = [label_to_y[l] for l in labels]

    plt.figure(figsize=(10, 3))
    plt.step(frames, y_vals, where="post")
    plt.yticks(range(len(unique_labels)), unique_labels)
    plt.xlabel("Frame")
    plt.title("Emotion Label Over Time (raw, per-frame)")
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    print(f"Saved emotion timeline to {out_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", type=str, help="Path to a video file")
    parser.add_argument("--webcam", action="store_true", help="Use webcam (device 0)")
    parser.add_argument("--image1", type=str, help="Path to the 'before' image (use with --image2)")
    parser.add_argument("--image2", type=str, help="Path to the 'after' image (use with --image1)")
    parser.add_argument("--thermal", action="store_true",
                         help="Skip face detection and use the whole image -- use this for thermal images")
    parser.add_argument("--grid-threshold", type=float, default=15.0,
                         help="Activity level needed for a grid cell to subdivide. "
                              "Lower this (e.g. 0.3-3) for thermal images with subtler intensity deltas.")
    parser.add_argument("--split-metric", type=str, choices=["mean", "max"], default=None,
                         help="How a cell's activity is measured: 'mean' (spread-out changes) or "
                              "'max' (small localized hotspots -- recommended for thermal). "
                              "Defaults to 'max' when --thermal is set, 'mean' otherwise.")
    parser.add_argument("--max_frames", type=int, default=300)
    parser.add_argument("--show", action="store_true",
                         help="Show live visualization window (needs a display, won't work over SSH)")
    parser.add_argument("--no-save-video", action="store_true",
                         help="Skip saving the annotated grid+blob video (saved by default)")
    parser.add_argument("--no-save-spikes", action="store_true",
                         help="Skip saving individual spike-frame snapshots (saved by default)")
    args = parser.parse_args()

    if args.image1 and args.image2:
        # Two-still-image comparison mode: no video/webcam needed
        chosen_split_metric = args.split_metric or ("max" if args.thermal else "mean")
        compare_two_images(
            args.image1, args.image2,
            use_face_detection=not args.thermal,
            grid_threshold=args.grid_threshold,
            split_metric=chosen_split_metric,
        )

    elif args.webcam or args.video:
        source = 0 if args.webcam else args.video
        signal, descriptions, emotion_history = run_pipeline(
            source,
            max_frames=args.max_frames,
            show_video=args.show,
            save_video_path=None if args.no_save_video else "annotated_output.mp4",
            save_spike_frames=not args.no_save_spikes,
        )
        plot_change_signal(signal)
        plot_emotion_timeline(emotion_history)

    else:
        raise SystemExit("Provide --video <path>, --webcam, or both --image1 <path> and --image2 <path>")