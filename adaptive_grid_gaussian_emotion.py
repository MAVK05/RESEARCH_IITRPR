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
import csv
import json
import os
from collections import Counter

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

    split_metric can be 'mean' (good for spread-out changes) or 'max'
    (better for subtle or localized thermal changes).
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
                                      depth + 1, max_depth, min_size, threshold,
                                      split_metric)
        cells += build_adaptive_grid(activity_map, x + hw, y, w - hw, hh,
                                      depth + 1, max_depth, min_size, threshold,
                                      split_metric)
        cells += build_adaptive_grid(activity_map, x, y + hh, hw, h - hh,
                                      depth + 1, max_depth, min_size, threshold,
                                      split_metric)
        cells += build_adaptive_grid(activity_map, x + hw, y + hh, w - hw, h - hh,
                                      depth + 1, max_depth, min_size, threshold,
                                      split_metric)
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
# 5. Visualization helpers (work without a display / over SSH)
# ----------------------------------------------------------------------
def build_emotion_summary(previous_label, current_label, intensity):
    """Return a compact summary for the live overlay and console output."""
    if previous_label == current_label:
        return f"emotion: {current_label} | intensity {intensity:.2f}"
    return f"change: {previous_label} -> {current_label} | intensity {intensity:.2f}"


def compute_motion_features(prev_face, current_face):
    """Compute coarse regional motion cues for a face pair."""
    if prev_face is None:
        return {
            "upper": 0.0,
            "lower": 0.0,
            "left": 0.0,
            "right": 0.0,
            "center": 0.0,
            "global": 0.0,
            "asymmetry": 0.0,
        }

    h, w = current_face.shape
    upper_h = max(1, h // 3)
    lower_h = h - upper_h
    mid_w = w // 3
    left_w = mid_w
    right_w = w - mid_w

    prev_upper = prev_face[:upper_h, :]
    prev_lower = prev_face[upper_h:, :]
    curr_upper = current_face[:upper_h, :]
    curr_lower = current_face[upper_h:, :]

    prev_left = prev_face[:, :left_w]
    prev_right = prev_face[:, right_w:]
    prev_center = prev_face[:, left_w:right_w]
    curr_left = current_face[:, :left_w]
    curr_right = current_face[:, right_w:]
    curr_center = current_face[:, left_w:right_w]

    upper_motion = float(np.mean(np.abs(curr_upper - prev_upper)))
    lower_motion = float(np.mean(np.abs(curr_lower - prev_lower)))
    left_motion = float(np.mean(np.abs(curr_left - prev_left)))
    right_motion = float(np.mean(np.abs(curr_right - prev_right)))
    center_motion = float(np.mean(np.abs(curr_center - prev_center)))
    global_motion = float(np.mean(np.abs(current_face.astype(np.float64) - prev_face.astype(np.float64))))
    asymmetry = abs(left_motion - right_motion)

    return {
        "upper": upper_motion,
        "lower": lower_motion,
        "left": left_motion,
        "right": right_motion,
        "center": center_motion,
        "global": global_motion,
        "asymmetry": asymmetry,
    }


def estimate_emotion_state_with_confidence(prev_face, current_face, frame_change=0.0, thermal=False):
    """Heuristic label with an interpretable confidence score for research reporting."""
    if prev_face is None:
        return "neutral", 0.0, 0.0

    features = compute_motion_features(prev_face, current_face)
    upper = features["upper"]
    lower = features["lower"]
    right = features["right"]
    center = features["center"]
    global_motion = features["global"]
    asymmetry = features["asymmetry"]

    if global_motion < 0.08 and frame_change < 0.3:
        intensity = max(0.0, min(1.4, 0.2 * frame_change + 0.15 * global_motion))
        return "neutral", intensity, 0.55

    # Conservative gate: weak motion should not be labeled as surprise.
    if global_motion < 0.2 and frame_change < 0.7:
        if lower > upper * 1.05:
            return "happy", max(0.0, min(1.4, 0.25 * frame_change + 0.1 * global_motion)), 0.5
        return "neutral", max(0.0, min(1.4, 0.18 * frame_change + 0.08 * global_motion)), 0.5

    scores = {
        "neutral": max(0.0, 1.2 - global_motion * 1.1 - frame_change * 0.12),
        "happy": max(0.0, lower - upper * 0.8) * 1.4 + max(0.0, lower - center * 0.8) * 0.6 + max(0.0, frame_change - 0.2) * 0.1,
        "sad": max(0.0, upper - lower * 0.8) * 1.0 + max(0.0, center - lower * 0.5) * 0.4 + max(0.0, 0.25 - global_motion) * 0.6,
        "angry": max(0.0, upper - lower * 0.6) * 1.1 + max(0.0, center - lower * 0.2) * 0.7 + asymmetry * 0.25 + frame_change * 0.12,
        "surprised": (upper + lower) * 0.55 + max(0.0, upper - lower) * 0.2 + frame_change * 0.05,
        "fear": (upper + lower) * 0.45 + asymmetry * 0.4 + frame_change * 0.05,
        "disgust": center * 1.1 + max(0.0, lower - upper) * 0.25 + asymmetry * 0.08,
        "stressed": global_motion * 1.35 + frame_change * 0.45 + max(0.0, upper - lower) * 0.2 + asymmetry * 0.18,
    }

    if thermal:
        for key in ["happy", "surprised", "stressed", "angry"]:
            scores[key] += 0.15
        scores["fear"] *= 0.75
    else:
        scores["stressed"] += 0.2

    best_label = max(scores, key=scores.get)
    best_score = scores[best_label]
    ordered_scores = sorted(scores.values(), reverse=True)
    second_score = ordered_scores[1] if len(ordered_scores) > 1 else 0.0
    intensity = min(5.0, 0.8 * frame_change + 1.8 * global_motion + max(0.0, best_score - second_score) * 0.6)

    if best_label == "neutral" and best_score < 0.2:
        return "neutral", intensity, 0.45

    margin = max(0.0, best_score - second_score)
    activity = min(1.0, 0.5 * frame_change + 0.5 * global_motion)
    confidence = float(np.clip(0.5 + 0.25 * min(1.0, margin / 1.5) + 0.25 * activity, 0.0, 1.0))
    return best_label, intensity, confidence


def estimate_emotion_state(prev_face, current_face, frame_change=0.0, thermal=False):
    """Backward-compatible wrapper for the heuristic emotion labeler."""
    label, intensity, _ = estimate_emotion_state_with_confidence(prev_face, current_face, frame_change=frame_change, thermal=thermal)
    return label, intensity


def save_prediction_log(predictions, csv_path):
    """Store per-frame predictions in a structured CSV for research analysis."""
    os.makedirs(os.path.dirname(csv_path) or ".", exist_ok=True)
    with open(csv_path, "w", newline="") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=["frame", "emotion_label", "intensity", "confidence", "spike", "frame_change", "face_detected"])
        writer.writeheader()
        for row in predictions:
            writer.writerow(row)


def load_predictions_csv(predictions_path):
    """Load frame-wise predictions from a CSV file into a dict keyed by frame."""
    if not os.path.exists(predictions_path):
        return {}

    predictions = {}
    with open(predictions_path, newline="") as csv_file:
        reader = csv.DictReader(csv_file)
        for row in reader:
            frame = int(float(row.get("frame", 0)))
            predictions[frame] = {
                "frame": frame,
                "emotion_label": row.get("emotion_label", "neutral"),
                "intensity": float(row.get("intensity", 0.0)),
                "confidence": float(row.get("confidence", 0.0)),
                "spike": row.get("spike", "False").lower() in {"true", "1", "yes"},
                "frame_change": float(row.get("frame_change", 0.0)),
                "face_detected": row.get("face_detected", "True").lower() in {"true", "1", "yes"},
            }
    return predictions


def load_ground_truth_csv(ground_truth_path):
    """Load a simple ground-truth CSV with either frame/emotion_label or frame/label columns."""
    if not os.path.exists(ground_truth_path):
        return {}

    with open(ground_truth_path, newline="") as csv_file:
        reader = csv.DictReader(csv_file)
        if reader.fieldnames is None:
            return {}

        key_field = None
        label_field = None
        for field in ["frame", "frame_id"]:
            if field in reader.fieldnames:
                key_field = field
                break
        for field in ["emotion_label", "label", "emotion", "target"]:
            if field in reader.fieldnames:
                label_field = field
                break
        if key_field is None or label_field is None:
            return {}

        ground_truth = {}
        for row in reader:
            frame = int(float(row[key_field]))
            ground_truth[frame] = row[label_field]
        return ground_truth


def evaluate_predictions(predictions_path, ground_truth_path):
    """Compute accuracy and per-class precision/recall/F1 metrics for research reporting."""
    predictions = load_predictions_csv(predictions_path)
    ground_truth = load_ground_truth_csv(ground_truth_path)

    common_frames = sorted(set(predictions) & set(ground_truth))
    total = len(common_frames)
    if total == 0:
        return {"accuracy": 0.0, "n_evaluated": 0, "class_metrics": {}}

    correct = 0
    class_metrics = {}
    labels = sorted({row["emotion_label"] for row in predictions.values()} | {label for label in ground_truth.values()})

    for frame in common_frames:
        pred_label = predictions[frame]["emotion_label"]
        truth_label = ground_truth[frame]
        if pred_label == truth_label:
            correct += 1

    for label in labels:
        tp = sum(1 for frame in common_frames if predictions[frame]["emotion_label"] == label and ground_truth[frame] == label)
        fp = sum(1 for frame in common_frames if predictions[frame]["emotion_label"] == label and ground_truth[frame] != label)
        fn = sum(1 for frame in common_frames if predictions[frame]["emotion_label"] != label and ground_truth[frame] == label)
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = 2.0 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
        class_metrics[label] = {
            "precision": round(precision, 3),
            "recall": round(recall, 3),
            "f1": round(f1, 3),
            "support": sum(1 for frame in common_frames if ground_truth[frame] == label),
        }

    return {
        "accuracy": round(correct / total, 3),
        "n_evaluated": total,
        "class_metrics": class_metrics,
    }


def build_research_summary(params, predictions, evaluation_metrics=None):
    """Create a compact JSON summary that is suitable for a research report."""
    labels = Counter(row["emotion_label"] for row in predictions) if predictions else Counter()
    intensities = [float(row["intensity"]) for row in predictions] if predictions else []
    confidences = [float(row["confidence"]) for row in predictions] if predictions else []

    summary = {
        "num_frames_processed": len(predictions),
        "num_change_events": sum(1 for row in predictions if row.get("spike", False)),
        "label_distribution": dict(labels),
        "mean_intensity": round(float(np.mean(intensities)) if intensities else 0.0, 3),
        "max_intensity": round(float(np.max(intensities)) if intensities else 0.0, 3),
        "mean_confidence": round(float(np.mean(confidences)) if confidences else 0.0, 3),
        "parameters": params,
    }
    if evaluation_metrics is not None:
        summary["evaluation"] = evaluation_metrics
    return summary


def write_research_summary(summary_path, summary):
    """Write a JSON summary file for easy sharing with collaborators or reviewers."""
    os.makedirs(os.path.dirname(summary_path) or ".", exist_ok=True)
    with open(summary_path, "w") as handle:
        json.dump(summary, handle, indent=2)


def preprocess_face_for_analysis(face_gray, thermal=False):
    """Improve contrast and visibility for grayscale or thermal-like frames."""
    img = face_gray.astype(np.float32)

    if thermal:
        # boost subtle contrast while keeping structure visible
        img = cv2.equalizeHist(np.uint8(np.clip(img, 0, 255)))
        img = cv2.GaussianBlur(img, (3, 3), 0)
        img = cv2.medianBlur(img, 3)
        img = cv2.normalize(img, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    else:
        img = cv2.equalizeHist(np.uint8(np.clip(img, 0, 255)))
        img = cv2.GaussianBlur(img, (3, 3), 0)
        img = cv2.normalize(img, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)

    return img


def draw_overlay(face_gray, grid, blobs, frame_change, is_spike=False, emotion_summary=None,
                 upscale=4):
    """
    Build an annotated, upscaled BGR frame showing:
      - the adaptive grid cells (green rectangles)
      - each cell's Gaussian blob centroid (dot, brighter = stronger activity)
      - the aggregated change score as text
      - a red flashing border + "CHANGE DETECTED" label when is_spike=True
    upscale makes the 128x128 face big enough to actually see detail.
    """
    enhanced = preprocess_face_for_analysis(face_gray, thermal=False)
    vis = cv2.cvtColor(enhanced, cv2.COLOR_GRAY2BGR)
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
        cv2.putText(vis, emotion_summary[:80], (5, 38),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 165, 255), 1)

    if is_spike:
        h_v, w_v = vis.shape[:2]
        cv2.rectangle(vis, (0, 0), (w_v - 1, h_v - 1), (0, 0, 255), 6)
        cv2.putText(vis, "CHANGE DETECTED", (5, h_v - 12),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)

    h_v, w_v = vis.shape[:2]
    if frame_change > 0.8:
        cv2.putText(vis, "strong motion", (5, h_v - 34),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 0), 1)

    return vis


# ----------------------------------------------------------------------
# 6. Main pipeline
# ----------------------------------------------------------------------
def run_pipeline(source, max_frames=300, show_video=False,
                  save_video_path="annotated_output.mp4",
                  save_spike_frames=True, spike_frames_dir="spike_frames",
                  csv_path="emotion_changes.csv", thermal=False,
                  grid_threshold=15.0, split_metric="mean",
                  min_change_threshold=0.6, output_dir="research_outputs",
                  summary_path=None, ground_truth_csv=None):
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
    confirmed_emotion_label = "neutral"
    emotion_summary = "emotion: neutral | intensity 0.00"

    change_signal = []      # aggregated change score per frame
    annotated_frames = []   # stores each annotated visualization (for video + spike export)
    spike_flags = []        # True/False per frame, decided live using a rolling window
    predictions = []        # structured frame-wise predictions for research analysis
    frame_idx = 0

    writer = None  # created lazily once we know the annotated frame size
    rolling_window = 30  # how many recent frames define "normal" for live spike detection

    os.makedirs(output_dir, exist_ok=True)
    root_csv_path = os.path.abspath("emotion_changes.csv")
    output_csv_path = os.path.abspath(os.path.join(output_dir, os.path.basename(csv_path))) if not os.path.isabs(csv_path) else os.path.abspath(csv_path)
    if save_video_path is not None and not os.path.isabs(save_video_path):
        save_video_path = os.path.join(output_dir, save_video_path)
    if summary_path is None:
        summary_path = os.path.join(output_dir, "research_summary.json")
    if not os.path.isabs(summary_path):
        summary_path = os.path.join(output_dir, summary_path)
    if not os.path.isabs(spike_frames_dir):
        spike_frames_dir = os.path.join(output_dir, spike_frames_dir)

    csv_paths = [root_csv_path, output_csv_path]
    for path in csv_paths:
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        if not os.path.exists(path):
            with open(path, "w", newline="") as csv_file:
                csv.writer(csv_file).writerow(["frame", "emotion_change", "intensity"])

    with open(root_csv_path, "a", newline="") as root_csv_file, open(output_csv_path, "a", newline="") as output_csv_file:
        writer_csv_root = csv.writer(root_csv_file)
        writer_csv_output = csv.writer(output_csv_file)
        writer_csv_root.writerow(["frame", "emotion_change", "intensity"])
        writer_csv_output.writerow(["frame", "emotion_change", "intensity"])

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
                face = preprocess_face_for_analysis(face, thermal=thermal)

                if prev_gray_face is not None:
                    # activity map = absolute frame difference (drives grid adaptivity)
                    activity_map = cv2.absdiff(face, prev_gray_face).astype(np.float64)

                    grid = build_adaptive_grid(activity_map, max_depth=3,
                                                min_size=12, threshold=grid_threshold,
                                                split_metric=split_metric)

                    curr_blobs = [fit_gaussian_blob(activity_map, c) for c in grid]

                    if prev_blobs is not None and len(prev_blobs) == len(curr_blobs):
                        scores = [blob_change_score(pb, cb)
                                  for pb, cb in zip(prev_blobs, curr_blobs)]
                        frame_change = float(np.mean(scores))
                    else:
                        frame_change = 0.0

                    change_signal.append(frame_change)
                    prev_blobs = curr_blobs

                    recent = change_signal[-rolling_window:]
                    is_spike = False
                    if len(recent) >= 10:  # need a few frames before "normal" is meaningful
                        r_mean, r_std = np.mean(recent), np.std(recent)
                        if r_std > 1e-6 and frame_change > r_mean + 2.0 * r_std:
                            is_spike = True
                    spike_flags.append(is_spike)

                    emotion_label, emotion_intensity, confidence = estimate_emotion_state_with_confidence(
                        prev_gray_face, face, frame_change=frame_change, thermal=thermal
                    )

                    predictions.append({
                        "frame": frame_idx,
                        "emotion_label": emotion_label,
                        "intensity": round(emotion_intensity, 3),
                        "confidence": round(confidence, 3),
                        "spike": bool(is_spike),
                        "frame_change": round(frame_change, 4),
                        "face_detected": True,
                    })

                    if emotion_label != confirmed_emotion_label and (
                        is_spike or emotion_intensity >= min_change_threshold
                    ):
                        previous_label = confirmed_emotion_label
                        confirmed_emotion_label = emotion_label
                        emotion_summary = build_emotion_summary(previous_label, confirmed_emotion_label,
                                                                 emotion_intensity)
                        print(f"[frame {frame_idx}] EMOTION CHANGE: {previous_label} -> {confirmed_emotion_label} "
                              f"(intensity {emotion_intensity:.2f})")
                        writer_csv_root.writerow([frame_idx, f"{previous_label} -> {confirmed_emotion_label}", f"{emotion_intensity:.2f}"])
                        writer_csv_output.writerow([frame_idx, f"{previous_label} -> {confirmed_emotion_label}", f"{emotion_intensity:.2f}"])
                    else:
                        emotion_summary = build_emotion_summary(confirmed_emotion_label,
                                                                 confirmed_emotion_label,
                                                                 emotion_intensity)

                    vis = draw_overlay(face, grid, curr_blobs, frame_change, is_spike=is_spike,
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
                    predictions.append({
                        "frame": frame_idx,
                        "emotion_label": "neutral",
                        "intensity": 0.0,
                        "confidence": 0.0,
                        "spike": False,
                        "frame_change": 0.0,
                        "face_detected": True,
                    })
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
        os.makedirs(spike_frames_dir, exist_ok=True)
        spikes = np.where(spike_flags)[0]
        for s in spikes:
            out_path = os.path.join(spike_frames_dir, f"spike_frame_{s}.png")
            cv2.imwrite(out_path, annotated_frames[s])
        if len(spikes) > 0:
            print(f"Saved {len(spikes)} spike snapshot(s) to {spike_frames_dir}/")

    prediction_csv_path = os.path.join(output_dir, "predictions.csv")
    save_prediction_log(predictions, prediction_csv_path)

    evaluation_metrics = None
    if ground_truth_csv is not None:
        evaluation_metrics = evaluate_predictions(prediction_csv_path, ground_truth_csv)

    summary = build_research_summary(
        params={
            "thermal": thermal,
            "grid_threshold": grid_threshold,
            "split_metric": split_metric,
            "min_change_threshold": min_change_threshold,
            "max_frames": max_frames,
        },
        predictions=predictions,
        evaluation_metrics=evaluation_metrics,
    )
    write_research_summary(summary_path, summary)

    print(f"Saved emotion change log to {root_csv_path} and {output_csv_path}")
    print(f"Saved per-frame predictions to {prediction_csv_path}")
    print(f"Saved research summary to {summary_path}")
    return change_signal


def plot_change_signal(change_signal, spike_threshold_std=2.0, output_path="emotion_change_signal.png"):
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
    plt.savefig(output_path, dpi=150)
    print(f"Saved plot to {output_path}")
    print(f"Detected {len(spikes)} change event(s) at frames: {spikes.tolist()}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", type=str, help="Path to a video file")
    parser.add_argument("--webcam", action="store_true", help="Use webcam (device 0)")
    parser.add_argument("--max_frames", type=int, default=300)
    parser.add_argument("--show", action="store_true",
                         help="Show live visualization window (needs a display, won't work over SSH)")
    parser.add_argument("--thermal", action="store_true",
                         help="Enable thermal-friendly analysis with lower thresholds and broader subtle-change detection")
    parser.add_argument("--grid-threshold", type=float, default=15.0,
                         help="Activity threshold for adaptive grid splitting")
    parser.add_argument("--split-metric", type=str, choices=["mean", "max"], default="mean",
                         help="How to measure cell activity: 'mean' or 'max' (better for thermal data)")
    parser.add_argument("--min-change-threshold", type=float, default=0.6,
                         help="Minimum intensity needed to log an emotion-change event")
    parser.add_argument("--no-save-video", action="store_true",
                         help="Skip saving the annotated grid+blob video (saved by default)")
    parser.add_argument("--no-save-spikes", action="store_true",
                         help="Skip saving individual spike-frame snapshots (saved by default)")
    parser.add_argument("--output-dir", type=str, default="research_outputs",
                         help="Directory for CSV logs, summary JSON, plots, and spike snapshots")
    parser.add_argument("--ground-truth-csv", type=str, default=None,
                         help="Optional CSV with frame and emotion_label columns for evaluation")
    args = parser.parse_args()

    if args.webcam:
        source = 0
    elif args.video:
        source = args.video
    else:
        raise SystemExit("Provide --video <path> or --webcam")

    signal = run_pipeline(
        source,
        max_frames=args.max_frames,
        show_video=args.show,
        save_video_path=None if args.no_save_video else "annotated_output.mp4",
        save_spike_frames=not args.no_save_spikes,
        csv_path="emotion_changes.csv",
        thermal=args.thermal,
        grid_threshold=min(args.grid_threshold, 2.0) if args.thermal else args.grid_threshold,
        split_metric="max" if args.thermal else args.split_metric,
        min_change_threshold=0.25 if args.thermal else args.min_change_threshold,
        output_dir=args.output_dir,
        ground_truth_csv=args.ground_truth_csv,
    )
    plot_change_signal(signal, output_path=os.path.join(args.output_dir, "emotion_change_signal.png"))
