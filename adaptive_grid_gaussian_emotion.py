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


# ----------------------------------------------------------------------
# 2. Adaptive grid (quadtree) driven by local activity
# ----------------------------------------------------------------------
class Cell:
    __slots__ = ("x", "y", "w", "h")

    def __init__(self, x, y, w, h):
        self.x, self.y, self.w, self.h = x, y, w, h


def build_adaptive_grid(activity_map, x=0, y=0, w=None, h=None,
                         depth=0, max_depth=3, min_size=12, threshold=15.0):
    """
    Recursively subdivide the activity_map into a quadtree.
    Cells with high mean activity get split further (finer resolution);
    low-activity cells stay coarse. Returns a flat list of Cell objects.
    """
    if w is None:
        h, w = activity_map.shape

    cells = []
    region = activity_map[y:y + h, x:x + w]
    if region.size == 0:
        return cells

    mean_activity = float(np.mean(region))

    should_split = (
        mean_activity > threshold
        and depth < max_depth
        and w > min_size * 2
        and h > min_size * 2
    )

    if should_split:
        hw, hh = w // 2, h // 2
        # four sub-quadrants
        cells += build_adaptive_grid(activity_map, x, y, hw, hh,
                                      depth + 1, max_depth, min_size, threshold)
        cells += build_adaptive_grid(activity_map, x + hw, y, w - hw, hh,
                                      depth + 1, max_depth, min_size, threshold)
        cells += build_adaptive_grid(activity_map, x, y + hh, hw, h - hh,
                                      depth + 1, max_depth, min_size, threshold)
        cells += build_adaptive_grid(activity_map, x + hw, y + hh, w - hw, h - hh,
                                      depth + 1, max_depth, min_size, threshold)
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
def draw_overlay(face_gray, grid, blobs, frame_change, is_spike=False, upscale=4):
    """
    Build an annotated, upscaled BGR frame showing:
      - the adaptive grid cells (green rectangles)
      - each cell's Gaussian blob centroid (dot, brighter = stronger activity)
      - the aggregated change score as text
      - a red flashing border + "CHANGE DETECTED" label when is_spike=True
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

    if is_spike:
        h_v, w_v = vis.shape[:2]
        cv2.rectangle(vis, (0, 0), (w_v - 1, h_v - 1), (0, 0, 255), 6)
        cv2.putText(vis, "CHANGE DETECTED", (5, h_v - 12),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)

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

    change_signal = []      # aggregated change score per frame
    annotated_frames = []   # stores each annotated visualization (for video + spike export)
    spike_flags = []        # True/False per frame, decided live using a rolling window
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

                vis = draw_overlay(face, grid, curr_blobs, frame_change, is_spike=is_spike)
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

    return change_signal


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


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", type=str, help="Path to a video file")
    parser.add_argument("--webcam", action="store_true", help="Use webcam (device 0)")
    parser.add_argument("--max_frames", type=int, default=300)
    parser.add_argument("--show", action="store_true",
                         help="Show live visualization window (needs a display, won't work over SSH)")
    parser.add_argument("--no-save-video", action="store_true",
                         help="Skip saving the annotated grid+blob video (saved by default)")
    parser.add_argument("--no-save-spikes", action="store_true",
                         help="Skip saving individual spike-frame snapshots (saved by default)")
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
    )
    plot_change_signal(signal)
