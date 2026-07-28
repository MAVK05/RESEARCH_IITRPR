import numpy as np

from adaptive_grid_gaussian_emotion import estimate_emotion_state


def test_happy_is_detected_when_lower_face_motion_is_stronger():
    prev = np.zeros((64, 64), dtype=np.uint8)
    curr = np.zeros((64, 64), dtype=np.uint8)
    curr[32:, :] = 20

    label, intensity = estimate_emotion_state(prev, curr, frame_change=1.2, thermal=False)

    assert label == "happy"
    assert intensity > 0.0


def test_thermal_mode_keeps_subtle_changes_visible():
    prev = np.zeros((64, 64), dtype=np.uint8)
    curr = np.full((64, 64), 10, dtype=np.uint8)

    label, intensity = estimate_emotion_state(prev, curr, frame_change=0.2, thermal=True)

    assert label in {"neutral", "happy", "sad", "angry", "surprised", "fear", "disgust", "stressed"}
    assert intensity > 0.0
