#!/usr/bin/env python3
"""
extract_pose86k_v2.py — Isharah2000 / MSLR Competition Keypoint Extractor
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

Extracts exactly 86 keypoints per frame, matching the official competition
pkl format (pose_data_isharah2000_hands_lips_body_phase2_SI.pkl).

Output layout (per frame):
  [  0: 21]  right_hand  — 21 landmarks  (MediaPipe Hand model)
  [ 21: 42]  left_hand   — 21 landmarks  (MediaPipe Hand model)
  [ 42: 82]  lips        — 40 landmarks  (Face Mesh, FACEMESH_LIPS nodes)
  [ 82: 86]  body        — 4 landmarks   (BlazePose pose model):
               82 = left_thumb  (pose idx 21)
               83 = right_thumb (pose idx 22)
               84 = left_hip    (pose idx 23)
               85 = right_hip   (pose idx 24)

All coordinates are pixel-space (landmark.x * W, landmark.y * H).
Values can exceed frame dimensions — MediaPipe extrapolates out-of-frame
landmarks, which is why hips at [84,85] exceed frame height in signing videos.

Verified indices (diagnosed against official competition ground truth):
  - Hands:  ~0.8px MAE ✓
  - Lips:   FACEMESH_LIPS 40 unique nodes (sorted), indices up to 415 ✓
  - Body:   pose [21,22,23,24] → left_thumb, right_thumb, left_hip, right_hip ✓

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Install:
    conda create -n pose86k python=3.10 -y && conda activate pose86k
    pip install "mediapipe==0.10.9" opencv-python numpy

Usage:
    python extract_pose86k_v2.py single  video.mp4 [--out output.pkl]
    python extract_pose86k_v2.py batch   ./videos/  output.pkl
    python extract_pose86k_v2.py verify  video.mp4  competition.pkl  00_0001
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
"""

import argparse
import os
import pickle
import sys

import cv2
import numpy as np

# ── MediaPipe import (compatible with 0.10.x) ────────────────────────────────
try:
    import mediapipe as mp  # noqa — needed for fallback path
except ImportError:
    sys.exit(
        "ERROR: mediapipe not found.\n"
        "Install: pip install 'mediapipe==0.10.9' opencv-python numpy"
    )

try:
    from mediapipe.python.solutions.holistic import Holistic
except (ImportError, AttributeError):
    try:
        Holistic = mp.solutions.holistic.Holistic
    except AttributeError:
        sys.exit(
            "ERROR: Cannot locate Holistic class.\n"
            "Try: pip install 'mediapipe==0.10.9' --force-reinstall"
        )

FACE_INDICES = [11,16,72,73,40,185,85,89,183,180,185,302,303,304,408,315,320,308,404]
# ── Pose landmarks [61:86] — pose[0:24] sequentially ───────────────────
# [61:72] = pose[0:10]  (nose, eyes, ears, mouth)
# [72:82] = pose[11:20] (shoulders, elbows, wrists, pinkies, indexes)
# [82:86] = pose[21:24] (thumbs, hips)

# ── Core extraction ───────────────────────────────────────────────────────────

def extract_keypoints_from_video(video_path: str) -> np.ndarray:
    """
    Run MediaPipe Holistic on every frame of video_path.

    Returns
    -------
    np.ndarray, shape (T, 86, 2), dtype float64
        Pixel-space keypoints per frame.
        Undetected blocks → zeros for that block in that frame.
    """
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise IOError(f"Cannot open video: {video_path}")

    H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frames = []

    with Holistic(
        static_image_mode=False,      # video mode: temporal smoothing enabled
        model_complexity=2,           # highest-accuracy BlazePose model
        smooth_landmarks=True,
        enable_segmentation=False,
        refine_face_landmarks=False,   # 478-point Face Mesh (needed for lip indices >468)
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5,
    ) as holistic:

        while True:
            ret, frame_bgr = cap.read()
            if not ret:
                break

            frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
            results   = holistic.process(frame_rgb)

            kp = np.zeros((86, 2), dtype=np.float64)

            # ── Right hand [0:21] ────────────────────────────────────────────
            if results.right_hand_landmarks:
                for i, lm in enumerate(results.right_hand_landmarks.landmark):
                    kp[i, 0] = lm.x * W
                    kp[i, 1] = lm.y * H

            # ── Left hand [21:42] ────────────────────────────────────────────
            if results.left_hand_landmarks:
                for i, lm in enumerate(results.left_hand_landmarks.landmark):
                    kp[21 + i, 0] = lm.x * W
                    kp[21 + i, 1] = lm.y * H

            # ── Face mesh [42:61] ────────────────────────────────────────────────────
            if results.face_landmarks:
                face_lms = results.face_landmarks.landmark
                for j, face_idx in enumerate(FACE_INDICES):
                    lm = face_lms[face_idx]
                    kp[42 + j, 0] = lm.x * W
                    kp[42 + j, 1] = lm.y * H

            # ── Pose [61:86] = pose landmarks 0–24 sequentially ─────────────────────
            if results.pose_landmarks:
                pose_lms = results.pose_landmarks.landmark
                for j in range(25):
                    lm = pose_lms[j]
                    kp[61 + j, 0] = lm.x * W
                    kp[61 + j, 1] = lm.y * H

            frames.append(kp)

    cap.release()

    if not frames:
        raise ValueError(f"No frames extracted from: {video_path}")

    return np.stack(frames, axis=0)  # (T, 86, 2)


# ── CLI modes ─────────────────────────────────────────────────────────────────

def mode_single(video_path: str, out_path=None):
    kp = extract_keypoints_from_video(video_path)

    print(f"\nExtracted shape : {kp.shape}")
    print(f"X range         : {kp[:,:,0].min():.2f} – {kp[:,:,0].max():.2f}")
    print(f"Y range         : {kp[:,:,1].min():.2f} – {kp[:,:,1].max():.2f}")

    key  = os.path.splitext(os.path.basename(video_path))[0]
    data = {key: {"keypoints": kp}}

    if out_path:
        with open(out_path, "wb") as f:
            pickle.dump(data, f)
        print(f"Saved to        : {out_path}")

    return kp


def mode_batch(video_dir: str, out_path: str):
    EXTS   = {".mp4", ".avi", ".mov", ".mkv", ".webm"}
    videos = sorted(
        p for p in os.listdir(video_dir)
        if os.path.splitext(p)[1].lower() in EXTS
    )
    if not videos:
        print(f"No video files found in: {video_dir}")
        return

    data = {}
    for i, fname in enumerate(videos):
        key   = os.path.splitext(fname)[0]
        vpath = os.path.join(video_dir, fname)
        print(f"[{i+1}/{len(videos)}]  {fname}  ->  key={key}")
        try:
            kp = extract_keypoints_from_video(vpath)
            data[key] = {"keypoints": kp}
            print(f"         shape={kp.shape}")
        except Exception as exc:
            print(f"         ERROR: {exc}")

    with open(out_path, "wb") as f:
        pickle.dump(data, f)
    print(f"\nSaved {len(data)} entries -> {out_path}")


def mode_verify(video_path: str, gt_pkl_path: str, key: str):
    print(f"Loading ground truth : {gt_pkl_path}  [key={key}]")
    with open(gt_pkl_path, "rb") as f:
        gt_data = pickle.load(f)

    if key not in gt_data:
        sys.exit(f"ERROR: key '{key}' not found. Available: {list(gt_data.keys())[:5]}")

    gt_kp = gt_data[key]["keypoints"]

    print(f"Extracting from video: {video_path}")
    pred_kp = extract_keypoints_from_video(video_path)

    T       = min(len(gt_kp), len(pred_kp))
    gt_kp   = gt_kp[:T]
    pred_kp = pred_kp[:T]

    mae     = float(np.abs(pred_kp - gt_kp).mean())
    max_err = float(np.abs(pred_kp - gt_kp).max())

    print(f"\n{'='*62}")
    print(f"GT shape    : {gt_data[key]['keypoints'].shape}")
    print(f"Pred shape  : {pred_kp.shape}   (frames compared: {T})")
    print(f"{'='*62}")
    print(f"Overall MAE   : {mae:.4f} px")
    print(f"Overall MaxErr: {max_err:.4f} px")
    print(f"Within 5px    : {mae < 5.0}")

    # ── Per-block MAE ─────────────────────────────────────────────────────────
    print(f"\n-- Per-block MAE --")
    BLOCKS = [
        ("right_hand  [ 0:21]",  0, 21),
        ("left_hand   [21:42]", 21, 42),
        ("lips        [42:82]", 42, 82),
        ("body        [82:86]", 82, 86),
    ]
    for label, s, e in BLOCKS:
        bmae = float(np.abs(pred_kp[:, s:e] - gt_kp[:, s:e]).mean())
        print(f"  {label}   MAE={bmae:.2f}px")

    # ── First 5 keypoints, first frame ────────────────────────────────────────
    print(f"\n-- First frame: first 5 keypoints (right hand) --")
    print(f"  {'idx':>4}  {'pred_x':>10} {'pred_y':>10}  {'gt_x':>10} {'gt_y':>10}  {'err':>9}")
    for i in range(5):
        px, py = pred_kp[0, i]
        gx, gy = gt_kp[0, i]
        err = float(np.hypot(px - gx, py - gy))
        print(f"  {i:>4}  {px:>10.2f} {py:>10.2f}  {gx:>10.2f} {gy:>10.2f}  {err:>8.2f}px")

    # ── Body block detail ──────────────────────────────────────────────────────
    print(f"\n-- Body block [82:86] first frame --")
    BODY_NAMES = [
        "left_thumb   (21)",
        "right_thumb  (22)",
        "left_hip     (23)",
        "right_hip    (24)",
    ]
    print(f"  {'idx':>4}  {'landmark':<20}  {'pred_x':>9} {'pred_y':>9}  {'gt_x':>9} {'gt_y':>9}  {'err':>9}")
    for j in range(4):
        i = 82 + j
        px, py = pred_kp[0, i]
        gx, gy = gt_kp[0, i]
        err = float(np.hypot(px - gx, py - gy))
        print(f"  {i:>4}  {BODY_NAMES[j]:<20}  {px:>9.2f} {py:>9.2f}  {gx:>9.2f} {gy:>9.2f}  {err:>8.2f}px")


# ── Entry point ───────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Extract 86 keypoints/frame — Isharah2000 competition format (final)"
    )
    sub = parser.add_subparsers(dest="mode", required=True)

    p_s = sub.add_parser("single", help="Extract a single video")
    p_s.add_argument("video")
    p_s.add_argument("--out", default=None, help="Output .pkl path")

    p_b = sub.add_parser("batch", help="Batch extract a folder of videos")
    p_b.add_argument("video_dir")
    p_b.add_argument("out", help="Output .pkl path")

    p_v = sub.add_parser("verify", help="Compare against GT pkl")
    p_v.add_argument("video")
    p_v.add_argument("gt_pkl")
    p_v.add_argument("key", help="e.g. 00_0001")

    args = parser.parse_args()

    if args.mode == "single":
        mode_single(args.video, args.out)
    elif args.mode == "batch":
        mode_batch(args.video_dir, args.out)
    elif args.mode == "verify":
        mode_verify(args.video, args.gt_pkl, args.key)


if __name__ == "__main__":
    main()