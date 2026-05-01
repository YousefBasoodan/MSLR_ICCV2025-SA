"""
test_video_inference.py
Tests the full live-inference pipeline on raw Isharah video frames (signer 02).
Pipeline: frame → MediaPipe → keypoints → preprocess → model → prediction
Compares against official si_dev_info.json ground truth using sclite.

Clips: 02_0001 to 02_0999, excluding 02_0451 to 02_0500.
Batch size: 4 (same as validate_wer.py and original main.py).
"""
import sys
import os
import json
import glob
import numpy as np
import cv2
import torch
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from live_inference import (
    extract_keypoints, preprocess, build_model,
    load_config, load_gloss_dict, _HolisticClass,
)
from sclite_eval import run_sclite
from validate_wer import run_batch   # batch inference (batch_size=4)

TEST_BATCH_SIZE = 4

# ── Paths ─────────────────────────────────────────────────────────────────────
# EDIT FRAMES_ROOT to point at the folder that contains the per-clip frame
# subfolders (each subfolder named like "02_0001/" with frame0000.jpg ...).
FRAMES_ROOT = './frames/signer02'
DEV_INFO    = 'datasets/mslr2025/si_dev_info.json'

def load_official_gt(path):
    """Load all 949 dev clips from si_dev_info.json — same clips as validate_wer.py (2.10%)."""
    with open(path, encoding='utf-8') as f:
        data = json.load(f)
    return {x['video_id']: x['gloss_sequence'].strip() for x in data}


def get_frame_paths(video_id):
    folder = os.path.join(FRAMES_ROOT, video_id)
    if not os.path.isdir(folder):
        return []
    return sorted(glob.glob(os.path.join(folder, 'frame*.jpg')))


def extract_clip_keypoints(frame_paths, holistic):
    buf, prev_kps = [], None
    for fp in frame_paths:
        frame = cv2.imread(fp)
        if frame is None:
            continue
        h, w      = frame.shape[:2]
        rgb       = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results   = holistic.process(rgb)
        kps, _, _ = extract_keypoints(results, h, w, prev_kps)
        prev_kps  = kps.copy()
        buf.append(kps)
    return buf


# ── Main ──────────────────────────────────────────────────────────────────────
def main():
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")

    cfg        = load_config('configs/Double_Cosign_si.yaml')
    gloss_dict = load_gloss_dict('datasets/mslr2025/si_gloss_dict.json')
    print("Loading model...")
    model = build_model(cfg, gloss_dict, device)
    print("Model loaded.\n")

    # Holistic — matches official PKL extraction (mediapipe 0.10.9, model_complexity=2)
    holistic = _HolisticClass(
        static_image_mode=False,
        model_complexity=2,
        smooth_landmarks=True,
        enable_segmentation=False,
        refine_face_landmarks=False,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5,
    )

    ground_truth = load_official_gt(DEV_INFO)
    print(f"Official GT clips : {len(ground_truth)} (same as validate_wer.py)")
    print(f"Frames root       : {FRAMES_ROOT}\n")

    # ── Step 1: preprocess all clips ─────────────────────────────────────────
    print("Extracting keypoints + preprocessing...")
    all_data    = []
    all_lengths = []
    all_ids     = []
    skipped     = 0

    for video_id in tqdm(sorted(ground_truth.keys()), desc='Extracting'):
        frame_paths = get_frame_paths(video_id)
        if not frame_paths:
            skipped += 1
            continue

        buf = extract_clip_keypoints(frame_paths, holistic)
        if len(buf) < 4:
            skipped += 1
            continue

        try:
            data = preprocess(buf)
            all_data.append(data)
            all_lengths.append(len(data))
            all_ids.append(video_id)
        except Exception as e:
            print(f"\nPreprocess error on {video_id}: {e}")
            skipped += 1

    print(f"Preprocessed: {len(all_data)} clips, skipped: {skipped}\n")

    # ── Step 2: batched inference (batch_size=4) ──────────────────────────────
    print("Running batched inference (batch_size=4)...")
    predictions = {}

    for i in tqdm(range(0, len(all_data), TEST_BATCH_SIZE), desc='Inferring'):
        batch_data    = all_data[i : i + TEST_BATCH_SIZE]
        batch_lengths = all_lengths[i : i + TEST_BATCH_SIZE]
        batch_ids     = all_ids[i : i + TEST_BATCH_SIZE]

        results = run_batch(model, batch_data, batch_lengths, device)

        for vid, pred in zip(batch_ids, results):
            predictions[vid] = pred

    # ── Step 3: sclite evaluation ─────────────────────────────────────────────
    eval_preds = {vid: predictions[vid] for vid in predictions if vid in ground_truth}
    eval_gt    = {vid: ground_truth[vid] for vid in eval_preds}

    print(f"\nClips with frames : {len(predictions)}/{len(ground_truth)}")
    print(f"Clips evaluated   : {len(eval_preds)}")
    print("\nRunning sclite evaluation...")
    wer = run_sclite(eval_preds, eval_gt,
                     work_dir='/tmp/signer02_video_sclite',
                     official_stm='./evaluation/slr_eval/mslr-si-groundtruth-dev.stm')

    exact = sum(1 for vid in eval_preds if eval_preds[vid] == eval_gt[vid])
    print(f"\n{'='*60}")
    print(f"Clips evaluated   : {len(eval_preds)}")
    print(f"Exact matches     : {exact}/{len(eval_preds)} ({exact/len(eval_preds)*100:.1f}%)")
    print(f"WER (sclite)      : {wer:.2f}%")
    print(f"Reference (PKL)   : 2.10%")
    print(f"{'='*60}")

    out = 'video_inference_results.txt'
    with open(out, 'w', encoding='utf-8') as f:
        f.write(f"WER (sclite): {wer:.2f}% | Exact: {exact}/{len(eval_preds)}\n\n")
        f.write(f"{'ID':<12} {'Ground Truth':<40} {'Prediction':<40} {'OK'}\n")
        f.write('-' * 95 + '\n')
        for vid in sorted(eval_preds):
            ref, hyp = eval_gt[vid], eval_preds[vid]
            f.write(f"{vid:<12} {ref:<40} {hyp:<40} {'✓' if ref==hyp else '✗'}\n")
    print(f"Results saved to: {out}")


if __name__ == '__main__':
    main()
