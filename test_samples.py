"""
Test live_inference.py pipeline on 20 random dev samples.
Shows: video ID, ground truth, prediction, and whether correct.
"""
import sys
import os
import json
import pickle
import random
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from live_inference import preprocess, build_model, load_config, load_gloss_dict, run_inference
import torch

POSE_IDX = list(range(61, 86)) + list(range(0, 21)) + list(range(21, 42)) + list(range(42, 61))
N_SAMPLES = 20
RANDOM_SEED = 42


def main():
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}\n")

    cfg        = load_config('configs/Double_Cosign_si.yaml')
    gloss_dict = load_gloss_dict('datasets/mslr2025/si_gloss_dict.json')
    print("Loading model...")
    model = build_model(cfg, gloss_dict, device)
    print("Model loaded.\n")

    with open('datasets/mslr2025/si_dev_info.json', encoding='utf-8') as f:
        dev_info = json.load(f)

    with open('datasets/pose_data_isharah2000_hands_lips_body_phase2_SI.pkl', 'rb') as f:
        kps_global = pickle.load(f)

    # Pick N_SAMPLES random samples
    random.seed(RANDOM_SEED)
    samples = random.sample(dev_info, N_SAMPLES)

    print(f"{'='*70}")
    print(f"{'#':<4} {'Video ID':<12} {'Ground Truth':<25} {'Prediction':<25}")
    print(f"{'='*70}")

    correct = 0
    for i, item in enumerate(samples, 1):
        video_id = item['video_id']
        ref      = item['gloss_sequence'].strip()

        if video_id not in kps_global:
            print(f"{i:<4} {video_id:<12} {'[not in pkl]':<25}")
            continue

        raw = np.array(kps_global[video_id]['keypoints'], dtype=np.float32)
        kps = raw[:, POSE_IDX, :2]

        try:
            data = preprocess(kps)
            pred = run_inference(model, data, device)
        except Exception as e:
            pred = f'[ERROR: {e}]'

        match = '✓' if pred.strip() == ref else '✗'
        if pred.strip() == ref:
            correct += 1

        print(f"{i:<4} {video_id:<12} {ref:<25} {pred:<25} {match}")

    print(f"{'='*70}")
    print(f"Exact match: {correct}/{N_SAMPLES}")


if __name__ == '__main__':
    main()
