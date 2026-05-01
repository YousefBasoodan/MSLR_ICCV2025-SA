"""
test_pkl_signer01.py
Runs inference on signer 01 clips using PKL keypoints (same as training).
Compares to si_train_info.json ground truth using sclite.
"""
import sys
import os
import json
import pickle
import numpy as np
import torch
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from live_inference import preprocess, build_model, load_config, load_gloss_dict, run_inference
from sclite_eval import run_sclite

POSE_IDX = list(range(61, 86)) + list(range(0, 21)) + list(range(21, 42)) + list(range(42, 61))
PKL_PATH = 'datasets/pose_data_isharah2000_hands_lips_body_phase2_SI.pkl'


def main():
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")

    cfg        = load_config('configs/Double_Cosign_si.yaml')
    gloss_dict = load_gloss_dict('datasets/mslr2025/si_gloss_dict.json')
    print("Loading model...")
    model = build_model(cfg, gloss_dict, device)
    print("Model loaded.\n")

    # Load first 500 signer 01 clips from si_train_info.json
    with open('datasets/mslr2025/si_train_info.json', encoding='utf-8') as f:
        train_data = json.load(f)
    signer01 = [x for x in train_data if x['signer'] == '01'][:500]
    print(f"Signer 01 clips (first 500): {len(signer01)}")

    print(f"Loading PKL...")
    with open(PKL_PATH, 'rb') as f:
        kps_global = pickle.load(f)
    print(f"PKL loaded.\n")

    predictions  = {}
    ground_truth = {}
    skipped = 0

    for item in tqdm(signer01, desc='Inferring'):
        video_id  = item['video_id']
        ref_gloss = item['gloss_sequence'].strip()

        if video_id not in kps_global:
            skipped += 1
            continue

        raw = np.array(kps_global[video_id]['keypoints'], dtype=np.float32)
        kps = raw[:, POSE_IDX, :2]

        try:
            data = preprocess(kps)
            pred = run_inference(model, data, device)
        except Exception as e:
            print(f"\nError on {video_id}: {e}")
            pred = ''

        predictions[video_id]  = pred
        ground_truth[video_id] = ref_gloss

    print("\nRunning sclite evaluation...")
    wer = run_sclite(predictions, ground_truth, work_dir='/tmp/signer01_sclite')

    exact = sum(1 for vid in predictions if predictions[vid] == ground_truth[vid])
    print(f"\n{'='*40}")
    print(f"Clips evaluated : {len(predictions)}")
    print(f"Clips skipped   : {skipped}")
    print(f"Exact matches   : {exact}/{len(predictions)}")
    print(f"WER (sclite)    : {wer:.2f}%")
    print(f"{'='*40}")


if __name__ == '__main__':
    main()
