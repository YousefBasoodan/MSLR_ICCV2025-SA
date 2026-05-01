"""
Validation script — runs our preprocess pipeline on the dev pkl
and reports WER using sclite (same tool as the paper).
Uses batch_size=4 to match original main.py exactly.
Target: 2.20%
"""
import sys
import os
import json
import pickle
import numpy as np
import torch
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from live_inference import preprocess, build_model, load_config, load_gloss_dict
from sclite_eval import run_sclite

POSE_IDX       = list(range(61, 86)) + list(range(0, 21)) + list(range(21, 42)) + list(range(42, 61))
TEST_BATCH_SIZE = 4   # matches original main.py test_batch_size


def run_batch(model, samples, video_lengths, device):
    """
    Process one batch of preprocessed samples exactly like the original collate_fn:
    - Sort by length descending
    - Pad shorter samples to max length in batch
    - Run model with correct video_lengths
    Returns predictions in original (unsorted) order.
    """
    # Sort descending by length — matches collate_fn sort
    order = sorted(range(len(samples)), key=lambda i: video_lengths[i], reverse=True)
    sorted_samples = [samples[i] for i in order]
    sorted_lengths = [video_lengths[i] for i in order]

    max_T = sorted_lengths[0]   # longest sample after sort

    # Pad shorter samples to max_T by repeating last frame
    padded = []
    for s, T in zip(sorted_samples, sorted_lengths):
        if s.shape[0] < max_T:
            extra = max_T - s.shape[0]
            s = np.concatenate([s, np.repeat(s[-1:], extra, axis=0)], axis=0)
        padded.append(s)

    x  = torch.tensor(np.stack(padded), dtype=torch.float32).to(device)
    ln = torch.tensor(sorted_lengths, dtype=torch.long).to(device)

    with torch.no_grad():
        out = model({'x': x, 'len_x': ln})

    preds = out['recognized_sents_fusion']
    sorted_results = [' '.join(g for g, _ in p) if p else '' for p in preds]

    # Restore original (pre-sort) order
    results = [None] * len(order)
    for new_i, old_i in enumerate(order):
        results[old_i] = sorted_results[new_i]
    return results


def main():
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")

    cfg        = load_config('configs/Double_Cosign_si.yaml')
    gloss_dict = load_gloss_dict('datasets/mslr2025/si_gloss_dict.json')
    print("Loading model...")
    model = build_model(cfg, gloss_dict, device)
    print("Model loaded.\n")

    with open('datasets/mslr2025/si_dev_info.json', encoding='utf-8') as f:
        dev_info = json.load(f)

    pkl_path = 'datasets/pose_data_isharah2000_hands_lips_body_phase2_SI.pkl'
    print(f"Loading pkl...")
    with open(pkl_path, 'rb') as f:
        kps_global = pickle.load(f)
    print(f"PKL loaded. Samples: {len(dev_info)}\n")

    # ── Step 1: preprocess all samples ───────────────────────────────────────
    print("Preprocessing all samples...")
    all_data     = []   # preprocessed tensors
    all_lengths  = []   # video_lengths
    all_refs     = []   # ground truth glosses
    all_ids      = []   # video IDs
    skipped = 0

    for item in tqdm(dev_info, desc='Preprocessing'):
        video_id = item['video_id']
        ref      = item['gloss_sequence'].strip()

        if video_id not in kps_global:
            skipped += 1
            continue

        raw = np.array(kps_global[video_id]['keypoints'])
        kps = raw[:, POSE_IDX, :2]

        try:
            data = preprocess(kps)
            all_data.append(data)
            all_lengths.append(len(data))   # video_length = total padded length
            all_refs.append(ref)
            all_ids.append(video_id)
        except Exception as e:
            print(f"\nPreprocess error on {video_id}: {e}")
            skipped += 1

    print(f"Preprocessed: {len(all_data)} samples, skipped: {skipped}\n")

    # ── Step 2: batch inference (batch_size=4, same as original) ─────────────
    print("Running batched inference (batch_size=4)...")
    predictions  = {}
    ground_truth = {}

    for i in tqdm(range(0, len(all_data), TEST_BATCH_SIZE), desc='Inferring'):
        batch_data    = all_data[i : i + TEST_BATCH_SIZE]
        batch_lengths = all_lengths[i : i + TEST_BATCH_SIZE]
        batch_ids     = all_ids[i : i + TEST_BATCH_SIZE]
        batch_refs    = all_refs[i : i + TEST_BATCH_SIZE]

        results = run_batch(model, batch_data, batch_lengths, device)

        for vid, ref, pred in zip(batch_ids, batch_refs, results):
            predictions[vid]  = pred
            ground_truth[vid] = ref

    # ── Step 3: sclite evaluation ─────────────────────────────────────────────
    print("\nRunning sclite evaluation...")
    wer = run_sclite(predictions, ground_truth,
                     work_dir='/tmp/validate_wer_sclite',
                     official_stm='./evaluation/slr_eval/mslr-si-groundtruth-dev.stm')

    print(f"\n{'='*40}")
    print(f"Samples evaluated : {len(predictions)}")
    print(f"Samples skipped   : {skipped}")
    print(f"WER (sclite)      : {wer:.2f}%")
    print(f"Target            : 2.20%")
    print(f"{'='*40}")


if __name__ == '__main__':
    main()
