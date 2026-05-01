"""
sclite_eval.py
Shared utility for computing WER using sclite (same tool as the paper).
Never use python WER — always use this.
"""
import os
import tempfile


SCLITE_PATH  = './software/sclite'
PREPROCESS_SH = './evaluation/slr_eval/preprocess.sh'


def write_ctm(predictions: dict, path: str):
    """Write predictions to CTM file. predictions = {video_id: gloss_string}"""
    with open(path, 'w', encoding='utf-8') as f:
        for video_id, gloss_str in predictions.items():
            words = gloss_str.strip().split() if gloss_str.strip() else []
            for idx, word in enumerate(words):
                f.write(f"{video_id} 1 {idx/100:.2f} {(idx+1)/100:.2f} {word}\n")


def write_stm(ground_truth: dict, path: str):
    """Write ground truth to STM file. ground_truth = {video_id: gloss_string}"""
    with open(path, 'w', encoding='utf-8') as f:
        for video_id, gloss_str in sorted(ground_truth.items()):
            signer = video_id.split('_')[0]
            f.write(f"{video_id} 1 {signer} 0.0 1.79769e+308 {gloss_str}\n")


def run_sclite(predictions: dict, ground_truth: dict, work_dir: str,
               official_stm: str = None) -> float:
    """
    Compute WER using sclite.
    predictions  = {video_id: predicted_gloss_string}
    ground_truth = {video_id: reference_gloss_string}
    Returns WER as float (e.g. 2.20 for 2.20%).
    """
    os.makedirs(work_dir, exist_ok=True)

    ctm_raw  = os.path.join(work_dir, 'hyp_raw.ctm')
    ctm_proc = os.path.join(work_dir, 'hyp.ctm')
    ctm_tmp  = os.path.join(work_dir, 'tmp.ctm')
    stm_path = os.path.join(work_dir, 'ref.stm')

    # Write CTM
    write_ctm(predictions, ctm_raw)

    # Use official STM if provided, otherwise generate from ground_truth
    if official_stm and os.path.exists(official_stm):
        stm_source = official_stm
    else:
        write_stm(ground_truth, stm_path)
        stm_source = stm_path

    # Preprocess CTM (same as official pipeline)
    os.system(f"bash {PREPROCESS_SH} {ctm_raw} {ctm_tmp} {ctm_proc}")

    # Sort STM
    stm_sorted = os.path.join(work_dir, 'ref_sorted.stm')
    os.system(f"cat {stm_source} | sort -k1,1 > {stm_sorted}")

    # Run sclite and parse WER
    result = os.popen(
        f"{SCLITE_PATH} -h {ctm_proc} ctm -r {stm_sorted} stm -f 0 -o dtl stdout | grep Error"
    ).readlines()

    if not result:
        print("ERROR: sclite returned no output — check files")
        return -1.0

    wer = float(result[0].split("=")[1].split("%")[0])
    return wer
