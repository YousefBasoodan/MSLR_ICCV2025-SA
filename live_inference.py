import sys
import os
import json
import pickle
import argparse
import numpy as np
import cv2
import torch
import yaml
import mediapipe as mp
# Use Holistic directly — same as official PKL extraction (mediapipe 0.10.9)
try:
    from mediapipe.python.solutions.holistic import Holistic as _HolisticClass
except (ImportError, AttributeError):
    _HolisticClass = mp.solutions.holistic.Holistic
import tkinter as tk
from PIL import Image, ImageTk, ImageDraw, ImageFont
import threading
import queue as Q
import time
from collections import deque, Counter

try:
    import arabic_reshaper
    from bidi.algorithm import get_display
    _HAS_RESHAPER = True
except ImportError:
    _HAS_RESHAPER = False

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from slr_network import TwoStream_Cosign


# ── WSL2 detection ────────────────────────────────────────────────────────────
def _is_wsl2() -> bool:
    """Detect WSL2 so we can apply environment-specific workarounds.
    On native Linux this returns False and no patches are applied."""
    try:
        with open('/proc/version') as f:
            return 'microsoft' in f.read().lower()
    except Exception:
        return False

_IS_WSL2 = _is_wsl2()


# ── Constants ─────────────────────────────────────────────────────────────────
CONFIG_PATH  = 'configs/Double_Cosign_si.yaml'
WEIGHTS_PATH = 'work_dir/si/best_dev_02.20_epoch37_model.pt'
GLOSS_PATH   = 'datasets/mslr2025/si_gloss_dict.json'

NORM_DIV   = 5119.5
SPLIT      = [25, 46, 67, 86]
NORM_POINT = [0, 25, 46, 67]
LEFT_PAD   = 6
# Verified FaceMesh lip indices from official PKL extraction (extract_pose86k.py)
FACE_INDICES = [11,16,72,73,40,185,85,89,183,180,185,302,303,304,408,315,320,308,404]

BUFFER_SIZE           = 120
INFER_EVERY           = 30
MAX_UPSCALE           = 1.5
CALIB_FRAMES          = 60     # item 21/28: frames to collect for calibration
CALIB_MAX_WAIT        = 150    # item 28: give up waiting after this many frames
REFERENCE_SHOULDER_PX = 120    # item 21/28: target shoulder width at 640×480
_FONT_PATH            = '/usr/share/fonts/truetype/noto/NotoNaskhArabic-Regular.ttf'
_LATIN_FONT_PATH      = '/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf'


# ── Font ─────────────────────────────────────────────────────────────────────
_font_cache: dict = {}

def _get_font(size: int):
    """Arabic font with RAQM fallback."""
    if size not in _font_cache:
        for use_raqm in (True, False):
            try:
                kw = dict(layout_engine=ImageFont.Layout.RAQM) if use_raqm else {}
                _font_cache[size] = (ImageFont.truetype(_FONT_PATH, size, **kw), use_raqm)
                break
            except Exception:
                pass
        else:
            _font_cache[size] = (ImageFont.load_default(), False)
    return _font_cache[size]

_latin_cache: dict = {}

def _get_latin_font(size: int):
    """Latin font for status messages."""
    if size not in _latin_cache:
        try:
            _latin_cache[size] = ImageFont.truetype(_LATIN_FONT_PATH, size)
        except Exception:
            _latin_cache[size] = ImageFont.load_default()
    return _latin_cache[size]

def _is_arabic(text: str) -> bool:
    return any('؀' <= c <= 'ۿ' for c in text)

def _arabic(text: str, raqm_ok: bool) -> str:
    if raqm_ok or not _HAS_RESHAPER:
        return text
    return get_display(arabic_reshaper.reshape(text))


# ── Text bar ─────────────────────────────────────────────────────────────────
_bar_cache: dict = {}

def get_text_bar(stable: str, raw: str, w: int, debug: bool) -> np.ndarray:
    """Solid BGR bar (bar_h, w, 3).
    Demo mode: one white line (stable).
    Debug mode: white stable + smaller gray raw candidate below.
    """
    key = (stable, raw, w, debug)
    if key not in _bar_cache:
        # Use Arabic font for Arabic text, Latin font for status messages
        if _is_arabic(stable):
            font_lg, raqm = _get_font(max(28, w // 20))
        else:
            font_lg, raqm = _get_latin_font(max(28, w // 20)), False
        font_sm = _get_latin_font(max(18, w // 32)) if not _is_arabic(raw) else _get_font(max(18, w // 32))[0]
        tmp     = ImageDraw.Draw(Image.new('RGB', (1, 1)))

        s_txt = _arabic(stable, raqm)
        bb_s  = tmp.textbbox((0, 0), s_txt, font=font_lg)
        s_w   = bb_s[2] - bb_s[0]
        # Use full font metrics (ascent + descent) so Arabic descenders/diacritics
        # are never clipped — textbbox sometimes underestimates rendered height.
        asc_lg, dsc_lg = font_lg.getmetrics()
        line_lg = asc_lg + dsc_lg

        TOP_PAD, BOT_PAD, GAP = 14, 18, 10
        bar_h = TOP_PAD + line_lg + BOT_PAD
        r_txt, r_w, line_sm = '', 0, 0
        if debug and raw and raw != stable:
            r_txt = _arabic(raw, raqm)
            bb_r  = tmp.textbbox((0, 0), r_txt, font=font_sm)
            r_w   = bb_r[2] - bb_r[0]
            asc_sm, dsc_sm = font_sm.getmetrics()
            line_sm = asc_sm + dsc_sm
            bar_h += GAP + line_sm

        img  = Image.new('RGB', (w, bar_h), (0, 0, 0))
        draw = ImageDraw.Draw(img)
        # Anchor at the baseline so descenders sit inside the bar's bottom padding.
        draw.text(((w - s_w) // 2, TOP_PAD + asc_lg), s_txt,
                  font=font_lg, fill=(255, 255, 255), anchor='ls')
        if r_txt:
            draw.text(((w - r_w) // 2, TOP_PAD + line_lg + GAP + asc_sm), r_txt,
                      font=font_sm, fill=(160, 160, 160), anchor='ls')

        _bar_cache[key] = np.array(img)[:, :, ::-1]   # RGB → BGR
        if len(_bar_cache) > 64:
            _bar_cache.pop(next(iter(_bar_cache)))
    return _bar_cache[key]


# ── Indicators ────────────────────────────────────────────────────────────────
def draw_indicators(canvas: np.ndarray, signing: bool,
                    lh: bool, rh: bool, debug: bool,
                    fps: float, calib_done: bool) -> None:
    """Draw status indicators directly on BGR canvas."""
    h, w = canvas.shape[:2]

    # Item 16: recording dot — top-left
    dot_col = (0, 0, 220) if signing else (80, 80, 80)   # red or dark-gray (BGR)
    cv2.circle(canvas, (22, 22), 11, dot_col, -1)

    if not calib_done:
        # Item 18: calibrating message — top-center
        cv2.putText(canvas, 'Calibrating...', (w // 2 - 80, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 200, 255), 2)
        return

    if debug:
        # Item 17: LH / RH health icons — top-right
        lh_col = (0, 200, 0) if lh else (0, 0, 200)
        rh_col = (0, 200, 0) if rh else (0, 0, 200)
        cv2.circle(canvas, (w - 55, 22), 9, lh_col, -1)
        cv2.circle(canvas, (w - 22, 22), 9, rh_col, -1)
        cv2.putText(canvas, 'L', (w - 59, 27),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
        cv2.putText(canvas, 'R', (w - 26, 27),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
        # FPS — bottom-left above bar
        cv2.putText(canvas, f'FPS {fps:.0f}', (8, h - 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)


# ── Model helpers ─────────────────────────────────────────────────────────────
def load_config(path):
    with open(path) as f:
        return yaml.safe_load(f)

def load_gloss_dict(path):
    with open(path, encoding='utf-8') as f:
        return json.load(f)

def build_model(cfg, gloss_dict, device):
    args = cfg['model_args']
    args['gloss_dict'] = gloss_dict
    m = TwoStream_Cosign(**args)
    state = torch.load(WEIGHTS_PATH, map_location=device)
    if 'model_state_dict' in state:
        state = state['model_state_dict']
    m.load_state_dict(state)
    m = m.to(device).eval()
    if _IS_WSL2:
        # WSL2: ctcdecode multi-process beam search crashes inside a daemon
        # background thread. Native Linux uses the model's default num_processes.
        try:
            import ctcdecode as _ctc
            dec = m.decoder
            vocab = [chr(x) for x in range(20000, 20000 + dec.num_classes)]
            dec.ctc_decoder = _ctc.CTCBeamDecoder(
                vocab, beam_width=10, blank_id=0, num_processes=1)
            print("ctcdecode patched: num_processes=1 (WSL2 fix)")
        except Exception as e:
            print(f"ctcdecode patch skipped: {e}")
    return m

def extract_keypoints(results, h, w, prev_kps=None):
    """Extract 86 keypoints using Holistic results — matches official PKL layout.
    PKL layout: right_hand[0:21], left_hand[21:42], face[42:61], pose[61:86]
    After POSE_IDX reorder → model sees: body[0:25], rh[25:46], lh[46:67], face[67:86]
    """
    kps = np.zeros((86, 2), dtype=np.float64)   # float64 matches PKL extraction dtype

    # Body [0-24]: pose landmarks 0-24 (matches PKL pose[61:86] → model[0:25])
    if results.pose_landmarks:
        for i in range(25):
            lm = results.pose_landmarks.landmark[i]
            kps[i] = [lm.x * w, lm.y * h]

    # Right hand [25-45]: Holistic right_hand → PKL[0:21] → model[25:46]
    rh_detected = False
    if results.right_hand_landmarks:
        rh_detected = True
        for i, lm in enumerate(results.right_hand_landmarks.landmark):
            kps[25 + i] = [lm.x * w, lm.y * h]

    # Left hand [46-66]: Holistic left_hand → PKL[21:42] → model[46:67]
    lh_detected = False
    if results.left_hand_landmarks:
        lh_detected = True
        for i, lm in enumerate(results.left_hand_landmarks.landmark):
            kps[46 + i] = [lm.x * w, lm.y * h]

    # Face/lips [67-85]: verified FACE_INDICES from official PKL extraction
    if results.face_landmarks:
        for j, face_idx in enumerate(FACE_INDICES):
            lm = results.face_landmarks.landmark[face_idx]
            kps[67 + j] = [lm.x * w, lm.y * h]

    return kps, lh_detected, rh_detected


def is_signing(buf, min_frames=8, speed_thresh=0.003):
    if len(buf) < min_frames:
        return False
    recent   = np.array(buf[-min_frames:], dtype=np.float32)
    lh_cent  = recent[:, 25:46, :].mean(axis=1)
    rh_cent  = recent[:, 46:67, :].mean(axis=1)
    lh_speed = np.linalg.norm(np.diff(lh_cent, axis=0), axis=1).mean()
    rh_speed = np.linalg.norm(np.diff(rh_cent, axis=0), axis=1).mean()
    return max(lh_speed, rh_speed) > speed_thresh


def preprocess(buffer):
    kps = np.array(buffer)   # keep original dtype (float64 from pkl, float32 from webcam)
    N   = len(kps)

    # Motion in same dtype as kps (float64 from pkl) — matches skeleton_feeder.py
    mot  = np.zeros((N, 86, 4), dtype=kps.dtype)
    mot[1:,  :, 0:2] = kps[1:]  - kps[:-1]
    mot[:-1, :, 2:4] = kps[:-1] - kps[1:]
    conf = np.zeros((N, 86, 1), dtype=kps.dtype)
    data = np.concatenate([kps, mot, conf], axis=-1)   # all same dtype

    # TemporalRescale_test: downsample (still original dtype)
    new_len = N
    if (new_len - 4) % 4 != 0:
        new_len += 4 - (new_len - 4) % 4
    index = list(range(N)) + [N - 1] * (new_len - N)
    data  = data[index[::2]]
    T     = len(data)

    # Convert to float32 PyTorch tensor — matches ToTensor() in skeleton_feeder.py
    t = torch.tensor(data, dtype=torch.float32)   # works with numpy 2.x

    # Normalize + center as PyTorch ops — exactly matches simple_normalize()
    conf = t[:, :, 6].clone()                        # save conf before normalizing
    t = t / NORM_DIV - 1.0                           # normalize all channels
    xy = t[:, :, :2]                                 # view into xy channels

    body_ref  = t[0, 0:2, :2].mean(0)               # mean(kp0,kp1) at frame 0 → shape (2,)
    xy[:, 0:25, :] -= body_ref
    lh_ref    = xy[:, 25, :].clone()                 # (T,2)
    xy[:, 25:46, :] -= lh_ref.unsqueeze(1)
    rh_ref    = xy[:, 46, :].clone()
    xy[:, 46:67, :] -= rh_ref.unsqueeze(1)
    mouth_ref = xy[:, 67, :].clone()
    xy[:, 67:86, :] -= mouth_ref.unsqueeze(1)

    t[:, :, 6] = conf                                # restore original zeros
    data = t.numpy()                                 # back to numpy for padding

    # Padding — matches collate_fn
    right_pad = int(np.ceil(T / 4.0)) * 4 - T + 6
    data = np.concatenate([
        np.repeat(data[:1],  LEFT_PAD,  axis=0),
        data,
        np.repeat(data[-1:], right_pad, axis=0),
    ], axis=0)
    return data


def run_inference(model, data, device):
    T  = len(data)
    x  = torch.tensor(data, dtype=torch.float32).unsqueeze(0).to(device)
    ln = torch.tensor([T], dtype=torch.long).to(device)
    with torch.no_grad():
        out = model({'x': x, 'len_x': ln})
    preds = out['recognized_sents_fusion']
    return ' '.join(g for g, _ in preds[0]) if preds and preds[0] else ''


# ── Background worker ─────────────────────────────────────────────────────────
def _worker(frame_q, pred_lock, boxes, holistic, model, device,
            space_held, trigger_infer, save_buf_event, recalib_event):
    """
    boxes = [pred_box, raw_box, signing_box, lh_box, rh_box,
             buf_size_box, calib_done_box]
    All shared under pred_lock.
    """
    pred_box, raw_box, signing_box, lh_box, rh_box, buf_size_box, calib_done_box = boxes

    if _IS_WSL2 and device.type == 'cuda':
        # WSL2: re-bind CUDA context inside the worker thread.
        torch.cuda.set_device(device)

    buf         = []
    since       = 0
    prev_kps    = None
    vote_buf    = deque(maxlen=5)
    idle_count  = 0
    was_signing = False
    calib_data   = []            # item 21/28: shoulder widths during calibration
    calib_waited = 0            # item 28: total frames waited during calibration
    scale_factor = 1.0          # item 21/28

    def _infer_and_vote():
        if len(buf) < 8:
            return
        try:
            raw = run_inference(model, preprocess(list(buf)), device)
            vote_buf.append(raw)
            top, n = Counter(vote_buf).most_common(1)[0]
            stable = top if n >= 2 else ''
            with pred_lock:
                pred_box[0] = stable
                raw_box[0]  = raw
        except Exception as e:
            print(f"Inference error: {e}")

    while True:
        try:
            frame = frame_q.get(timeout=1.0)
        except Q.Empty:
            continue
        if frame is None:
            break

        # Item 20 (S key): save buffer to file
        if save_buf_event.is_set():
            save_buf_event.clear()
            if buf:
                fname = f'saved_buffer_{int(time.time())}.pkl'
                with open(fname, 'wb') as f:
                    pickle.dump(list(buf), f)
                print(f"Buffer saved to {fname}")

        # Item 7: SPACE released → infer on collected clip
        if trigger_infer.is_set():
            trigger_infer.clear()
            _infer_and_vote()
            buf.clear(); vote_buf.clear()
            since = 0; idle_count = 0; was_signing = False

        h, w     = frame.shape[:2]
        rgb      = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results  = holistic.process(rgb)
        kps, rh_det, lh_det = extract_keypoints(results, h, w, prev_kps)

        # Item 28: R key → reset calibration
        if recalib_event.is_set():
            recalib_event.clear()
            calib_data.clear(); calib_waited = 0; scale_factor = 1.0
            buf.clear(); vote_buf.clear(); since = 0
            with pred_lock:
                calib_done_box[0] = False
                pred_box[0] = ''; raw_box[0] = ''
            print("Recalibrating...")

        # Item 21/28: scale calibration
        if not calib_done_box[0]:
            calib_waited += 1
            ls, rs = kps[11], kps[12]   # left/right shoulder (body landmarks 11,12)
            if ls[0] > 0 and rs[0] > 0:
                w_sample = float(np.linalg.norm(rs - ls))
                if w_sample > 10:              # sanity check: ignore near-zero detections
                    calib_data.append(w_sample)
            # Item 28: finish when enough samples OR timeout reached
            done = len(calib_data) >= CALIB_FRAMES or calib_waited >= CALIB_MAX_WAIT
            if done:
                if calib_data:
                    # Item 28: use MEDIAN — more robust than mean against outlier frames
                    med_w = float(np.median(calib_data))
                    scale_factor = REFERENCE_SHOULDER_PX / med_w if med_w > 0 else 1.0
                    print(f"Calibration done: shoulder={med_w:.1f}px "
                          f"(n={len(calib_data)}), scale={scale_factor:.2f}")
                else:
                    print("Calibration timed out — using scale=1.0")
                with pred_lock:
                    calib_done_box[0] = True

        kps = kps * scale_factor   # apply scale
        prev_kps = kps.copy()
        buf.append(kps)
        if len(buf) > BUFFER_SIZE:
            buf.pop(0)

        # Update shared state
        signing_now = is_signing(buf)
        with pred_lock:
            signing_box[0]  = signing_now
            lh_box[0]       = lh_det
            rh_box[0]       = rh_det
            buf_size_box[0] = len(buf)

        # Item 7: SPACE held → just collect
        if space_held.is_set():
            idle_count = 0; was_signing = True
            continue

        # Item 8: onset/offset
        if signing_now:
            idle_count = 0; was_signing = True
        elif was_signing:
            idle_count += 1
            if idle_count >= 30:
                was_signing = False; idle_count = 0
                _infer_and_vote()
                buf.clear(); vote_buf.clear(); since = 0
                continue

        # Sliding window
        since += 1
        if since >= INFER_EVERY and len(buf) >= 8:
            since = 0
            if not signing_now:
                with pred_lock:
                    pred_box[0] = ''
                continue
            _infer_and_vote()


# ── Main ──────────────────────────────────────────────────────────────────────
def main():
    if _IS_WSL2:
        # WSL2: force MediaPipe to CPU to avoid the EGL/CUDA conflict.
        os.environ['MEDIAPIPE_DISABLE_GPU'] = '1'
        print("WSL2 detected: applying compatibility patches.")
    # Item 19: demo vs debug mode
    parser = argparse.ArgumentParser()
    parser.add_argument('--debug', action='store_true',
                        help='Debug mode: windowed, FPS, raw prediction, landmark icons')
    args = parser.parse_args()
    debug = args.debug

    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    cfg        = load_config(CONFIG_PATH)
    gloss_dict = load_gloss_dict(GLOSS_PATH)
    print("Loading model...")
    model = build_model(cfg, gloss_dict, device)
    print("Model loaded.")

    # Holistic — matches official PKL extraction (extract_pose86k.py).
    # WSL2 segfaults with model_complexity=2, so drop to 1 there only.
    _mp_complexity = 1 if _IS_WSL2 else 2
    holistic = _HolisticClass(
        static_image_mode=False,
        model_complexity=_mp_complexity,
        smooth_landmarks=True,
        enable_segmentation=False,
        refine_face_landmarks=False,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5,
    )

    cap = cv2.VideoCapture(0, cv2.CAP_V4L2)
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'MJPG'))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    cap.set(cv2.CAP_PROP_FPS, 30)
    if not cap.isOpened():
        print("ERROR: Cannot open webcam")
        return

    # ── Tkinter window ────────────────────────────────────────────────────────
    root = tk.Tk()
    root.title('Arabic SLR — Debug' if debug else 'Arabic SLR — Live')
    if debug:
        root.geometry('960x720')
        root.resizable(True, True)
    else:
        root.attributes('-fullscreen', True)
    root.configure(bg='black')
    root.bind('<Escape>', lambda e: root.destroy())
    root.bind('<f>', lambda e: root.attributes('-fullscreen',
                               not root.attributes('-fullscreen')))
    label = tk.Label(root, bg='black', bd=0)
    label.place(relx=0.5, rely=0.5, anchor='center')

    sw = root.winfo_screenwidth()
    sh = root.winfo_screenheight()

    CAM_W, CAM_H = 640, 480
    scale  = min(sw / CAM_W, sh / CAM_H, MAX_UPSCALE)
    disp_w = int(CAM_W * scale)
    disp_h = int(CAM_H * scale)

    canvas_bgr = np.zeros((disp_h, disp_w, 3), dtype=np.uint8)

    _pil_buf = Image.new('RGB', (disp_w, disp_h))
    _tk_img  = ImageTk.PhotoImage(_pil_buf)
    label.configure(image=_tk_img)

    # Capture thread
    cap_q = Q.Queue(maxsize=1)
    def _capture_loop():
        while True:
            ret, frame = cap.read()
            if not ret:
                cap_q.put(None); break
            try:
                cap_q.put_nowait(frame)
            except Q.Full:
                try:    cap_q.get_nowait()
                except Q.Empty: pass
                cap_q.put_nowait(frame)
    threading.Thread(target=_capture_loop, daemon=True).start()

    # ── Shared state boxes ────────────────────────────────────────────────────
    pred_lock     = threading.Lock()
    pred_box      = ['']
    raw_box       = ['']
    signing_box   = [False]
    lh_box        = [False]
    rh_box        = [False]
    buf_size_box  = [0]
    calib_done_box = [False]
    boxes = [pred_box, raw_box, signing_box, lh_box, rh_box, buf_size_box, calib_done_box]

    space_held    = threading.Event()
    trigger_infer = threading.Event()
    save_buf_event = threading.Event()
    recalib_event  = threading.Event()   # item 28

    threading.Thread(target=_worker,
                     args=(frame_q := Q.Queue(maxsize=2), pred_lock, boxes,
                           holistic, model, device,
                           space_held, trigger_infer, save_buf_event, recalib_event),
                     daemon=True).start()

    # ── Keyboard shortcuts ────────────────────────────────────────────────────
    _space_down = [False]
    def _on_space_press(e):
        if not _space_down[0]:
            _space_down[0] = True; space_held.set()
    def _on_space_release(e):
        _space_down[0] = False; space_held.clear(); trigger_infer.set()

    def _on_c(e):   # Item 20: C = clear prediction
        with pred_lock:
            pred_box[0] = ''; raw_box[0] = ''
    def _on_s(e):   # Item 20: S = save buffer
        save_buf_event.set()
    def _on_r(e):   # Item 28: R = recalibrate
        recalib_event.set()

    root.bind('<space>',            _on_space_press)
    root.bind('<KeyRelease-space>', _on_space_release)
    root.bind('<c>',                _on_c)
    root.bind('<s>',                _on_s)
    root.bind('<r>',                _on_r)

    mode_str = 'DEBUG' if debug else 'DEMO'
    print(f"[{mode_str}] ESC=quit | F=fullscreen | SPACE=trigger | C=clear | S=save buffer | R=recalibrate")

    last_pred_t = time.monotonic()
    fps_t0      = time.monotonic()
    fps_count   = 0
    fps         = 0.0

    while True:
        try:
            frame = cap_q.get(timeout=0.05)
        except Q.Empty:
            try: root.update()
            except tk.TclError: break
            continue
        if frame is None:
            break

        # FPS
        fps_count += 1
        now = time.monotonic()
        if now - fps_t0 >= 1.0:
            fps = fps_count / (now - fps_t0)
            fps_count = 0; fps_t0 = now

        try:
            frame_q.put_nowait(frame.copy())
        except Q.Full:
            pass

        with pred_lock:
            pred       = pred_box[0]
            raw        = raw_box[0]
            signing    = signing_box[0]
            lh         = lh_box[0]
            rh         = rh_box[0]
            buf_len    = buf_size_box[0]
            calib_done = calib_done_box[0]

        # Item 5: auto-clear stale
        if pred:
            last_pred_t = now
        elif now - last_pred_t > 3.0:
            pred = ''

        # Resize frame
        canvas_bgr[:] = cv2.resize(frame, (disp_w, disp_h), interpolation=cv2.INTER_LINEAR)

        # Item 16+17: status indicators
        draw_indicators(canvas_bgr, signing, lh, rh, debug, fps, calib_done)

        # Determine label text
        if space_held.is_set():
            stable_txt = 'Recording...'
            raw_txt    = ''
        elif not calib_done:
            stable_txt = 'Calibrating...'   # item 18
            raw_txt    = ''
        elif buf_len < INFER_EVERY:
            stable_txt = 'Buffer filling...'   # item 18
            raw_txt    = ''
        elif pred:
            stable_txt = pred
            raw_txt    = raw
        elif raw:
            # No stable majority yet — show raw prediction directly
            stable_txt = raw
            raw_txt    = ''
        else:
            stable_txt = 'Waiting...'
            raw_txt    = ''

        # Item 13+15: solid bar — two-line in debug mode
        bar = get_text_bar(stable_txt, raw_txt, disp_w, debug)
        bh  = bar.shape[0]
        canvas_bgr[-(bh + 30):-30, :] = bar   # 30px bottom margin — avoids screen edge cutoff

        # Item 11: paste into preallocated PhotoImage
        rgb = cv2.cvtColor(canvas_bgr, cv2.COLOR_BGR2RGB)
        _pil_buf.paste(Image.fromarray(rgb))
        _tk_img.paste(_pil_buf)
        try:
            root.update()
        except tk.TclError:
            break

    frame_q.put(None)
    cap.release()
    holistic.close()
    try:
        root.destroy()
    except Exception:
        pass


if __name__ == '__main__':
    main()
