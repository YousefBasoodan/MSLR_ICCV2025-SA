# Arabic Sign Language Recognition — Linux Setup Guide

Real-time webcam Arabic Sign Language Recognition (Continuous SLR), built on the
ICCV 2025 SignEval challenge winning model (TwoStream_Cosign).
This guide covers a complete, reproducible installation on a native Linux machine.

> **Tested environment** (every package version below is the exact one that works
> end-to-end with `live_inference.py`). Use these versions — newer versions of
> `numpy`, `protobuf`, or `mediapipe` will break the pipeline.
>
> **Quick install:** all Python packages are pinned in
> [`requirements.txt`](requirements.txt). After completing §1–§4 (system prep
> and venv), you can install everything in one command — see §7 Option A.

---

## 1. Hardware Requirements

| Component | Minimum | Notes |
|-----------|---------|-------|
| OS        | Ubuntu 20.04 / 22.04 (x86_64) | Other Debian-based distros also work |
| CPU       | x86_64, 4 cores | |
| RAM       | 8 GB | 16 GB recommended |
| GPU       | NVIDIA, CUDA-capable, ≥ 4 GB VRAM | Required — model is GPU-only |
| Disk      | 5 GB free | model weights are 850 MB |
| Webcam    | Any V4L2-compatible USB / built-in | tested at 640×480 @ 30 fps |
| Display   | A real X11/Wayland desktop (not SSH-only) | Tk window must open |

> **No GPU?** The model technically falls back to CPU, but inference will take
> several seconds per window — unusable for live demo.

---

## 2. NVIDIA Driver & CUDA Toolkit

The pretrained model was compiled against **CUDA 11.7 + cuDNN 8.5**. The
NVIDIA driver only needs to be **≥ 515** (driver is backwards-compatible with
older CUDA toolkits).

### 2.1 Install the NVIDIA driver

```bash
sudo ubuntu-drivers autoinstall
sudo reboot
```

After reboot, verify:
```bash
nvidia-smi
```
You should see your GPU and a driver version ≥ 515.

### 2.2 CUDA toolkit

You **do not need to install the full CUDA toolkit system-wide** — the PyTorch
wheel bundles its own CUDA 11.7 runtime. The system driver is sufficient.

If you need `nvcc` for building `ctcdecode` against your local CUDA, install:
```bash
sudo apt install nvidia-cuda-toolkit
```

---

## 3. System Packages (apt)

These are required to build `ctcdecode` from source, run OpenCV/MediaPipe, open
the webcam, and render the Tk window with Arabic fonts.

```bash
sudo apt update
sudo apt install -y \
    python3.10 python3.10-venv python3.10-dev python3-pip \
    python3-tk \
    build-essential cmake gcc g++ git swig \
    libboost-all-dev libboost-dev libboost-system-dev \
    libboost-thread-dev libboost-test-dev \
    libgl1-mesa-glx libglib2.0-0 libsm6 libxext6 libxrender-dev \
    v4l-utils \
    fonts-noto fonts-dejavu-core \
    wget perl
```

Why each group is needed:
- `python3.10*` — required Python version (mediapipe 0.10.9 supports 3.8–3.11)
- `python3-tk` — Tk backend for the live UI window
- `build-essential cmake swig libboost-*` — build dependencies for `ctcdecode`
- `libgl1-mesa-glx libglib2.0-0 libsm6 libxext6 libxrender-dev` — OpenCV runtime libs
- `v4l-utils` — USB webcam access (V4L2)
- `fonts-noto fonts-dejavu-core` — Arabic and Latin fonts used in the subtitle bar
- `wget perl` — needed if you build `sclite` (optional, see §8)

Verify your webcam is detected:
```bash
v4l2-ctl --list-devices
```
You should see something like `/dev/video0`.

---

## 4. Python Virtual Environment

Use Python **3.10** in an isolated venv. Do not use system Python.

```bash
python3.10 -m venv ~/slr_env
source ~/slr_env/bin/activate
python -m pip install --upgrade pip==23.0.1 setuptools wheel
```

From now on, every `pip` and `python` command in this guide assumes the venv is
active. Re-activate it in any new terminal with:
```bash
source ~/slr_env/bin/activate
```

---

## 5. Install PyTorch (CUDA 11.7)

```bash
pip install \
    torch==2.0.1+cu117 \
    torchvision==0.15.2+cu117 \
    --index-url https://download.pytorch.org/whl/cu117
```

Verify CUDA is visible to PyTorch:
```bash
python -c "import torch; print('torch:', torch.__version__); \
print('cuda available:', torch.cuda.is_available()); \
print('cuda version:', torch.version.cuda); \
print('cudnn:', torch.backends.cudnn.version())"
```
Expected output:
```
torch: 2.0.1+cu117
cuda available: True
cuda version: 11.7
cudnn: 8500
```

If `cuda available: False`, your driver is too old or `nvidia-smi` doesn't work.
Fix the driver first.

---

## 6. Install ctcdecode (from source)

`ctcdecode` is a CTC beam-search decoder used inside the model. There is no
prebuilt wheel — it must be compiled.

```bash
cd /tmp
git clone --recursive https://github.com/parlance/ctcdecode.git
cd ctcdecode
pip install .
cd ~ && rm -rf /tmp/ctcdecode
```

Build takes 2–5 minutes. Verify:
```bash
python -c "import ctcdecode; print('ctcdecode OK')"
```

---

## 7. Install All Python Packages

You have two equivalent options.

### Option A — One command (recommended)

The repo ships a `requirements.txt` with every Python package and version
pinned. From the repo root, with the venv activated:

```bash
pip install -r requirements.txt
```

This single command installs **all of §5, §6, and §7 at once**:
PyTorch 2.0.1+cu117, torchvision 0.15.2+cu117, ctcdecode (built from source),
MediaPipe 0.10.9, the pinned numpy/protobuf, OpenCV, Pillow, the Arabic
text-shaping libraries, etc. (Build takes 5–10 min because `ctcdecode`
compiles from source — make sure the apt packages from §3 are installed first.)

If you go this route, you can **skip §5 and §6** below — they are already
covered by `requirements.txt`. Then jump to the verification step at the end
of this section.

### Option B — Manual install (one package at a time)

If you prefer to install each package explicitly (e.g. for debugging), follow
§5 (PyTorch) and §6 (ctcdecode) above, then run:

```bash
pip install \
    "numpy==1.26.4" \
    "protobuf==3.20.3" \
    "opencv-python-headless==4.8.1.78" \
    "mediapipe==0.10.9" \
    "Pillow==12.2.0" \
    "PyYAML==6.0.3" \
    "tqdm==4.67.3" \
    "matplotlib==3.10.9" \
    "arabic-reshaper==3.0.0" \
    "python-bidi==0.6.7" \
    "absl-py==2.4.0" \
    "scipy"
```

> **Pin every version exactly** — newer `numpy` (2.x) breaks PyTorch-tensor
> construction, newer `protobuf` (4.x / 5.x) breaks MediaPipe, and newer
> `mediapipe` changes the keypoint extraction layout.
>
> Use **`opencv-python-headless`** (not `opencv-python`). The live UI uses Tk,
> not `cv2.imshow()`, and the headless build avoids Qt/GTK dependency conflicts
> with PyTorch on some Ubuntu setups.

Final verification:
```bash
python -c "
import torch, cv2, mediapipe as mp, numpy as np
from PIL import Image
print('torch        :', torch.__version__, '| CUDA:', torch.cuda.is_available())
print('opencv       :', cv2.__version__)
print('mediapipe    :', mp.__version__)
print('numpy        :', np.__version__)
print('Pillow       :', Image.__version__)
"
```

---

## 8. Sclite (OPTIONAL — only for WER evaluation)

You only need `sclite` if you plan to run `validate_wer.py`,
`test_pkl_signer01.py`, or `test_video_inference.py` to reproduce the **2.10% WER**
benchmark. **It is NOT required for live inference.**

```bash
cd /tmp
git clone https://github.com/usnistgov/SCTK.git
cd SCTK
make config
make all
make check
sudo make install
```

The project expects `sclite` at `./software/sclite`. Symlink it:
```bash
cd /path/to/your/cloned/repo   # the folder containing live_inference.py
mkdir -p software
ln -s /usr/local/bin/sclite ./software/sclite
```

---

## 9. Get the Project & Model Weights

### 9.1 Clone the repository
```bash
git clone https://github.com/YousefBasoodan/MSLR_ICCV2025-SA.git
cd MSLR_ICCV2025-SA
```

### 9.2 Download the model weights (850 MB)

The model weight file is too large for a regular GitHub commit (>100 MB).
It is hosted on **Google Drive** by the original authors of the model
(see the project's main [README.md](README.md) → "Running the Model" table →
**Signer Independent — Baseline Dev 2.2%**).

**Direct Google Drive link:**
<https://drive.google.com/file/d/1rGc6MqYeEm_JR6AZWweEWrX8e_X26v_p/view?usp=drive_link>

#### Option A — One-line command-line download (recommended)
Use [`gdown`](https://github.com/wkentaro/gdown) (a small helper that handles
Google Drive's large-file confirmation token automatically):

```bash
pip install gdown
mkdir -p work_dir/si
gdown 1rGc6MqYeEm_JR6AZWweEWrX8e_X26v_p \
      -O work_dir/si/best_dev_02.20_epoch37_model.pt
```

#### Option B — Manual download via browser
1. Open the Google Drive link above.
2. Click the download button (top-right).
3. Move the downloaded file into `work_dir/si/` inside the repo:
   ```bash
   mkdir -p work_dir/si
   mv ~/Downloads/best_dev_02.20_epoch37_model.pt work_dir/si/
   ```

#### Verify the file is in place
```bash
ls -lh work_dir/si/best_dev_02.20_epoch37_model.pt
# expected size: ~850 MB
```

### 9.3 Verify the gloss dictionary is present
```bash
ls datasets/mslr2025/si_gloss_dict.json
```
This file ships with the repo. If missing, see the main project README's
"Setup Instructions" section.

---

## 10. Run the Live Inference

### 10.1 Fullscreen demo mode (default)
```bash
source ~/slr_env/bin/activate
cd /path/to/repo
python live_inference.py
```

The window opens in fullscreen. Stand 1–2 m from the camera so your full upper
body (head + shoulders + hands) is visible. Wait for `Calibrating...` to finish
(~2 seconds), then start signing.

### 10.2 Debug / windowed mode
```bash
python live_inference.py --debug
```

Adds:
- A 960×720 windowed view (resizable)
- FPS counter (bottom-left)
- Left/Right hand detection dots (top-right; green = detected, red = missing)
- Both the stable prediction (white) and the raw prediction (gray) under it

### 10.3 Keyboard controls

| Key | Action |
|-----|--------|
| `ESC`     | Quit |
| `F`       | Toggle fullscreen |
| `SPACE` (hold) | Manually record while held; releases → infer on the held clip |
| `C`       | Clear current prediction text |
| `S`       | Save the current keypoint buffer to `saved_buffer_<timestamp>.pkl` |
| `R`       | Recalibrate (re-measure shoulder width) |

### 10.4 What happens automatically

- **Auto-trigger**: as soon as your hands move (signing-onset detection), the
  model starts inferring on a sliding window of 120 frames every 30 frames.
- **Auto-clear**: predictions clear themselves after 3 seconds of silence so
  the screen never shows stale text.
- **Auto-calibration**: on startup, the script measures your shoulder width
  for 60 frames and rescales keypoints so the model sees you at the same scale
  as its training data.

---

## 11. Project Structure

```
.
├── live_inference.py            ← THE LIVE DEMO ENTRY POINT
├── slr_network.py               ← Model architecture (TwoStream_Cosign)
├── main.py                      ← Original train/test script
├── validate_wer.py              ← Reproduce the 2.10% WER from the PKL
├── test_pkl_signer01.py         ← Test signer 01 from the PKL
├── test_video_inference.py     ← Test on raw video frames
├── sclite_eval.py               ← WER evaluation wrapper (uses sclite)
├── configs/
│   └── Double_Cosign_si.yaml    ← Model config (signer-independent)
├── datasets/
│   ├── skeleton_feeder.py
│   └── mslr2025/
│       ├── si_gloss_dict.json   ← Gloss vocabulary (REQUIRED)
│       └── si_dev_info.json     ← Dev-set ground truth
├── modules/                     ← Neural network building blocks
├── utils/                       ← Decoder, optimizer, parameters
├── evaluation/slr_eval/         ← WER calculation
├── work_dir/si/
│   └── best_dev_02.20_epoch37_model.pt  ← MODEL WEIGHTS (download separately)
└── software/
    └── sclite                   ← Symlink to sclite binary (optional)
```

---

## 12. Troubleshooting

### "Cannot open webcam" / "ERROR: Cannot open webcam"
- Check the device exists: `v4l2-ctl --list-devices`
- Make sure your user is in the `video` group: `sudo usermod -aG video $USER`
  then log out and back in.
- If multiple cameras, edit [live_inference.py](live_inference.py) line ~467
  and change `cv2.VideoCapture(0, ...)` to `1`, `2`, etc.

### "ImportError: numpy.core.multiarray failed to import"
You installed numpy 2.x. Reinstall the pinned version:
```bash
pip install --force-reinstall "numpy==1.26.4"
```

### "MediaPipe: This file was generated by an older version of protoc"
You have a newer `protobuf`. Reinstall the pinned version:
```bash
pip install --force-reinstall "protobuf==3.20.3"
```

### `_tkinter.TclError: no display name and no $DISPLAY environment variable`
You are running over SSH without X-forwarding. The live UI needs a real
desktop. Either run from a desktop session or use `ssh -X` with X11 forwarding.

### `RuntimeError: Found no NVIDIA driver on your system`
- `nvidia-smi` must work first.
- Install/update the driver: `sudo ubuntu-drivers autoinstall && sudo reboot`.
- If running in a container, you need `nvidia-container-toolkit` and
  `docker run --gpus all`.

### `ctcdecode` build fails with "boost not found"
You skipped `libboost-all-dev`. Re-run §3.

### Subtitle bar text looks like missing-glyph boxes (▯▯▯)
Arabic font is not installed. Run:
```bash
sudo apt install fonts-noto
fc-cache -fv
```

### Live demo runs but predictions are always wrong / empty
- Stand further from the camera so your shoulders are fully in frame.
- Press `R` to recalibrate after moving.
- Make sure good lighting on your hands and face.
- The model was trained on Saudi Sign Language (Isharah dataset). It will not
  recognize ASL or other dialects.

### Segfault on first inference
If you build `ctcdecode` against a different CUDA than PyTorch was built with,
the C++ backend can segfault. Solutions:
1. Match `nvcc --version` to PyTorch's CUDA (11.7).
2. Or rebuild ctcdecode after activating the venv so it links against the
   PyTorch-bundled CUDA: `pip install --force-reinstall --no-deps git+https://github.com/parlance/ctcdecode.git`

---

## 13. Reproduce the 2.10% WER (Optional Sanity Check)

Once you have `sclite` (§8) and the official PKL keypoint file
(`pose_data_isharah2000_hands_lips_body_phase2_SI.pkl` — from the competition
dataset), you can verify the model is loaded correctly:

```bash
python validate_wer.py
```

Expected output:
```
WER (sclite): 2.10%
```

If you see this number, the model + decoder + evaluation pipeline are all
working correctly and the live demo will give the best possible results.

---

## 14. Frozen Version Reference (copy-paste verified)

```
Python                3.10.x
NVIDIA driver         ≥ 515
CUDA (PyTorch wheel)  11.7
cuDNN (PyTorch wheel) 8.5

torch                 2.0.1+cu117
torchvision           0.15.2+cu117
ctcdecode             1.0.3   (built from source)
numpy                 1.26.4
protobuf              3.20.3
opencv-python-headless 4.8.1.78
mediapipe             0.10.9
Pillow                12.2.0
PyYAML                6.0.3
tqdm                  4.67.3
matplotlib            3.10.9
arabic-reshaper       3.0.0
python-bidi           0.6.7
absl-py               2.4.0
```

---

## 15. License & Credits

- Base model: [A Closer Look at Skeleton-based Continuous Sign Language
  Recognition](https://github.com/) (ICCVW 2025).
- Built upon [VAC](https://github.com/VIPL-SLP/VAC_CSLR) and
  [CoSign](https://openaccess.thecvf.com/content/ICCV2023/html/Jiao_CoSign_Exploring_Co-occurrence_Signals_in_Skeleton-based_Continuous_Sign_Language_Recognition_ICCV_2023_paper.html).
- Dataset: [Isharah / MSLR ICCV 2025
  challenge](https://multimodal-sign-language-recognition.github.io/ICCV-2025/).

See [LICENSE](LICENSE) and [README.md](README.md) for the original project's
license and citation information.
