# Speech Emotion Recognition (SER) Dataset Creator

An end-to-end Python pipeline with a Gradio frontend to seamlessly curate high-fidelity SER datasets from YouTube URLs. It orchestrates automated downloading, VAD-based segmentation, transcription (Whisper), and audio emotion classification (Wav2Vec2) strictly preserving high-confidence labels.

## 🚀 Features

- **Smart Segmentation**: Cuts 2-5 sec clips of clean speech using `webrtcvad` and RMS-energy filtering.
- **Audio Denoising**: Uses `noisereduce` to automatically clean background hum.
- **High-Accuracy Gating**: Discards clips if the emotion model confidence is below a strict threshold (e.g., 0.75) or if Whisper produces empty transcribed text.
- **GPU Acceleration**: Hugging Face models are automatically loaded via PyTorch + CUDA if available.
- **Multi-Tab Gradio UI**: Realtime monitoring, dataset exploration, audio preview, and statistical charting.

---

## 🐍 Environment Setup (Strictly Recommended)

### Step 1: Create Conda Environment
Use the provided `environment.yml` to set up specific versions of Python and CUDA-enabled PyTorch.

```bash
conda env create -f environment.yml
conda activate ser-dataset
```

*(Alternatively, create it manually: `conda create -n ser-dataset python=3.10 -y && conda activate ser-dataset && conda install pytorch torchvision torchaudio pytorch-cuda=11.8 -c pytorch -c nvidia`)*

### Step 2: Install pip Dependencies
```bash
pip install -r requirements.txt
```

> **Note on FFmpeg**: `yt-dlp` and `pydub` require `ffmpeg` installed on your system PATH. On Windows, you can download the binaries and add them to PATH, or use `winget install ffmpeg` / `conda install -c conda-forge ffmpeg`.

---

## ⚡ Execution Instructions

### 1. Gradio Web Interface (Recommended)
Launch the interactive web interface with:
```bash
python main.py
```
*It will provide a local `http://127.0.0.1:7860` address. Open this in your browser.*

### 2. Command Line Interface (CLI)
Process URLs directly in your terminal without the UI:
```bash
python main.py --input urls.txt --output dataset/
```
*(Expected `urls.txt` contains one YouTube URL per line)*

---

## 📁 Dataset Output Structure
Processed outputs generate neatly structured datasets inherently compatible with Hugging Face `datasets` and standard PyTorch dataloaders.

```
dataset/
│
├── audio/
│   ├── happy/
│   │   ├── <uuid1>.wav
│   │   └── <uuid2>.wav
│   ├── sad/
│   ├── angry/
│   └── neutral/
│
├── metadata.csv       # Standardized manifest with file paths, labels, & transcripts
└── metadata.json      # Mirror of CSV in JSON format
```

## Modular Design

- `downloader.py`: Interface to `yt-dlp`
- `processor.py`: Audio normalization and `noisereduce` integration.
- `segmenter.py`: `webrtcvad` and frame-buffer streaming
- `transcriber.py`: `openai/whisper-small` for speech-to-text
- `classifier.py`: `superb/wav2vec2-base-superb-er` + label mapping
- `pipeline.py`: Orchestration logic
