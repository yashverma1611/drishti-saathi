# Drishti Saathi (दृष्टि साथी) — Edge AI Assistive Vision HUD

**Client-side assistive navigation web app providing real-time object detection, bilingual Hindi/English voice guidance, spatial audio radar, and custom object training — zero backend required.**

[![Live Demo](https://img.shields.io/badge/Live%20Demo-GitHub%20Pages-00f0ff?style=flat-square)](https://yashverma1611.github.io/drishti-saathi/)
[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg?style=flat-square)](LICENSE)
[![Tech](https://img.shields.io/badge/Browser%20AI-TensorFlow.js%20COCO--SSD-orange?style=flat-square)](#)

---

## Case Study

1. **One-line Summary & Live Link:**
   Hands-free bilingual (Hindi + English) edge AI navigation assistant running TensorFlow.js COCO-SSD object detection, optical depth estimation, and spatial audio feedback directly in the browser — [Launch Live App](https://yashverma1611.github.io/drishti-saathi/).
2. **The Problem & Who It Is For:**
   Blind and visually impaired pedestrians need low-latency, privacy-preserving warnings about stairs, obstacles, and personal items without relying on costly cloud APIs or unstable mobile data.
3. **What I Built & My Exact Role:**
   **Sole Author & Engineer — Yash Kumar Verma.** Designed the high-contrast interactive HUD, wired TensorFlow.js COCO-SSD + custom on-device 80-D centroid object training, built the bilingual Web Speech + Web Audio spatial radar engine, and authored the companion Python/PyTorch desktop reference pipeline.
4. **Honest Tech Stack:**
   - **Live Browser App (`index.html`):** HTML5, Tailwind CSS, JavaScript (ES6+), TensorFlow.js + COCO-SSD (`80` classes), Canvas luminance/pinhole depth heuristics, Web Speech API (TTS + STT), Web Audio API, DeviceOrientation/IMU sensors, LocalStorage
   - **Python Desktop / Research Pipeline (in repo):** [`pytorch_saathi.py`](pytorch_saathi.py), [`pytorch_models.py`](pytorch_models.py), [`hf_vision_pipeline.py`](hf_vision_pipeline.py) (`PyTorch`, `Transformers`, `OpenCV`)
5. **One Hard Problem Solved:**
   Preventing audio alert fatigue ("voice spam") by implementing a deterministic safety arbiter with anti-spam deduplication windows, push-to-talk quiet windows, and optical pinhole focal sizing for near-field tabletop objects.
6. **Preview Screenshot:**
   *View live at [yashverma1611.github.io/drishti-saathi/](https://yashverma1611.github.io/drishti-saathi/) or on the [portfolio showcase](https://yashverma1611.github.io/).*
7. **What I Would Do Next:**
   Compile `SurfaceHazardNet` to ONNX Runtime Web / WebGPU so real neural stair-and-pothole segmentation runs alongside COCO-SSD directly inside the browser.

---

## How to Run Locally

- **Web App:** Open [`index.html`](index.html) directly in Chrome/Edge/Safari (camera & microphone features require `https://` or `http://localhost`).
- **Python Desktop Reference Runner (Optional):**
  ```bash
  pip install torch torchvision opencv-python numpy transformers timm ultralytics
  python pytorch_saathi.py
  ```

## Repository Structure

```text
drishti-saathi/
├── index.html               # Self-contained client-side PWA web app
├── pytorch_saathi.py        # Python desktop webcam pipeline
├── pytorch_models.py        # SurfaceHazardNet & AccurateMetricDepthNet definitions
├── hf_vision_pipeline.py    # Hugging Face & YOLO vision adapter reference
├── download_models.ps1      # Windows model weights helper
├── download_models.sh       # Linux/macOS model weights helper
├── MODELS.md                # Technical model specifications
├── LICENSE
└── README.md
```

---

**Author:** Yash Kumar Verma · [Portfolio](https://yashverma1611.github.io/) · [GitHub](https://github.com/yashverma1611)
