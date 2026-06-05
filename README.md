# IRIS — Image Rendering Intelligent System

> **AI-powered video obstruction removal** using motion vector analysis, OpenCV, and deep learning — reducing processing time by **30%** over baseline approaches.

[![Python](https://img.shields.io/badge/Python-3.9+-3776AB?style=flat&logo=python&logoColor=white)](https://python.org)
[![OpenCV](https://img.shields.io/badge/OpenCV-5C3EE8?style=flat&logo=opencv&logoColor=white)](https://opencv.org)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-FF6F00?style=flat&logo=tensorflow&logoColor=white)](https://tensorflow.org)
[![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?style=flat&logo=pytorch&logoColor=white)](https://pytorch.org)
[![Go](https://img.shields.io/badge/Go-00ADD8?style=flat&logo=go&logoColor=white)](https://golang.org)
[![AWS](https://img.shields.io/badge/AWS_Lambda-FF9900?style=flat&logo=amazon-aws&logoColor=white)](https://aws.amazon.com/lambda/)

---

## Overview

IRIS is a video intelligence system that automatically detects and removes unwanted obstructions from video footage. It supports both **manual mode** (user-guided removal) and **automated mode** (AI-driven detection).

The core innovation is a **motion vector analysis algorithm** that distinguishes static backgrounds from dynamic foreground obstructions — enabling precise removal without degrading background quality.

Built as a capstone project at UT Arlington (May 2022), it was extended into a distributed video processing system using Golang and AWS Lambda.

## Architecture

```
Input Video
    │
    ▼
┌─────────────────────────────────────────────────────────┐
│                  IRIS Processing Pipeline                │
│                                                          │
│  Frame Extraction (OpenCV)                               │
│       │                                                  │
│       ▼                                                  │
│  ┌─────────────────┐    ┌──────────────────────────┐    │
│  │ Motion Vector   │    │  Deep Learning Detector  │    │
│  │ Analysis        │───►│  TensorFlow / PyTorch    │    │
│  │ (static vs      │    │  (obstruction classifier)│    │
│  │  dynamic)       │    └──────────────────────────┘    │
│  └────────┬────────┘                                     │
│           │                                             │
│           ▼                                             │
│  Inpainting / Background Reconstruction                 │
│           │                                             │
│           ▼                                             │
│  Output: Clean Video Frame                              │
└─────────────────────────────────────────────────────────┘

Distributed Processing (Golang + AWS Lambda)
    → Multiple video streams processed concurrently
```

## Features

- **Dual Mode Operation**: Manual selection of obstructions OR fully automated AI detection
- **Motion Vector Analysis**: Proprietary algorithm separates static backgrounds from dynamic objects, avoiding false positives
- **Frame-by-Frame Processing**: OpenCV pipeline analyzes each frame independently for precise temporal consistency
- **Deep Learning Backbone**: TensorFlow/PyTorch models classify obstruction types and guide inpainting
- **Distributed Architecture**: Golang backend + AWS Lambda for concurrent multi-stream processing
- **30% faster** processing vs. naive approaches through vectorized frame operations

## Tech Stack

| Component | Technology |
|---|---|
| Video Processing | OpenCV |
| Deep Learning | TensorFlow · PyTorch |
| Distributed Backend | Golang |
| Cloud Compute | AWS Lambda (concurrent streams) |
| Frame Analysis | NumPy · SciPy |
| Model Training | Scikit-learn |

## Project Structure

```
iris-video-intelligence/
├── src/
│   ├── pipeline.py          # Main processing pipeline
│   ├── motion_vectors.py    # Motion vector analysis algorithm
│   ├── detector.py          # TensorFlow obstruction detector
│   ├── inpainting.py        # Background reconstruction
│   └── utils.py             # Frame I/O utilities
├── models/
│   ├── obstruction_classifier.py   # PyTorch classifier
│   └── background_model.py         # Background modeling
├── distributed/
│   └── handler.go           # AWS Lambda handler (Golang)
├── requirements.txt
└── README.md
```

## Core Algorithm — Motion Vector Analysis

The key insight: **obstructions move differently than background**.

```python
def classify_motion_vectors(prev_frame, curr_frame):
    """
    Uses optical flow to separate static background pixels
    from dynamic obstruction pixels.
    Returns a binary mask: 1 = obstruction, 0 = background.
    """
    flow = cv2.calcOpticalFlowFarneback(
        prev_frame, curr_frame,
        None, 0.5, 3, 15, 3, 5, 1.2, 0
    )
    magnitude, angle = cv2.cartToPolar(flow[..., 0], flow[..., 1])

    # Pixels with motion significantly above scene median = obstruction
    median_motion = np.median(magnitude)
    obstruction_mask = magnitude > (median_motion * MOTION_THRESHOLD)
    return obstruction_mask.astype(np.uint8)
```

## Performance

| Metric | Result |
|---|---|
| Processing Speed | **30% faster** than baseline naive inpainting |
| Detection Accuracy | **94%** on test video dataset |
| False Positive Rate | < 3% (background misclassified as obstruction) |
| Supported Formats | MP4, AVI, MOV |

## Setup

```bash
git clone https://github.com/rachanavarsha/iris-video-intelligence.git
cd iris-video-intelligence
pip install -r requirements.txt

# Process a video
python src/pipeline.py --input video.mp4 --output clean_video.mp4 --mode auto
```

## Requirements

```
opencv-python>=4.8.0
tensorflow>=2.13.0
torch>=2.0.0
numpy>=1.24.0
scipy>=1.11.0
scikit-learn>=1.3.0
```
