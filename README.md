# 🚦 Speed Bump Detection for ADAS
### YOLOv8 · Flask Backend · Advanced HTML/CSS UI · Real-World Dataset

---

## 📐 Project Architecture

```text
speed_bump_detection/
│
├── models/
│   └── best.pt                  # Trained YOLOv8 weights
│
├── src/
│   ├── inference.py             # YOLOv8 inference pipeline
│   └── utils.py                 # Helper utilities
│
├── templates/
│   └── index.html               # Futuristic frontend UI
│
├── static/
│   ├── uploads/
│   ├── outputs/
│   └── processed_videos/
│
├── app.py                       # Flask backend server
├── requirements.txt
├── train_colab.ipynb            # Google Colab training notebook
└── README.md
```

---

## 🔄 End-to-End Workflow

```text
Real Dataset (Roboflow)
        │
        ▼
 train_colab.ipynb
 (YOLOv8 Training on Colab GPU)
        │
        ▼
      best.pt
        │
        ▼
 Flask Backend + HTML UI
        │
        ▼
 Upload Image / Video
        │
        ▼
 Real-Time Speed Bump Detection
```

---

## 🚀 Quickstart

### Step 1 — Clone Repository

```bash
git clone https://github.com/Kaushik-verse/-Speed-bump-detection-v1.git
cd -Speed-bump-detection-v1
```

---

### Step 2 — Install Dependencies

```bash
pip install -r requirements.txt
```

---

### Step 3 — Train Model on Google Colab

1. Open `train_colab.ipynb`
2. Enable GPU runtime (T4 recommended)
3. Add your Roboflow API key
4. Run all notebook cells
5. Download `best.pt`

---

### Step 4 — Place Trained Model

Move the downloaded model into the `models/` directory:

```bash
mv ~/Downloads/best.pt models/best.pt
```

---

### Step 5 — Run Flask Application

```bash
python app.py
```

Open browser:

```text
http://127.0.0.1:5000
```

---

## 🖥️ Web Application Features

| Feature | Description |
|---|---|
| Advanced futuristic UI | Custom cyberpunk-inspired HTML/CSS interface |
| Image detection | Upload road images for speed bump detection |
| Video processing | Process full road videos |
| Confidence threshold slider | Adjust model confidence dynamically |
| IoU threshold control | Suppress overlapping detections |
| Real-time metrics | Detection count, confidence, inference time |
| ADAS advisory system | Driver safety recommendations |
| Annotated video download | Download processed output videos |
| Drag-and-drop uploads | Interactive file upload support |

---

## ⚙️ Technology Stack

| Component | Technology |
|---|---|
| Detection Model | YOLOv8n |
| Backend | Flask |
| Frontend | HTML5 + CSS3 + JavaScript |
| Computer Vision | OpenCV |
| Deep Learning | PyTorch |
| Dataset Platform | Roboflow |
| Training Environment | Google Colab GPU |

---

## 🤖 Model Information

| Property | Value |
|---|---|
| Architecture | YOLOv8n |
| Parameters | ~3.2 Million |
| Input Resolution | 640×640 |
| Inference Device | CPU |
| Framework | Ultralytics |

---

## 📊 Detection Features

- Real-world speed bump detection
- Bounding box visualization
- Confidence score display
- Video frame processing
- CPU-based inference
- ADAS safety advisory generation
- Multi-format image/video support

---

## 📈 Evaluation Metrics

The trained model evaluates using:

- Precision
- Recall
- mAP@0.5
- mAP@0.5:0.95
- F1 Score

---

## 📂 Supported File Formats

### Images
- JPG
- PNG
- BMP
- WEBP
- TIFF

### Videos
- MP4
- AVI
- MOV
- MKV
- WEBM

---

## 🛠️ Troubleshooting

| Issue | Solution |
|---|---|
| `Model not found` | Place `best.pt` inside `models/` |
| Flask server not starting | Install dependencies properly |
| Video processing slow | Normal for CPU inference |
| Detection not accurate | Lower confidence threshold |
| Colab GPU unavailable | Change runtime type to T4 GPU |

---

## 📄 License

MIT License

---

## 👨‍💻 Developer

**Kaushik**  
AI/ML Developer · Computer Vision Enthusiast · ADAS Projects
