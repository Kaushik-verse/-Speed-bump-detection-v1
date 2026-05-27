# 🚦 Speed Bump Detection for ADAS
### YOLOv8 · Real-World Dataset · Google Colab Training · Streamlit App

---

## 📐 Project Architecture

```
speed_bump_detection/
│
├── data/                        # (empty – dataset lives in Colab)
├── models/
│   └── best.pt                  # ← Place your trained weights here
│
├── src/
│   ├── inference.py             # Detection pipeline (CPU)
│   └── utils.py                 # Helpers (resize, summary, banner…)
│
├── app.py                       # Streamlit web application
├── requirements.txt             # Python dependencies
├── train_colab.ipynb            # Google Colab training notebook
└── README.md
```

---

## 🔄 End-to-End Workflow

```
Real Dataset (Roboflow)
        │
        ▼
  train_colab.ipynb          ← Run on Google Colab (T4 GPU)
  (YOLOv8 training)
        │
        ▼
     best.pt                 ← Download trained weights
        │
        ▼
  streamlit run app.py       ← Local Mac CPU inference
        │
        ▼
  Upload image → Detect → Bounding box + Confidence
```

---

## 🚀 Quickstart

### Step 1 — Clone / download the project
```bash
git clone <your-repo> speed_bump_detection
cd speed_bump_detection
```

### Step 2 — Install dependencies
```bash
pip install -r requirements.txt
```

### Step 3 — Train model on Google Colab
1. Open `train_colab.ipynb` in [Google Colab](https://colab.research.google.com/)
2. Set Runtime → GPU (T4)
3. Get a free API key at [roboflow.com](https://roboflow.com)
4. Paste API key in Step 3 of the notebook
5. Run all cells
6. Download `best.pt` when prompted

### Step 4 — Place model weights
```bash
mv ~/Downloads/best.pt models/best.pt
```

### Step 5 — Launch the app
```bash
streamlit run app.py
```

Open your browser at **http://localhost:8501**

---

## 📊 Dataset

| Property      | Details                                |
|---------------|----------------------------------------|
| Source        | Roboflow Universe                      |
| Type          | Real-world road images                 |
| Format        | YOLOv8 (YOLO txt annotations)          |
| Classes       | `speed_bump`, `no_speed_bump`          |
| Splits        | train / valid / test                   |
| License       | CC BY 4.0                              |

> ⚠️ **No synthetic data is used.** All images are real road footage for accurate ADAS generalisation.

---

## 🤖 Model

| Property       | Value                |
|----------------|----------------------|
| Architecture   | YOLOv8n (nano)       |
| Parameters     | ~3.2 M               |
| Input size     | 640 × 640            |
| Inference HW   | CPU (Mac)            |
| Framework      | Ultralytics          |

### Training hyperparameters
| Param          | Value     |
|----------------|-----------|
| Epochs         | 100       |
| Patience (ES)  | 20        |
| Batch size     | 16        |
| Optimizer      | AdamW     |
| LR             | 0.001     |
| Augmentation   | Mosaic, MixUp, HSV, flip |

---

## 📈 Evaluation Metrics

The notebook reports:
- **Precision** — of all detections, how many are correct
- **Recall** — of all ground-truth bumps, how many were found
- **mAP@0.5** — mean average precision at IoU=0.5
- **mAP@0.5:0.95** — COCO-style mAP
- **F1 score** — harmonic mean of P and R

---

## 🖥️ Streamlit App Features

| Feature                 | Description                                      |
|-------------------------|--------------------------------------------------|
| Image upload            | JPG, PNG, BMP, WEBP, TIFF                        |
| Confidence slider       | 0.10 – 0.95 (live)                               |
| NMS IoU slider          | Suppress overlapping boxes                        |
| Annotated output        | Bounding boxes + class labels + confidence       |
| Status banner           | SPEED BUMP DETECTED / ROAD CLEAR                 |
| Detection table         | Per-box class, confidence, coordinates           |
| ADAS advisory           | Driver alert message                             |
| Inference time          | Displayed in milliseconds                        |

---

## 🎁 Bonus Features (in `src/utils.py`)

- `process_video_frame()` — integrate with video/webcam pipelines
- `create_result_banner()` — status overlay on output image
- `encode_image_base64()` — for HTML embedding

### Video processing example

```python
import cv2
from ultralytics import YOLO
from src.inference import load_model
from src.utils import process_video_frame

model = load_model("outputs/best.pt")
cap = cv2.VideoCapture("road_video.mp4")

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break
    annotated = process_video_frame(frame, model, conf_threshold=0.4, class_names=model.names)
    cv2.imshow("Speed Bump Detection", annotated)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
```

---

## 🛠️ Troubleshooting

| Issue                          | Fix                                                     |
|--------------------------------|---------------------------------------------------------|
| `Model not found`              | Download `best.pt` from Colab and place in `models/`   |
| Roboflow API error             | Get a free key at roboflow.com                          |
| Slow inference                 | Normal on CPU (~200–600 ms per image)                   |
| Low confidence scores          | Lower the threshold slider in the sidebar               |
| CUDA errors in Colab           | Runtime → Change runtime type → T4 GPU                 |

---

## 📄 License

MIT — free to use, modify, and distribute.
