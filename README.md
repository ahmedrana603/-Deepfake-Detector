# 🕵️ Deepfake Catcher  
### Dual-Branch CNN Fusion for Deepfake Video Detection  

**Python | PyTorch | Computer Vision | Deep Learning | Reproducibility Research**

---

## 📌 Project Overview

Deepfake Catcher is a PyTorch-based deepfake video detection system built around a **dual-branch CNN fusion architecture (EfficientNet-B4 + XceptionNet)** trained and evaluated on the **FaceForensics++ dataset**.

The project exists in two stages:

- **Stage 1:** Reproduction of a published deepfake detection paper from scratch without original code access to verify reported results.
- **Stage 2:** Improved reusable pipeline with proper preprocessing, stratified splitting, and full evaluation tooling.

The system demonstrates:
- Multi-backbone feature fusion  
- Face-region preprocessing  
- Reproducibility analysis  
- Deep learning evaluation metrics  

---

## 🌟 Core Features

- Dual-backbone fusion (EfficientNet-B4 + XceptionNet)
- Frame-level Real/Fake classification
- MTCNN-based face detection & cropping
- Paper reproduction with accuracy comparison
- Stratified dataset splitting
- Early stopping & LR scheduling
- Training curves + confusion matrix generation
- Deterministic training (fixed seed)

---

## 🧠 Model Architecture

**Backbones:**
- EfficientNet-B4 → 1792-d texture features  
- XceptionNet → 2048-d deepfake features  

**Fusion:**
- Concatenation → 3840-d feature vector  

**Classifier:**
FC(1024) → BatchNorm → ReLU → Dropout →  
FC(256) → ReLU → Dropout →  
FC(2) → Softmax  

---

## 🛠️ Tech Stack

**Core:**
- Python 3.10+
- PyTorch
- Torchvision

**Models:**
- timm (EfficientNet, XceptionNet)
- facenet-pytorch (MTCNN)

**Data & Eval:**
- OpenCV
- NumPy
- scikit-learn

**Visualization:**
- Matplotlib
- Seaborn

**Environment:**
- Google Colab (GPU T4)
- Kaggle API (FaceForensics++)

**Tools:**
- Jupyter Notebook
- Git & GitHub

---

## 📁 Project Structure

```

DEEPFAKE_CATCHER/
├── notebooks/
│   ├── 01_paper_reproduction.ipynb
│   └── 02_improved_pipeline.ipynb
│
├── outputs/
│   ├── training_curves.png
│   ├── confusion_matrix.png
│   ├── accuracy_comparison.png
│   ├── metrics.json
│   └── best_model.pth
│
└── README.md

````

---

## ⚙️ Decision Logic

- EfficientNet → texture artifact detection  
- XceptionNet → spatial deepfake patterns  
- Fusion layer → combined representation  
- Output → Real / Fake prediction  

Metrics:
- Accuracy  
- F1-score  
- AUC-ROC  

---

## 🧪 Results

- Accuracy: **92.67%** (Paper: 92.40%)  
- F1 Score: **92.66%**  
- AUC-ROC: **97.49%**  
- Improvement: **+0.27% vs paper**

---

## 🚀 How to Run

```bash
pip install torch torchvision timm facenet-pytorch
pip install opencv-python scikit-learn matplotlib seaborn pandas tqdm
````

Run notebooks:

1. `01_paper_reproduction.ipynb`
2. `02_improved_pipeline.ipynb`

Outputs are saved automatically in `/outputs`.

---

## 🎯 Use Cases

* Deepfake detection research
* ML reproducibility studies
* CNN fusion architecture demo
* Computer vision portfolio project

---

## 🔮 Future Work

* Full FaceForensics++ training
* RetinaFace integration
* Grad-CAM explainability
* ONNX deployment
* Video-level aggregation

---

## 📚 Academic Note

Built for educational & research purposes as a reproducibility study of a published deepfake detection paper using public datasets.

---

## 👨‍💻 Author

**Ahmed Ghaffar**
LinkedIn: [https://www.linkedin.com/in/ahmed-ghaffar-504018271](https://www.linkedin.com/in/ahmed-ghaffar-504018271)

---
