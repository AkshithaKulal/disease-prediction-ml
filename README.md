# 🩺 Disease Prediction from Medical Data Using Machine Learning

An intelligent, production-ready disease prediction system that predicts **Heart Disease**, **Diabetes**, and **Breast Cancer** using structured medical data and classical ML algorithms, with a modern Streamlit frontend and SHAP-powered explainability.

---

## 📋 Table of Contents
- [Features](#-features)
- [Tech Stack](#-tech-stack)
- [Installation](#-installation)
- [Usage](#-usage)
- [Folder Structure](#-folder-structure)
- [ML Pipeline](#-ml-pipeline)
- [Supported Diseases](#-supported-diseases)
- [Evaluation Metrics](#-evaluation-metrics)
- [Screenshots](#-screenshots)

---

## ✨ Features

| Feature | Details |
|---------|---------|
| 🦠 **3 Diseases** | Heart Disease · Diabetes · Breast Cancer |
| 🤖 **4 Algorithms** | Logistic Regression · SVM · Random Forest · XGBoost |
| 📊 **Full EDA** | Correlation · Distributions · Box Plots · Outlier Detection |
| 🧪 **7 Metrics** | Accuracy · Precision · Recall · F1 · ROC-AUC · CV Score · Confusion Matrix |
| 🧠 **SHAP XAI** | Summary Plot · Waterfall · Feature Importance |
| 📋 **Batch Prediction** | Upload CSV · Download results |
| 💾 **Model Persistence** | Download trained models (.pkl) |

---

## 🛠 Tech Stack

- **Python 3.11+**
- **scikit-learn** — ML algorithms, preprocessing, evaluation
- **XGBoost** — Gradient boosted trees
- **SHAP** — Model explainability
- **Streamlit** — Frontend UI
- **Plotly / Seaborn / Matplotlib** — Visualizations
- **Pandas / NumPy** — Data manipulation

---

## 🚀 Installation

### 1. Clone the repository
```bash
git clone https://github.com/youruser/disease_prediction.git
cd disease_prediction
```

### 2. Create a virtual environment
```bash
python -m venv venv
# Windows
venv\Scripts\activate
# macOS / Linux
source venv/bin/activate
```

### 3. Install dependencies
```bash
pip install -r requirements.txt
```

### 4. Download datasets
```bash
python datasets/download_datasets.py
```

### 5. Launch the application
```bash
streamlit run app.py
```

Open your browser at **http://localhost:8501**

---

## 🎮 Usage

### Navigate the Sidebar

| Page | Description |
|------|-------------|
| 🏠 Home | Project overview, objectives, supported diseases |
| 📂 Dataset | Upload CSV, dataset preview, statistics, missing values |
| 📊 EDA | Interactive charts — correlation, distributions, box plots |
| 🤖 Model Training | Select algorithms, tune hyperparameters, view metrics |
| 🔮 Prediction | Enter patient data → disease prediction + risk level |
| 🧠 Explainable AI | SHAP summary, waterfall, and feature importance plots |

### Quick Start Flow
1. Go to **📂 Dataset** → Select a disease → Click **Load & Preprocess**
2. Go to **📊 EDA** → Explore the data interactively
3. Go to **🤖 Model Training** → Click **Train Models** → Compare results
4. Go to **🔮 Prediction** → Enter patient values → Click **Predict**
5. Go to **🧠 Explainable AI** → Generate SHAP plots

---

## 📁 Folder Structure

```
Disease_Prediction/
│
├── datasets/
│   ├── heart.csv
│   ├── diabetes.csv
│   ├── breast_cancer.csv
│   └── download_datasets.py     ← Run once to download data
│
├── notebooks/
│   └── EDA.ipynb                ← Jupyter EDA notebook
│
├── models/                      ← Saved models (.pkl)
│
├── src/
│   ├── __init__.py
│   ├── preprocessing.py         ← Data loading, cleaning, scaling
│   ├── train.py                 ← Model training, hyperparameter tuning
│   ├── predict.py               ← Single & batch prediction engine
│   ├── evaluation.py            ← Metrics computation & reporting
│   ├── visualization.py         ← All chart functions (Plotly)
│   └── utils.py                 ← Constants, logging, helpers
│
├── assets/                      ← Static assets
├── app.py                       ← Streamlit main application
├── requirements.txt
└── README.md
```

---

## ⚙️ ML Pipeline

```
Raw CSV
  ↓ Load Dataset
  ↓ Remove Duplicates
  ↓ Impute Missing Values (median/mode)
  ↓ Label Encode Categoricals
  ↓ Train/Test Split (80:20, stratified)
  ↓ StandardScaler
  ↓ RandomizedSearchCV (Hyperparameter Tuning)
  ↓ Train 4 Models
  ↓ Evaluate (7 metrics)
  ↓ Auto-select Best Model
  ↓ Save Model + Scaler
  ↓ Predict + SHAP Explain
```

---

## 🦠 Supported Diseases

### ❤️ Heart Disease
- **Dataset**: UCI Heart Disease (Cleveland) — 303 samples, 13 features
- **Target**: `target` (0 = No disease, 1 = Disease)
- **Key features**: age, cholesterol, chest pain, max heart rate, ST depression

### 🩸 Diabetes
- **Dataset**: Pima Indians Diabetes — 768 samples, 8 features
- **Target**: `Outcome` (0 = No diabetes, 1 = Diabetes)
- **Key features**: glucose, BMI, insulin, diabetes pedigree function

### 🎗️ Breast Cancer
- **Dataset**: Wisconsin Breast Cancer — 569 samples, 30 features
- **Target**: `diagnosis` (0 = Benign, 1 = Malignant)
- **Key features**: radius, texture, perimeter, area, compactness

---

## 📏 Evaluation Metrics

| Metric | Description |
|--------|-------------|
| Accuracy | Overall correct predictions |
| Precision | True positives / (TP + FP) |
| Recall | True positives / (TP + FN) |
| F1 Score | Harmonic mean of precision and recall |
| ROC-AUC | Area under the ROC curve |
| CV Score | Stratified k-fold cross-validation accuracy |
| Confusion Matrix | TP, FP, FN, TN breakdown |

---

## 🔐 Risk Levels

| Probability | Risk Level |
|-------------|-----------|
| 0% – 35% | 🟢 Low |
| 35% – 65% | 🟡 Medium |
| 65% – 100% | 🔴 High |

---

## 📄 License

MIT License. See [LICENSE](LICENSE) for details.

---

*Built with ❤️ using Python & Streamlit*
