# 🧠 Intelligent Speech Signal Analysis for Early Detection of Parkinson's Disease

![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white)
![Scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?style=for-the-badge)
![SHAP](https://img.shields.io/badge/SHAP-FF6F00?style=for-the-badge)
![NVIDIA Jetson](https://img.shields.io/badge/Jetson-76B900?style=for-the-badge&logo=nvidia&logoColor=white)

**SEED GRANT Funded Project | Presented at Quantum Horizons 2025**

**84.23% Accuracy | Interpretable ML + Real-time Deployment on Jetson Orin Nano**

---

## 📝 Problem Statement

Parkinson’s Disease (PD) is a neurodegenerative disorder that affects **90% of patients** with early voice impairments (hypophonia, tremor, breathiness).  
Traditional diagnosis is invasive, expensive, and often late.  
There is a critical need for a **non-invasive, accurate, and clinically interpretable** screening tool using only speech signals.

---

## ✨ Solution

This project builds a complete end-to-end ML pipeline that:
- Extracts 20+ voice biomarkers from sustained vowel recordings
- Trains **27 models** (including advanced ensembles & stacking)
- Uses **SHAP** for full interpretability (explains WHY the model predicts PD)
- Achieves **84.23% accuracy** with Gradient Boosting
- Deploys on **Jetson Orin Nano** for real-time voice analysis

**Key Innovation**: SHAP analysis makes the black-box model transparent for doctors.

---

## 🚀 How It Works (Complete Pipeline)

1. **Data Input**  
   - Sustained vowel .wav files + metadata (PD vs Healthy)

2. **Feature Extraction** (model train for all features.py)
   - Core: Librosa + Parselmouth (pitch, MFCCs, jitter, shimmer, HNR, ZCR)
   - Custom: Tremor (FFT), monotone pitch std, breathiness, hoarseness, stumbling
   - Combined into CSV

3. **Model Training**
   - 27 models evaluated (LR, KNN, SVC, RF, GB, XGB, Stacking, Voting, etc.)
   - Best: **Gradient Boosting** → 84.23% accuracy
   - Second best: Bagging → Highest ROC AUC (0.9024)

4. **SHAP Interpretability** (shap_analysis.py)
   - Explains every prediction
   - Top biomarkers: monotone_pitch_std_hz, tremor, MFCCs, age

5. **Deployment**
   - Real-time voice analysis on Jetson Orin Nano

---

## 📊 Key Results (from Conference Poster)

- **Best Model**: Gradient Boosting  
  - Accuracy: **84.23%**  
  - Precision: 0.8683  
  - Recall: 0.8423  
  - F1: 0.8334  
  - ROC AUC: 0.8675

- **Highest Sensitivity**: Bagging (ROC AUC **0.9024**)

- **Top Biomarkers** (SHAP validated):  
  - Hypophonia (monotone pitch std)  
  - Vocal tremor & instability (MFCCs)  
  - Age (epidemiological baseline)

---

## 📁 Project Structure
Parkinson-Disease-Detection-ML/
├── model train for all features.py     ← Trains 27+ models + saves everything
├── shap_analysis.py                    ← Full SHAP dashboard & explanations
├── final parkinson con poster.pdf      ← Official conference poster
├── ml_results/                         ← All outputs
│   ├── models/                         ← Saved .joblib models
│   ├── shap_analysis/                  ← All plots + interactive HTML dashboard
│   └── model_comparison_results.csv
├── output_training_dataset_pd.csv
├── output_training_dataset_healthy.csv
└── README.md
text---

## 🛠️ Technologies Used

- **Core**: Python, pandas, scikit-learn, joblib
- **Audio Features**: Librosa, Parselmouth
- **Models**: GradientBoosting, Bagging, Stacking, XGBoost, Voting
- **Interpretability**: SHAP (TreeExplainer + KernelExplainer)
- **Deployment**: NVIDIA Jetson Orin Nano
- **Visualization**: Matplotlib, Seaborn, HTML Dashboard

---

## 📖 Detailed Code Explanation

### 1. `model train for all features.py`
- Loads PD + Healthy datasets
- Preprocesses (scaling, one-hot, alignment)
- Trains **27 models** + 9 advanced ensembles
- Cross-validation (StratifiedKFold)
- Saves models, predictions, feature importances, learning curves
- Generates summary plots

### 2. `shap_analysis.py`
- Loads top 5 models
- Computes SHAP values (TreeExplainer for speed)
- Creates:
  - Bar & Beeswarm plots
  - Waterfall & Force plots (individual explanations)
  - Dependence plots
  - Interactive HTML Dashboard
  - Consensus ranking CSV
  - Full Markdown report

---
