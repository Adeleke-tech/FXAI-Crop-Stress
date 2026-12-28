# 🌿 FXAI Crop Stress Diagnostics

A **Federated & Explainable AI (FXAI)** decision-support system for crop stress diagnosis and soil/environmental risk assessment, deployed as an interactive **Streamlit** dashboard.

## Overview

The system combines two complementary ML pipelines:
1. **Computer Vision (Federated MobileNetV2 + Grad-CAM):** Classifies crop leaf images into 5 stress categories using Federated Averaging (FedAvg) across simulated regional farm nodes, with Grad-CAM heatmaps highlighting the leaf regions driving each prediction.
2. **Tabular Environmental Risk (Random Forest + SHAP):** Predicts crop stress risk from soil and weather inputs (pH, temperature, humidity, wind speed, N, P, K, soil quality, soil type, and crop type) with SHAP local feature explanations.

## Dataset Architecture (9,000 Images)

Partitioned into **5 crop stress classes** across 4 operational splits:

| Location / Node | Role | Images |
|---|---|---:|
| Node 1 — Ado-Ekiti | Primary Local Client | 850 |
| Node 2 — Ikere-Ekiti | Primary Local Client | 450 |
| Node 3 — Iyin-Ekiti | Primary Local Client | 100 |
| PlantVillage Supplement | Centralized Base Pool | 7,600 |
| **Total** | | **9,000** |

**Classes:** `0_Healthy` · `1_Bacterial_Spot` · `2_Early_Blight` · `3_Leaf_Curl_Mosaic` · `4_Nutrient_Deficiency`

## Features
- **Tab 1 — Leaf Stress & Grad-CAM:** Upload a leaf image for 5-class federated CNN inference, Grad-CAM heatmap/overlay visualization, probability breakdown, and actionable agronomic advice.
- **Tab 2 — Soil & Environmental Risk:** Adjust soil and weather sliders to assess stress probability with local SHAP explanations.
- **Tab 3 — Federated Network & Model Info:** Inspect node/class distributions and saved evaluation plots (FL convergence, 5×5 confusion matrix, and multiclass One-vs-Rest ROC-AUC curve).

## Quickstart

```bash
# Clone the repository
git clone [https://github.com/](https://github.com/)<your-username>/<your-repo-name>.git
cd <your-repo-name>

# Install dependencies
pip install -r requirements.txt

# Launch the Streamlit app
streamlit run app.py
