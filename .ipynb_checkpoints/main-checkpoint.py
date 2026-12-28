import os
import json
import numpy as np
import pandas as pd
import streamlit as st
import tensorflow as tf
import joblib
import cv2
from PIL import Image
import matplotlib.pyplot as plt

# Optional SHAP import for Tab 2
try:
    import shap
    SHAP_AVAILABLE = True
except ImportError:
    SHAP_AVAILABLE = False

# =====================================================================
# PAGE CONFIG
# =====================================================================
st.set_page_config(
    page_title="FXAI Crop Stress Diagnostics",
    page_icon="🌿",
    layout="wide"
)

# =====================================================================
# PATHS & CONSTANTS
# =====================================================================
CNN_MODEL_PATH = "models/saved_models/fxai_5class_federated_model.h5"
LABELS_PATH = "models/saved_models/fxai_5class_labels.json"
RF_MODEL_PATH = "models/saved_models/random_forest_env_model.pkl"
FEATURES_PATH = "data/processed/feature_names.csv"
IMG_SIZE = (224, 224)

DEFAULT_LABELS = {
    0: "0_Healthy",
    1: "1_Bacterial_Spot",
    2: "2_Early_Blight",
    3: "3_Leaf_Curl_Mosaic",
    4: "4_Nutrient_Deficiency"
}

ADVISORY_MAP = {
    "0_Healthy": {
        "severity": "No Stress",
        "color": "green",
        "action": "Maintain current irrigation, balanced NPK fertilization, and routine scouting every 7–10 days."
    },
    "1_Bacterial_Spot": {
        "severity": "Bacterial Infection",
        "color": "orange",
        "action": "Isolate heavily infected leaves, avoid overhead watering, sanitize tools, and apply a copper-based bactericide per local extension guidelines."
    },
    "2_Early_Blight": {
        "severity": "Fungal Disease",
        "color": "red",
        "action": "Prune lower affected foliage to improve airflow, apply recommended fungicides (e.g., chlorothalonil or mancozeb), and practice crop rotation."
    },
    "3_Leaf_Curl_Mosaic": {
        "severity": "Viral / Pest Vector",
        "color": "red",
        "action": "Control whitefly/aphid vectors immediately using yellow sticky traps or neem-based sprays. Remove severely stunted plants to curb spread."
    },
    "4_Nutrient_Deficiency": {
        "severity": "Abiotic Stress",
        "color": "orange",
        "action": "Conduct a quick soil pH check (target 6.0–6.8) and apply balanced NPK or foliar micronutrient feed (Nitrogen/Iron/Magnesium)."
    }
}

# =====================================================================
# CACHED ASSET LOADERS
# =====================================================================
@st.cache_resource
def load_vision_model():
    if not os.path.exists(CNN_MODEL_PATH):
        return None
    return tf.keras.models.load_model(CNN_MODEL_PATH, compile=False)

@st.cache_data
def load_class_labels():
    if os.path.exists(LABELS_PATH):
        with open(LABELS_PATH, "r") as f:
            raw = json.load(f)
        return {int(k): v for k, v in raw.items()}
    return DEFAULT_LABELS

@st.cache_resource
def load_tabular_model():
    if not os.path.exists(RF_MODEL_PATH):
        return None
    return joblib.load(RF_MODEL_PATH)

@st.cache_data
def load_feature_names():
    if os.path.exists(FEATURES_PATH):
        return pd.read_csv(FEATURES_PATH)["0"].tolist()
    return None

# =====================================================================
# GRAD-CAM HELPER (5-CLASS MOBILENETV2)
# =====================================================================
def make_gradcam_heatmap(img_array, model, pred_index=None):
    base_model = model.layers[1]
    last_conv_layer = base_model.get_layer("out_relu")

    grad_model_base = tf.keras.Model(
        inputs=base_model.input,
        outputs=[last_conv_layer.output, base_model.output]
    )

    with tf.GradientTape() as tape:
        conv_outputs, x = grad_model_base(img_array)
        for layer in model.layers[2:]:
            x = layer(x)
        preds = x
        if pred_index is None:
            pred_index = tf.argmax(preds[0])
        class_channel = preds[:, pred_index]

    grads = tape.gradient(class_channel, conv_outputs)
    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
    conv_outputs = conv_outputs[0]
    heatmap = conv_outputs @ pooled_grads[..., tf.newaxis]
    heatmap = tf.squeeze(heatmap)
    heatmap = tf.maximum(heatmap, 0) / (tf.math.reduce_max(heatmap) + 1e-8)
    return heatmap.numpy(), preds[0].numpy()

def create_gradcam_overlay(pil_img, heatmap):
    img_np = np.array(pil_img.resize(IMG_SIZE).convert("RGB")) / 255.0
    heatmap_resized = cv2.resize(heatmap, IMG_SIZE)
    heatmap_colored = cv2.applyColorMap(np.uint8(255 * heatmap_resized), cv2.COLORMAP_JET)
    heatmap_colored = cv2.cvtColor(heatmap_colored, cv2.COLOR_BGR2RGB) / 255.0
    overlay = np.clip(0.6 * img_np + 0.4 * heatmap_colored, 0, 1)
    return img_np, heatmap_resized, overlay

# =====================================================================
# HEADER
# =====================================================================
st.title("🌿 Federated & Explainable AI (FXAI) Crop Stress Diagnostics")
st.caption(
    "5-Class Leaf Stress Vision Model (MobileNetV2 + FedAvg across Ado-Ekiti, Ikere-Ekiti & Iyin-Ekiti) "
    "paired with Environmental/Soil Stress Risk Assessment."
)

tab1, tab2, tab3 = st.tabs([
    "📷 Leaf Stress & Grad-CAM",
    "🌱 Soil & Environmental Risk",
    "📊 Federated Network & Model Info"
])

# =====================================================================
# TAB 1: LEAF DISEASE DIAGNOSIS + GRAD-CAM
# =====================================================================
with tab1:
    st.subheader("Upload a Crop Leaf Image")
    cnn_model = load_vision_model()
    idx_to_class = load_class_labels()

    if cnn_model is None:
        st.error(f"Vision model not found at `{CNN_MODEL_PATH}`. Run `PlantVillage_5Class_FXAI.ipynb` first.")
    else:
        uploaded_file = st.file_uploader(
            "Choose a leaf image (JPG, JPEG, PNG)",
            type=["jpg", "jpeg", "png"]
        )

        if uploaded_file is not None:
            image = Image.open(uploaded_file).convert("RGB")
            img_resized = image.resize(IMG_SIZE)
            img_array = np.expand_dims(np.array(img_resized, dtype=np.float32) / 255.0, axis=0)

            with st.spinner("Running 5-class Federated CNN inference & Grad-CAM..."):
                heatmap, probs = make_gradcam_heatmap(img_array, cnn_model)
                pred_idx = int(np.argmax(probs))
                pred_label = idx_to_class.get(pred_idx, f"Class {pred_idx}")
                confidence = float(probs[pred_idx])
                orig_np, heat_np, overlay_np = create_gradcam_overlay(image, heatmap)

            advisory = ADVISORY_MAP.get(pred_label, {
                "severity": "Unknown",
                "color": "gray",
                "action": "Consult an agricultural extension officer."
            })

            st.markdown(f"### Diagnosis: **{pred_label.replace('_', ' ')}** ({confidence:.1%} confidence)")
            st.info(f"**Category:** {advisory['severity']}  \n**Recommended Action:** {advisory['action']}")

            col1, col2, col3 = st.columns(3)
            with col1:
                st.image(orig_np, caption="Original Leaf (224×224)", use_container_width=True)
            with col2:
                fig_h, ax_h = plt.subplots(figsize=(4, 4))
                ax_h.imshow(heat_np, cmap="jet")
                ax_h.axis("off")
                st.pyplot(fig_h)
                plt.close(fig_h)
                st.caption("Grad-CAM Activation Heatmap")
            with col3:
                st.image(overlay_np, caption="Grad-CAM Overlay (Model Focus)", use_container_width=True)

            st.markdown("#### Class Probability Breakdown")
            prob_df = pd.DataFrame({
                "Stress Class": [idx_to_class[i].replace("_", " ") for i in range(len(probs))],
                "Probability": probs
            }).sort_values("Probability", ascending=False)
            st.bar_chart(prob_df.set_index("Stress Class"))

# =====================================================================
# TAB 2: SOIL & ENVIRONMENTAL RISK (UNSCALED RANDOM FOREST + SHAP)
# =====================================================================
with tab2:
    st.subheader("Soil & Weather Stress Risk Predictor")
    rf_model = load_tabular_model()
    feature_cols = load_feature_names()

    if rf_model is None or feature_cols is None:
        st.error(f"Tabular model (`{RF_MODEL_PATH}`) or feature list (`{FEATURES_PATH}`) not found.")
    else:
        c1, c2, c3 = st.columns(3)
        with c1:
            soil_ph = st.slider("Soil pH", 4.0, 9.0, 6.2, 0.1)
            temperature = st.slider("Temperature (°C)", 5.0, 45.0, 28.0, 0.5)
            humidity = st.slider("Humidity (%)", 10.0, 100.0, 72.0, 1.0)
        with c2:
            wind_speed = st.slider("Wind Speed (km/h)", 0.0, 30.0, 6.0, 0.5)
            nitrogen = st.slider("Nitrogen (N)", 0.0, 150.0, 60.0, 1.0)
            phosphorus = st.slider("Phosphorus (P)", 0.0, 100.0, 45.0, 1.0)
        with c3:
            potassium = st.slider("Potassium (K)", 0.0, 100.0, 40.0, 1.0)
            soil_quality = st.slider("Soil Quality Index", 0.0, 100.0, 50.0, 1.0)
            soil_types = [c.replace("Soil_Type_", "") for c in feature_cols if c.startswith("Soil_Type_")]
            crop_types = [c.replace("Crop_Type_", "") for c in feature_cols if c.startswith("Crop_Type_")]
            selected_soil = st.selectbox("Soil Type", ["Clay (Base)"] + soil_types)
            selected_crop = st.selectbox("Crop Type", ["Barley (Base)"] + crop_types)

        # Build unscaled single-row input matching feature_names.csv
        input_row = {col: 0.0 for col in feature_cols}
        numeric_inputs = {
            "Soil_pH": soil_ph,
            "Temperature": temperature,
            "Humidity": humidity,
            "Wind_Speed": wind_speed,
            "N": nitrogen,
            "P": phosphorus,
            "K": potassium,
            "Soil_Quality": soil_quality
        }
        for k, v in numeric_inputs.items():
            if k in input_row:
                input_row[k] = float(v)

        soil_col = f"Soil_Type_{selected_soil}"
        if soil_col in input_row:
            input_row[soil_col] = 1.0

        crop_col = f"Crop_Type_{selected_crop}"
        if crop_col in input_row:
            input_row[crop_col] = 1.0

        X_input = pd.DataFrame([input_row], columns=feature_cols).to_numpy(dtype=np.float32)

        if st.button("Assess Environmental Stress Risk", type="primary"):
            stress_prob = float(rf_model.predict_proba(X_input)[0, 1])
            is_stressed = stress_prob >= 0.5

            if is_stressed:
                st.error(f"⚠️ **High Stress Risk Detected** — Probability: **{stress_prob:.1%}**")
            else:
                st.success(f"✅ **Low Stress Risk (Healthy Conditions)** — Stress Probability: **{stress_prob:.1%}**")

            if SHAP_AVAILABLE:
                with st.expander("View SHAP Local Explanation"):
                    explainer = shap.TreeExplainer(rf_model)
                    shap_vals = explainer.shap_values(X_input)
                    if isinstance(shap_vals, list):
                        sv = shap_vals[1][0]
                    elif len(np.array(shap_vals).shape) == 3:
                        sv = shap_vals[0, :, 1]
                    else:
                        sv = shap_vals[0]

                    contrib_df = pd.DataFrame({
                        "Feature": feature_cols,
                        "SHAP Impact": sv
                    }).sort_values("SHAP Impact", key=abs, ascending=False).head(10)
                    st.bar_chart(contrib_df.set_index("Feature"))

# =====================================================================
# TAB 3: FEDERATED NETWORK OVERVIEW
# =====================================================================
with tab3:
    st.subheader("5-Class Federated Learning Dataset Architecture (9,000 Images)")
    col_a, col_b = st.columns(2)

    with col_a:
        st.markdown("**Location / Node Distribution**")
        loc_df = pd.DataFrame({
            "Location / Node": [
                "Node 1 — Ado-Ekiti",
                "Node 2 — Ikere-Ekiti",
                "Node 3 — Iyin-Ekiti",
                "PlantVillage Supplement"
            ],
            "Images": [850, 450, 100, 7600],
            "Soil Records": [850, 450, 100, 0]
        })
        st.dataframe(loc_df, hide_index=True, use_container_width=True)

    with col_b:
        st.markdown("**5-Class Target Distribution**")
        cls_df = pd.DataFrame({
            "Class": [
                "0. Healthy",
                "1. Bacterial Spot",
                "2. Early Blight",
                "3. Leaf Curl / Mosaic",
                "4. Nutrient Deficiency"
            ],
            "Count": [2340, 1620, 1710, 1530, 1800],
            "Share": ["26.0%", "18.0%", "19.0%", "17.0%", "20.0%"]
        })
        st.dataframe(cls_df, hide_index=True, use_container_width=True)

    # Display saved figures if present
    fig_paths = {
        "FL Convergence (5-Class)": "reports/figures/fl_5class_convergence.png",
        "5-Class Confusion Matrix": "reports/figures/cnn_5class_confusion_matrix.png",
        "5-Class ROC-AUC Curve": "reports/figures/cnn_5class_roc_auc_curve.png"
    }
    st.markdown("**Saved Evaluation Artifacts**")
    fcols = st.columns(3)
    for col, (title, path) in zip(fcols, fig_paths.items()):
        with col:
            if os.path.exists(path):
                st.image(path, caption=title, use_container_width=True)
            else:
                st.caption(f"{title}: not generated yet.")