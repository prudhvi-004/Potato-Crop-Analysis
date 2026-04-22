import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image

# =========================
# Page Config
# =========================
st.set_page_config(
    page_title="Potato Disease AI",
    page_icon="🥔",
    layout="wide"
)

# =========================
# Custom CSS (UI Upgrade)
# =========================
st.markdown("""
    <style>
    .main {
        background-color: #0e1117;
    }
    .title {
        font-size: 40px;
        font-weight: bold;
        color: #4CAF50;
    }
    .subtitle {
        font-size: 18px;
        color: #CCCCCC;
    }
    .result-box {
        padding: 20px;
        border-radius: 10px;
        background-color: #1c1f26;
        text-align: center;
    }
    </style>
""", unsafe_allow_html=True)

# =========================
# Load Model
# =========================
@st.cache_resource
def load_model():
    return tf.keras.models.load_model("potato_model.h5")

model = load_model()

CLASS_NAMES = [
    'Early Blight',
    'Late Blight',
    'Healthy'
]

# =========================
# Sidebar
# =========================
with st.sidebar:
    st.title("⚙️ Settings")
    st.write("Upload an image and get instant predictions.")
    show_probs = st.toggle("Show Probabilities", True)

    st.markdown("---")
    st.info("Model trained on PlantVillage dataset.")

# =========================
# Header
# =========================
st.markdown('<div class="title">🥔 Potato Disease Detection</div>', unsafe_allow_html=True)
st.markdown('<div class="subtitle">AI-powered plant health analysis</div>', unsafe_allow_html=True)

st.markdown("---")

# =========================
# Layout Columns
# =========================
col1, col2 = st.columns([1, 1])

# =========================
# Image Upload
# =========================
with col1:
    uploaded_file = st.file_uploader("📤 Upload Leaf Image", type=["jpg", "png", "jpeg"])

    if uploaded_file:
        image = Image.open(uploaded_file).convert("RGB")
        st.image(image, caption="Uploaded Image", use_container_width=True)

# =========================
# Prediction Logic
# =========================
def preprocess_image(image):
    image = image.resize((255, 255))
    image = np.array(image) / 255.0
    image = np.expand_dims(image, axis=0)
    return image

# =========================
# Prediction Output
# =========================
with col2:
    if uploaded_file:
        processed_image = preprocess_image(image)

        with st.spinner("🔍 Analyzing..."):
            predictions = model.predict(processed_image)

        predicted_class = CLASS_NAMES[np.argmax(predictions)]
        confidence = np.max(predictions)

        st.markdown('<div class="result-box">', unsafe_allow_html=True)
        st.subheader("🌿 Prediction")
        st.success(predicted_class)
        st.write(f"Confidence: **{confidence:.2f}**")
        st.markdown('</div>', unsafe_allow_html=True)

        # =========================
        # Progress Bars (Pro UI)
        # =========================
        if show_probs:
            st.markdown("### 📊 Class Probabilities")
            for i, prob in enumerate(predictions[0]):
                st.write(CLASS_NAMES[i])
                st.progress(float(prob))

# =========================
# Footer
# =========================
st.markdown("---")
st.caption("Built with ❤️ using TensorFlow & Streamlit")