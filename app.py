import streamlit as st
import tensorflow as tf
import numpy as np
import json
from PIL import Image
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input

# 1. මොඩලය සහ පන්ති නම් (class names) load කිරීම
@st.cache_resource
def load_my_model():
    model = tf.keras.models.load_model("student_mobilenetv2_transfer_learning.keras")
    with open("class_names.json", "r") as f:
        class_names = json.load(f)
    return model, class_names

model, class_names = load_my_model()

# 2. Streamlit UI
st.title("📸 Image Classification App")
uploaded_file = st.file_uploader("Upload an image...", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    # පින්තූරය පෙන්වීම
    image = Image.open(uploaded_file).convert('RGB')
    st.image(image, caption='Uploaded Image', use_container_width=True)
    
    # Preprocessing
    img_resized = image.resize((160, 160))
    img_array = tf.keras.preprocessing.image.img_to_array(img_resized)
    img_array = np.expand_dims(img_array, axis=0)
    img_processed = preprocess_input(img_array)
    
    # Predict කිරීම
    predictions = model.predict(img_processed)
    predicted_index = np.argmax(predictions[0])
    confidence = 100 * np.max(predictions[0])
    
    # ප්‍රතිඵල පෙන්වීම
    st.subheader(f"Prediction: {class_names[predicted_index]}")
    st.write(f"Confidence: {confidence:.2f}%")
