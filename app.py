import streamlit as st
import tensorflow as tf
import numpy as np
from streamlit_drawable_canvas import st_canvas

MODEL_ACCURACY = 97.84   # Replace with your actual value

model = tf.keras.models.load_model("digit_model.keras")

st.set_page_config(
    page_title="AI Digit Recognizer",
    page_icon="✍️",
    layout="centered"
)

st.title("✍️ AI Handwritten Digit Recognizer")

st.write(
    "Draw a digit between 0 and 9 below."
)

st.metric("Test Accuracy", f"{MODEL_ACCURACY}%")

st.sidebar.header("About the Model")

st.sidebar.info("""
Dataset: MNIST

Training Images: 60,000
Testing Images: 10,000

Architecture:
• Flatten Layer
• Dense (128, ReLU)
• Dense (10, Softmax)

Optimizer: Adam
Epochs: 5
""")

canvas_result = st_canvas(
    fill_color="black",
    stroke_width=15,
    stroke_color="white",
    background_color="black",
    height=280,
    width=280,
    drawing_mode="freedraw",
    key="canvas"
)

if canvas_result.image_data is not None:

    img = canvas_result.image_data[:, :, 0]

    if np.sum(img) > 0:

        img = tf.image.resize(
            img[..., np.newaxis],
            (28, 28)
        )

        img = img.numpy()

        img = img / 255.0

        img = np.expand_dims(img, axis=0)

        prediction = model.predict(img, verbose=0)

        digit = np.argmax(prediction)

        confidence = np.max(prediction) * 100

        st.success(
            f"Predicted Digit: {digit}"
        )

        st.write(
            f"Confidence: {confidence:.2f}%"
        )

        st.subheader("Top 3 Predictions")

        top3 = np.argsort(prediction[0])[-3:][::-1]

        for i in top3:
            st.write(
                f"{i}: {prediction[0][i]*100:.2f}%"
            )

st.divider()

st.header("📈 Model Performance")

st.image(
    "accuracy_graph.png",
    caption="Training vs Validation Accuracy"
)

st.image(
    "loss_graph.png",
    caption="Training vs Validation Loss"
)

st.image(
    "confusion_matrix.png",
    caption="Confusion Matrix"
)