
import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image, ImageOps
import matplotlib.pyplot as plt

st.set_page_config(
    page_title="Handwritten Digit Recognition",
    page_icon="🔢",
    layout="centered"
)

@st.cache_resource
def load_cnn_model():

    from tensorflow.keras.datasets import mnist
    from tensorflow.keras.models import Sequential
    from tensorflow.keras.layers import Conv2D, MaxPooling2D
    from tensorflow.keras.layers import Flatten, Dense

    (X_train, y_train), (X_test, y_test) = mnist.load_data()

    X_train = X_train.reshape(-1, 28, 28, 1) / 255.0

    model = Sequential([
        Conv2D(32, (3, 3), activation='relu',
               input_shape=(28, 28, 1)),
        MaxPooling2D((2, 2)),
        Flatten(),
        Dense(128, activation='relu'),
        Dense(10, activation='softmax')
    ])

    model.compile(
        optimizer='adam',
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy']
    )

    model.fit(
        X_train, y_train,
        epochs=5,
        batch_size=64,
        verbose=0
    )

    return model


st.title("🔢 Handwritten Digit Recognition")
st.write("Upload a handwritten digit image to identify the number.")

uploaded_file = st.file_uploader(
    "Upload your digit image",
    type=["png", "jpg", "jpeg"]
)

if uploaded_file is not None:

    image = Image.open(uploaded_file).convert("L")

    st.image(
        image,
        caption="Uploaded Image",
        width=250
    )

    if st.button("Predict Digit"):

        image = ImageOps.fit(image, (28, 28))

        image_array = np.array(image)

        if np.mean(image_array) > 127:
            image_array = 255 - image_array

        image_array = image_array / 255.0

        image_array = image_array.reshape(1, 28, 28, 1)

        with st.spinner("Analyzing image..."):
            model = load_cnn_model()

            prediction = model.predict(
                image_array,
                verbose=0
            )

        predicted_digit = np.argmax(prediction)
        confidence = np.max(prediction) * 100

        st.success("Prediction Completed!")

        st.subheader(
            f"Predicted Digit: {predicted_digit}"
        )

        st.metric(
            "Prediction Confidence",
            f"{confidence:.2f}%"
        )

else:
    st.info("Please upload a handwritten digit image.")

st.markdown("---")
st.caption("CNN Based Image Classification Project | UNLOX")

