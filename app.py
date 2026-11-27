# app.py
# Interactive Iris Flower Prediction Web App

import streamlit as st
import pickle
import math
from pathlib import Path

# Page configuration
st.set_page_config(
    page_title="Iris Flower Prediction",
    page_icon="🌸",
    layout="centered"
)

# Load trained model
MODEL_PATH = Path(__file__).parent / "iris_model.pkl"

@st.cache_resource
def load_model():
    with open(MODEL_PATH, "rb") as file:
        return pickle.load(file)

# Check model file
if not MODEL_PATH.exists():
    st.error("Model file not found! Please run train_model.py first.")
    st.stop()

model = load_model()

X_train = model["X_train"]
y_train = model["y_train"]

# Prediction function
def predict_flower(row):

    distances = []

    for features, label in zip(X_train, y_train):

        distance = math.sqrt(
            sum(
                (a - b) ** 2
                for a, b in zip(row, features)
            )
        )

        distances.append((distance, label))

    distances.sort(key=lambda item: item[0])

    nearest = distances[:5]

    votes = {}

    for distance, label in nearest:
        votes[label] = votes.get(label, 0) + 1

    prediction = max(votes, key=votes.get)

    confidence = votes[prediction] / 5 * 100

    return prediction, confidence

# Application title
st.title("🌸 Iris Flower Prediction App")

st.write(
    "Enter flower measurements below "
    "to predict the Iris flower species."
)

st.divider()

# Input section
st.subheader("Enter Flower Measurements")

col1, col2 = st.columns(2)

with col1:
    sepal_length = st.slider(
        "Sepal Length (cm)",
        4.0, 8.0, 5.1, 0.1
    )

    sepal_width = st.slider(
        "Sepal Width (cm)",
        2.0, 4.5, 3.5, 0.1
    )

with col2:
    petal_length = st.slider(
        "Petal Length (cm)",
        1.0, 7.0, 1.4, 0.1
    )

    petal_width = st.slider(
        "Petal Width (cm)",
        0.1, 2.5, 0.2, 0.1
    )

# Prediction button
if st.button("Predict Flower Species", type="primary"):

    input_data = [
        sepal_length,
        sepal_width,
        petal_length,
        petal_width
    ]

    prediction, confidence = predict_flower(input_data)

    st.divider()

    st.success("Prediction Completed!")

    st.subheader("Predicted Flower")

    flower_names = {
        "Iris-setosa": "Setosa",
        "Iris-versicolor": "Versicolor",
        "Iris-virginica": "Virginica"
    }


    st.markdown(
        f"## 🌺 {flower_names.get(prediction, prediction)}"
    )

    st.metric(
        "Nearest-neighbour vote share",
        f"{confidence:.0f}%"
    )

    st.info(
        "This percentage is the share of the five "
        "nearest training examples voting for this class. "
        "It is not a calibrated probability."
    )

    st.write("### Input Measurements")

    st.write({
        "Sepal Length": sepal_length,
        "Sepal Width": sepal_width,
        "Petal Length": petal_length,
        "Petal Width": petal_width
    })

# Model information
st.divider()

st.subheader("Model Information")

st.write("Algorithm: K-Nearest Neighbors (KNN)")
st.write("Number of Neighbors: 5")
st.write("Training Records:", len(X_train))
st.write("Test Accuracy:", f"{model['accuracy']:.2f}%")

st.caption("Built using Python 3.14 and Streamlit.")