
import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import joblib
import os

from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression

from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)


# PAGE CONFIG
st.set_page_config(
    page_title="PCA Classification",
    page_icon="📊",
    layout="wide"
)

st.title("📊 PCA Classification Project")
st.write("Breast Cancer Classification using PCA and Logistic Regression")


# LOAD DATA
@st.cache_data
def load_data():

    data = load_breast_cancer()

    df = pd.DataFrame(
        data.data,
        columns=data.feature_names
    )

    df["Target"] = data.target

    return df


df = load_data()


# DATA OVERVIEW
st.header("1. Dataset Overview")

col1, col2, col3 = st.columns(3)

col1.metric("Total Rows", df.shape[0])
col2.metric("Total Features", df.shape[1] - 1)
col3.metric("Target Classes", df["Target"].nunique())

st.dataframe(df.head())


# SPLIT DATA
x = df.drop(columns="Target")
y = df["Target"]

xtrain, xtest, ytrain, ytest = train_test_split(
    x,
    y,
    test_size=0.2,
    random_state=4,
    stratify=y
)


# MODEL TRAINING
@st.cache_resource
def train_model():

    model = Pipeline([
        ("scaler", StandardScaler()),
        ("pca", PCA(n_components=0.95)),
        ("model", LogisticRegression(max_iter=1000))
    ])

    model.fit(xtrain, ytrain)

    return model


best_model = train_model()

pred = best_model.predict(xtest)

accuracy = accuracy_score(ytest, pred)


# PCA INFORMATION
pca = best_model.named_steps["pca"]

st.header("2. PCA Dimension Reduction")

col1, col2, col3 = st.columns(3)

col1.metric("Original Features", xtrain.shape[1])
col2.metric("Reduced Features", pca.n_components_)
col3.metric(
    "Explained Variance",
    f"{pca.explained_variance_ratio_.sum() * 100:.2f}%"
)


# PCA VISUALIZATION
st.subheader("PCA Visualization")

scaled_data = best_model.named_steps["scaler"].transform(xtrain)

pca_data = pca.transform(scaled_data)

fig, ax = plt.subplots(figsize=(8, 5))

scatter = ax.scatter(
    pca_data[:, 0],
    pca_data[:, 1],
    c=ytrain,
    cmap="coolwarm"
)

ax.set_xlabel("Principal Component 1")
ax.set_ylabel("Principal Component 2")
ax.set_title("PCA Visualization")

plt.colorbar(scatter, ax=ax)

st.pyplot(fig)
plt.close(fig)


# MODEL EVALUATION
st.header("3. Logistic Regression Model Evaluation")

st.metric("Model Accuracy", f"{accuracy * 100:.2f}%")

st.subheader("Classification Report")

report = classification_report(
    ytest,
    pred,
    output_dict=True
)

st.dataframe(pd.DataFrame(report).transpose())


# CONFUSION MATRIX
st.subheader("Confusion Matrix")

cm = confusion_matrix(ytest, pred)

fig, ax = plt.subplots()

ax.imshow(cm, cmap="Blues")

ax.set_xlabel("Predicted")
ax.set_ylabel("Actual")
ax.set_xticks([0, 1])
ax.set_yticks([0, 1])

for i in range(2):
    for j in range(2):
        ax.text(j, i, cm[i, j], ha="center", va="center")

st.pyplot(fig)
plt.close(fig)


# PREDICTION
st.header("4. Make Prediction")

st.write("Enter feature values to predict the result.")

input_data = {}

for feature in x.columns:

    input_data[feature] = st.number_input(
        feature,
        value=float(x[feature].median()),
        format="%.5f"
    )


if st.button("Predict"):

    input_df = pd.DataFrame([input_data])

    prediction = best_model.predict(input_df)[0]

    if prediction == 0:
        st.error("Prediction: Malignant")
    else:
        st.success("Prediction: Benign")


# SAVE MODEL
MODEL_FILE = "best_pca_classification_model.joblib"

joblib.dump(best_model, MODEL_FILE)

with open(MODEL_FILE, "rb") as file:

    st.download_button(
        label="Download Best PCA Model",
        data=file,
        file_name=MODEL_FILE,
        mime="application/octet-stream"
    )


st.success("PCA Classification App Ready!")
