import streamlit as st
import numpy as np
import pandas as pd
import joblib
import matplotlib.pyplot as plt

# -----------------------------
# Load trained model
# -----------------------------
model = joblib.load("fraud_model.pkl")

# -----------------------------
# Page settings
# -----------------------------
st.set_page_config(page_title="Credit Card Fraud Detection", layout="wide")

st.title("💳 Credit Card Fraud Detection System")

# -----------------------------
# Manual Prediction Section
# -----------------------------
st.header("Manual Transaction Prediction")

st.write("Enter transaction features to predict fraud.")

features = []

for i in range(30):
    val = st.number_input(f"Feature V{i}", value=0.0)
    features.append(val)

if st.button("Predict Transaction"):

    input_data = np.array(features).reshape(1, -1)

    prediction = model.predict(input_data)
    probability = model.predict_proba(input_data)

    fraud_prob = probability[0][1]

    st.subheader("Prediction Result")

    st.write("Fraud Probability:", round(fraud_prob * 100, 2), "%")

    if prediction[0] == 0:
        st.success("Legitimate Transaction")
    else:
        st.error("Fraudulent Transaction")

    # Graph
    fig, ax = plt.subplots()

    labels = ["Legitimate", "Fraud"]
    values = [1 - fraud_prob, fraud_prob]

    ax.bar(labels, values)

    ax.set_ylabel("Probability")
    ax.set_title("Fraud Prediction Probability")

    st.pyplot(fig)


# -----------------------------
# CSV Upload Prediction Section
# -----------------------------
st.header("Bulk Transaction Fraud Detection")

uploaded_file = st.file_uploader("Upload Transaction CSV File", type=["csv"])

if uploaded_file is not None:

    data = pd.read_csv(uploaded_file)

    st.subheader("Uploaded Data Preview")
    st.dataframe(data.head())

    # Remove target column if present
    data = data.drop(columns=["Class"], errors="ignore")

    # Prediction
    predictions = model.predict(data)

    data["Prediction"] = predictions

    st.subheader("Prediction Results")
    st.dataframe(data)

    fraud_count = sum(predictions)
    legit_count = len(predictions) - fraud_count

    st.subheader("Fraud Detection Summary")

    st.write("Total Transactions:", len(predictions))
    st.write("Fraudulent Transactions Detected:", fraud_count)
    st.write("Legitimate Transactions:", legit_count)

    # Pie Chart
    fig2, ax2 = plt.subplots()

    labels = ["Legitimate", "Fraud"]
    values = [legit_count, fraud_count]

    ax2.pie(values, labels=labels, autopct="%1.1f%%")

    ax2.set_title("Fraud Detection Distribution")

    st.pyplot(fig2)