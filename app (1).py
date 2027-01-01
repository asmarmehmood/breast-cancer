import streamlit as st
import pandas as pd
import joblib

st.title("Breast Cancer Prediction (practice project)")
st.warning("Sirf seekhne ke liye. Asal diagnosis ke liye doctor se milein.")

model = joblib.load("cancer_model (1).joblib")
file = st.file_uploader("CSV upload karein", type="csv")

if file is not None:
    data = pd.read_csv(file)
    data["Prediction"] = model.predict(data)
    data["Result"] = data["Prediction"].map({0: "Malignant", 1: "Benign"})
    st.dataframe(data[["Result"]])
