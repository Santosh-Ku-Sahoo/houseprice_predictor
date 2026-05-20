import streamlit as st
import pandas as pd
import joblib
import math

# try to load model, grab it from cache if possible
@st.cache_resource
def get_model():
    try:
        return joblib.load('house_price_model.pkl')
    except:
        st.error("Model not found. Run train.py first")
        st.stop()

mdl = get_model()

st.title("House Price Predictor")
st.write("Enter house details to get an estimate")

col1, col2 = st.columns(2)

with col1:
    area = st.number_input("Area (sq ft)", 100, 10000, 1500, 100)
    beds = st.number_input("Bedrooms", 1, 10, 3)
    baths = st.number_input("Bathrooms", 1, 10, 2)

with col2:
    age = st.number_input("Property Age (years)", 0, 150, 10)
    loc = st.selectbox("Location", ["Downtown", "Suburban", "Rural", "ontown"])

st.markdown("---")
if st.button("Predict"):
    df = pd.DataFrame({
        'area': [area],
        'bedrooms': [beds],
        'bathrooms': [baths],
        'age': [age],
        'location': [loc]
    })
    
    pred = math.ceil(mdl.predict(df)[0] / 100000.0) * 100000
    st.success(f"Estimated price: ₹{pred:,}")
