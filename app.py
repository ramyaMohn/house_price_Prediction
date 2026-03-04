import streamlit as st
import numpy as np
import joblib 
model=joblib.load("house_price_model.pkl")
st.set_page_config(page_title="House price predictor",layout="centered")
st.title("House price Predictor")
st.write("Enter house details")
area=st.number_input("Area (in sqft)",min_value=300,max_value=10000)
bedrooms=st.selectbox("Bedrooms",[1,2,3,4,5])
bathrooms=st.selectbox("Bathrooms",[1,2,3,4])
floors=st.selectbox("Floors",[1,2,3])
year_built=st.number_input("Year Built in",min_value=1990,max_value=2025)
condition=st.selectbox("Condition",['Poor','Fair','Good','Excellent'])
garage=st.selectbox("Garage",["Yes","NO"])
location=st.selectbox("Location",['Rural','SubUrban','Urban'])
condition_map = {
    "Poor": 1,
    "Fair": 2,
    "Good": 3,
    "Excellent": 4
}
condition_encoded=condition_map[condition]
garage_encoded= 1 if garage=='Yes' else 0
location_rural= 1 if location=='Rural' else 0
location_suburban= 1 if location=='SubUrban' else 0
location_urban= 1 if location=='Urban' else 0
input_data = np.array([[
    area,
    bedrooms,
    bathrooms,
    floors,
    year_built,
    condition_encoded,
    garage_encoded,
    location_rural,
    location_suburban,
    location_urban
]])
if st.button("Predict"):
    prediction=model.predict(input_data)
    st.write("Predicted price:",prediction)