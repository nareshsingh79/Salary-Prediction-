
import streamlit as st
import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder
from sklearn.linear_model import LinearRegression

st.title("Car Price Prediction")

brand = st.text_input("Brand (e.g., maruti, honda, toyota)")
year = st.text_input("Year (e.g., 2015)")
fuel_type = st.text_input("Fuel Type (petrol/diesel)")
km_driven = st.text_input("Kilometers Driven")
transmission = st.text_input("Transmission (manual/automatic)")

# Sample data
data = {
    'brand': ['maruti', 'hyundai', 'honda', 'toyota', 'tata', 'mahindra', 'ford'],
    'fuel_type': ['petrol', 'diesel', 'petrol', 'diesel', 'petrol', 'diesel', 'diesel'],
    'transmission': ['manual', 'manual', 'automatic', 'manual', 'manual', 'automatic', 'manual'],
    'year': [2014, 2018, 2015, 2016, 2020, 2019, 2013],
    'km_driven': [45000, 25000, 34000, 35000, 24000, 48000, 50000],
    'selling_price': [345000, 456000, 235000, 300000, 465000, 230000, 555000]
}

df = pd.DataFrame(data)

le_brand = LabelEncoder()
le_fuel = LabelEncoder()
le_trans = LabelEncoder()

df['brand'] = le_brand.fit_transform(df['brand'])
df['fuel_type'] = le_fuel.fit_transform(df['fuel_type'])
df['transmission'] = le_trans.fit_transform(df['transmission'])

x = df[['brand', 'year', 'fuel_type', 'km_driven', 'transmission']]
y = df['selling_price']

model = LinearRegression()
model.fit(x, y)

if st.button("Predict Price"):
    try:
        # Encode user inputs
        brand_encoded = le_brand.transform([brand])[0]
        fuel_encoded = le_fuel.transform([fuel_type])[0]
        trans_encoded = le_trans.transform([transmission])[0]
        year = int(year)
        km_driven = int(km_driven)

        # Predict
        input_array = np.array([[brand_encoded, year, fuel_encoded, km_driven, trans_encoded]])
        price = model.predict(input_array)[0]
        st.success(f"Estimated Car Price: ₹{round(price)}")
    except Exception as e:
        st.error(f"Error: {e}")

