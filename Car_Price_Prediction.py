import streamlit as st
import pandas as pd
import pickle

# Load model and feature columns
try:
    with open("Best_Model.pkl", "rb") as f:
        model_pipeline = pickle.load(f)
    with open("feature_columns.pkl", "rb") as f:
        feature_columns = pickle.load(f)
    with open("name_map.pkl", "rb") as f:
        name_map = pickle.load(f)
except FileNotFoundError:
    st.error("❌ Model or feature file not found.")
    st.stop()

# Normalize name_map keys to lowercase for case-insensitive matching
name_map = {k.strip().lower(): v for k, v in name_map.items()}

# Load and clean car data
try:
    car_data = pd.read_csv("dataset.csv")
    car_data.dropna(subset=['Name', 'Fuel_Type'], inplace=True)

    # Clean and standardize names
    car_data['Name_clean'] = (
        car_data['Name']
        .astype(str)
        .str.strip()
        .str.replace(r'\s+', ' ', regex=True)
        .str.lower()
    )

    # Only show car names that exist in dataset
    car_names = sorted(car_data['Name'].unique().tolist())

except Exception as e:
    st.warning(f"⚠️ Could not load car names or fuel types: {e}")
    car_data = pd.DataFrame()
    car_names = []

# Page Setup
st.set_page_config(page_title="Car Price Predictor", layout="wide")
st.markdown("""
    <style>
        .main {background-color: #F8F9F9;}
        .block-container {padding-top: 2rem;}
        .title {text-align: center; font-size: 40px; color: #2E86C1;}
        .section {background-color: #EBF5FB; padding: 20px; border-radius: 10px; margin-bottom: 20px;}
        .result-box {background-color: #D5F5E3; padding: 20px; border-radius: 10px; text-align: center;}
    </style>
""", unsafe_allow_html=True)

# Sidebar
st.sidebar.title("🔧 Car Price Predictor")
st.sidebar.markdown("Built for realistic second-hand car valuation using ML.")
st.sidebar.markdown("---")
st.sidebar.markdown("📌 Fill in the car details and click **Predict Price** to get an estimate.")

# Title
st.markdown("<h1 class='title'>🚗 Second-Hand Car Price Predictor</h1>", unsafe_allow_html=True)

with st.expander("ℹ️ About this App"):
    st.markdown("""
    This app predicts the price of second-hand cars based on key features like mileage, engine capacity, ownership history, and more.
    It uses a machine learning model trained on real-world data.
    """)

# Input Section
st.markdown(
    "<div class='section'><h3 style='color:black;'>📝 Car Specifications</h3>", unsafe_allow_html=True
)

col1, col2 = st.columns(2)
with col1:
    Name = st.selectbox("🚘 Car Name", options=car_names, placeholder="Select a car name from dataset")
    Transmission = st.selectbox("⚙️ Transmission", ["Manual", "Automatic"])
    Seats = st.number_input("🪑 Seats", min_value=1)
with col2:
    Owner_Type = st.selectbox("👤 Owner Type", ["First", "Second", "Third", "Fourth & Above"])
    Car_Age = st.number_input("📅 Car Age (Years)", min_value=0, key="car_age_input")
    st.session_state["car_age_trigger"] = Car_Age

# Detect fuel type
filtered_row = car_data[car_data['Name_clean'] == Name.strip().lower()]
Fuel_Type = filtered_row['Fuel_Type'].mode()[0] if not filtered_row.empty else "Unknown"
st.markdown(f"### 🔍 Detected Fuel Type: `{Fuel_Type}`")

# Conditional inputs
if Fuel_Type.lower() == "electric":
    st.markdown("### ⚡ Electric Vehicle Inputs")
    st.text_input("Kilometers Driven", value="Not applicable", disabled=True)
    st.text_input("Mileage (kmpl)", value="Not applicable", disabled=True)
    st.text_input("Engine (CC)", value="Not applicable", disabled=True)
    st.text_input("Power (BHP)", value="Not applicable", disabled=True)
    Kilometers_Driven = 0
    Mileage = 0.0
    Engine = 0
    Power = 0
else:
    st.markdown("### 🛠️ Performance Inputs")
    col3, col4 = st.columns(2)
    with col3:
        Kilometers_Driven = st.number_input("📍 Kilometers Driven", min_value=0)
        Mileage = st.number_input("⛽ Mileage (kmpl)", min_value=0.0)
    with col4:
        Engine = st.number_input("🔧 Engine (CC)", min_value=0)
        Power = st.number_input("⚡ Power (BHP)", min_value=0)

st.markdown("</div>", unsafe_allow_html=True)

# Encode categorical features
owner_map = {"First": 1, "Second": 2, "Third": 3, "Fourth & Above": 4}
trans_map = {"Manual": 0, "Automatic": 1}
fuel_map = {"Petrol": 0, "Diesel": 1, "Electric": 2, "CNG": 3, "LPG": 4}

Owner_Type_Encoded = owner_map.get(Owner_Type, 4)
Transmission_Encoded = trans_map.get(Transmission, 0)
Fuel_Type_Encoded = fuel_map.get(Fuel_Type, 0)

# Prediction Logic
def predict_price():
    if Name.strip() == "" or Fuel_Type == "Unknown":
        st.error("❌ Please enter a valid car name from the dataset.")
        return None, None

    # Use lowercase for lookup
    name_encoded = name_map.get(Name.strip().lower(), -1)
    if name_encoded == -1:
        st.error("❌ Car name not recognized. Please select a valid name from the dataset.")
        return None, None

    if Fuel_Type.lower() != "electric":
        if Mileage <= 0 or Engine <= 0 or Power <= 0 or Kilometers_Driven <= 0:
            st.error("❌ For non-electric cars, please enter valid values for Mileage, Engine, Power, and Kilometers Driven.")
            return None, None

    input_data = pd.DataFrame([{
        "Kilometers_Driven": Kilometers_Driven,
        "Mileage": Mileage,
        "Engine": Engine,
        "Power": Power,
        "Seats": Seats,
        "Car_Age": Car_Age,
        "Fuel_Type": Fuel_Type_Encoded,
        "Transmission": Transmission_Encoded,
        "Owner_Type": Owner_Type_Encoded,
        "Name_encoded": name_encoded
    }])

    try:
        input_data = input_data[feature_columns]
        prediction = model_pipeline.predict(input_data)[0]
        return prediction, input_data
    except Exception as e:
        st.error(f"Prediction failed: {e}")
        return None, None

# Trigger Prediction
st.markdown("---")
if st.button("🔍 Predict Price"):
    prediction, input_data = predict_price()
    if prediction is not None:
        price_display = f"₹{prediction / 100000:.2f} Lakh" if prediction > 100000 else f"₹{prediction:,.0f}"
        st.markdown(
            f"<div class='result-box'><h3 style='color:black;'>💰 Estimated Price: {price_display}</h3></div>",
            unsafe_allow_html=True
        )
        st.markdown("### 📋 Input Summary")
        st.dataframe(input_data.style.highlight_max(axis=0))
