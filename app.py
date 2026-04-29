import streamlit as st
import pandas as pd
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

# Set page config
st.set_page_config(page_title="Med-Equip Predict", layout="wide")

# Load model and data
@st.cache_resource
def load_assets():
    model = joblib.load('failure_model.pkl')
    df = pd.read_csv('hospital_data.csv')
    return model, df

model, df = load_assets()

# Sidebar for Inputs
st.sidebar.header("🔧 Live Sensor Data")
def user_input_features():
    age = st.sidebar.slider("Equipment Age", 1, 15, 5)
    temp = st.sidebar.slider("Temperature", 30.0, 80.0, 50.0)
    pressure = st.sidebar.slider("Pressure Load", 10.0, 100.0, 45.0)
    usage = st.sidebar.slider("Hours/Day", 4, 24, 12)
    vibration = st.sidebar.slider("Vibration Level", 0.0, 5.0, 2.0)
    service = st.sidebar.slider("Days Since Service", 0, 365, 50)
    wear = st.sidebar.slider("Tool Wear", 0.0, 10.0, 2.0)
    bed = st.sidebar.slider("Bed Occupancy", 0.5, 1.0, 0.8)
    
    data = {
        'Equipment_Age': age,
        'Temperature_Readings': temp,
        'Pressure_Load_Readings': pressure,
        'Usage_Hours_Per_Day': usage,
        'Vibration_Torque_Level': vibration,
        'Days_Since_Last_Service': service,
        'Tool_Wear_Level': wear,
        'Bed_Occupancy_Rate': bed
    }
    return pd.DataFrame(data, index=[0])

input_df = user_input_features()

# Main UI
st.title("🏥 Hospital Resource Failure Dashboard")

col1, col2 = st.columns([1, 1])

with col1:
    st.subheader("Model Prediction")
    prediction = model.predict(input_df)
    probability = model.predict_proba(input_df)[0][1]
    
    if prediction[0] == 1:
        st.error(f"🚨 FAILURE RISK DETECTED: {probability:.1%}")
    else:
        st.success(f"✅ SYSTEM HEALTHY: {probability:.1%}")
        
    st.write("Current Input Parameters:")
    st.dataframe(input_df)

with col2:
    st.subheader("Model Insights (Matplotlib)")
    
    # Feature Importance Visualization
    features = input_df.columns
    importances = model.feature_importances_
    indices = np.argsort(importances)

    fig, ax = plt.subplots()
    ax.barh(range(len(indices)), importances[indices], color='skyblue', align='center')
    ax.set_yticks(range(len(indices)))
    ax.set_yticklabels([features[i] for i in indices])
    ax.set_xlabel('Relative Importance')
    ax.set_title('What the Model Looks For')
    
    st.pyplot(fig)

st.divider()

# Historical Data View
st.subheader("📋 Historical Dataset Overview")
st.write("This is the data the model learned from:")
st.dataframe(df.head(10))

# Histogram of failure distribution
fig2, ax2 = plt.subplots(figsize=(10, 4))
sns.histplot(data=df, x='Equipment_Age', hue='resource_failure', kde=True, ax=ax2)
ax2.set_title("Failure Risk by Equipment Age")
st.pyplot(fig2)