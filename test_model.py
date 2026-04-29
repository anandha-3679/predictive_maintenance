import joblib

# Load the model
model = joblib.load('failure_model.pkl')

# Check the model type
print("Model loaded successfully!")
print(f"Model Type: {type(model)}")

# View which features the model thinks are most important
import pandas as pd
df = pd.read_csv('hospital_data.csv')
features = df.drop(columns=['Equipment_ID', 'Equipment_Type', 'resource_failure']).columns
importances = pd.Series(model.feature_importances_, index=features)
print("\nTop Factors Causing Failure:")
print(importances.sort_values(ascending=False))