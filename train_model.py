import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, accuracy_score
import joblib

# Load and Preprocess
df = pd.read_csv('hospital_data.csv')
X = df.drop(columns=['Equipment_ID', 'Equipment_Type', 'resource_failure']) #We are taking the whole table but removing specific columns
y = df['resource_failure'] #This is our target variable. It tells us whether the equipment failed (1) or not (0). The model will learn to predict this based on the other features.

# Split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Train
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# Evaluate
y_pred = model.predict(X_test) #You are giving the model the sensor data it has never seen before
print(f"Accuracy: {accuracy_score(y_test, y_pred):.2f}") #we compare y_pred (the model's guesses) against y_test (the actual truth).S

# Save the model
joblib.dump(model, 'failure_model.pkl')