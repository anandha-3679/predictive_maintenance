import pandas as pd
import numpy as np
from datetime import datetime, timedelta

def generate_hospital_data(n_rows=1000):
    np.random.seed(42)  
    ##With a seed (42): By setting the seed to a fixed number (like 42), you "lock" the random number generator. Every time you (or I) run this code, we will get the exact same 1,000 rows of data.
    
    data = {
        'Equipment_ID': [f'EQ_{i:04d}' for i in range(n_rows)],
        'Equipment_Type': np.random.choice(['MRI Scan', 'Ventilator', 'Infusion Pump', 'Dialysis Machine'], n_rows),
        'Equipment_Age': np.random.randint(1, 15, n_rows),
        'Temperature_Readings': np.random.uniform(30, 80, n_rows),
        'Pressure_Load_Readings': np.random.uniform(10, 100, n_rows),
        'Usage_Hours_Per_Day': np.random.randint(4, 24, n_rows),
        'Vibration_Torque_Level': np.random.uniform(0, 5, n_rows),
        'Days_Since_Last_Service': np.random.randint(0, 365, n_rows),
        'Tool_Wear_Level': np.random.uniform(0, 10, n_rows),
        'Bed_Occupancy_Rate': np.random.uniform(0.5, 1.0, n_rows),
    }
    
    df = pd.DataFrame(data)
    
    # Logic for Target Variable: Failure (1) or No Failure (0)
    # Failure is more likely if age is high, vibration is high, or service is overdue
    failure_prob = (df['Equipment_Age'] * 0.05 + #Every year the machine gets older, the risk increases by 5%.
                    df['Vibration_Torque_Level'] * 0.1 + #Higher vibration is dangerous. For every unit of vibration increase, the risk goes up by 10%.
                    df['Days_Since_Last_Service'] * 0.001) #A small daily increase in risk. If a machine hasn't been serviced in 300 days, the risk increases by 0.3 (30%).
    df['resource_failure'] = (failure_prob + np.random.normal(0, 0.1, n_rows) > 0.8).astype(int)
    #This adds a tiny bit of "random noise" (luck or bad luck) to the risk score. This prevents the data from being "too perfect," making it more realistic for the model to train on.

    return df

df = generate_hospital_data()
df.to_csv('hospital_data.csv', index=False)
print("Dataset created successfully!")