[ml_model_readme.md](https://github.com/user-attachments/files/27203900/ml_model_readme.md)
# **🏥 Hospital Resource Predictive Maintenance System**

A Machine Learning-powered dashboard designed to predict equipment failures before they happen. This project uses a **Random Forest Classifier** to analyze sensor data and hospital operational metrics to provide real-time risk assessments.

## **🚀 Overview**

In a healthcare setting, equipment downtime can be life-threatening. This system shifts maintenance from **reactive** (fixing after failure) to **proactive** (preventing failure). The project includes a data generation pipeline, a trained ML model, and an interactive web dashboard.

## **🛠️ Tech Stack**

* **Language:** Python  
* **Machine Learning:** Scikit-Learn (Random Forest)  
* **Data Handling:** Pandas, NumPy  
* **Persistence:** Joblib (Model Serialization)  
* **Dashboard:** Streamlit  
* **Visualization:** Matplotlib, Seaborn

## **📂 Project Structure**

* data\_gen.py: Simulates 1,000+ records of hospital equipment data with realistic failure correlations.  
* train\_model.py: Trains the Random Forest model, achieves **\~86% accuracy**, and saves the "brain" as failure\_model.pkl.  
* test\_model.py: A diagnostic script to verify model performance and calculate feature importance.  
* app.py: The Streamlit dashboard that provides a UI for real-time predictions.

## **📊 How the Model Works**

The model identifies patterns between several input features:

1. **Sensor Data:** Temperature, Vibration levels, Voltage.  
2. **Equipment Info:** Age of the machine, Hours of usage.  
3. **Maintenance:** Days since the last service.  
4. **Context:** Hospital bed occupancy (load on the facility).

## **💻 Installation & Usage**

1. **Install dependencies:**  
   Bash  
   pip install pandas scikit-learn streamlit joblib matplotlib seaborn

2. **Train the model:**  
   Bash  
   python train\_model.py

3. **Launch the Dashboard:**  
   Bash  
   streamlit run app.py

## **📈 Key Features**

* **Real-time Inference:** Use sliders to input "live" sensor data and see instant failure probability.  
* **Feature Importance:** A built-in chart shows which factor (e.g., Vibration vs. Age) is most responsible for the risk level.  
* **Risk Categorization:** Visual alerts (Green/Red) based on a mathematical threshold for safety.

## **📝 Future Improvements**

* Integration with live IoT sensors (MQTT/REST API).  
* Expansion to include Deep Learning (Neural Networks) for time-series sensor data.  
* Multi-class classification to predict *type* of failure (e.g., Electrical vs. Mechanical).

### ---

**Author**

*Developed as a Proof of Concept for AI in Healthcare Resource Management.*
