# ✈️ Flight Price Prediction & Analysis

A Machine Learning based project that predicts flight ticket prices and provides data-driven travel insights. The system performs data preprocessing, feature engineering, model training using Random Forest, and visualizes price trends to help users make smart booking decisions.

---

## 📌 Features

- Predicts flight ticket prices using Machine Learning  
- Performs complete data cleaning and feature engineering  
- Visualizes airline-wise prices, stop-wise prices, monthly trends, and price distribution  
- Shows feature importance of factors affecting flight prices  
- Suggests the cheapest month to travel  
- Categorizes predicted prices (Very Cheap, Affordable, Expensive)  

---

## 🛠️ Tech Stack

- Python  
- Pandas, NumPy  
- Scikit-learn  
- Matplotlib  
- Machine Learning (Random Forest Regressor)  

---

## 📂 Project Structure

Flight-Price-Prediction/
│

    ├── flight_price_prediction.py

    ├── Data_Train1.xlsx

    ├── README.md

---

## ⚙️ How It Works

1. Loads the dataset from Excel  
2. Cleans data and extracts features such as:
   - Journey Day & Month  
   - Departure & Arrival time  
   - Duration in minutes  
3. Applies One-Hot Encoding for categorical data  
4. Trains a Random Forest Regression model  
5. Evaluates performance using Mean Absolute Error (MAE)  
6. Generates visual dashboards and feature importance graphs  
7. Predicts sample flight prices and categorizes cost level  

---

## ▶️ How To Run

```bash
pip install pandas numpy matplotlib scikit-learn openpyxl
python flight_price_prediction.py
