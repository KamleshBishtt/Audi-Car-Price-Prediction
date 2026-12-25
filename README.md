# 🚗 Audi Car Price Prediction

## 📌 Project Overview
This project uses Machine Learning to predict the estimated market price of used Audi cars based on their specifications and features.

A CatBoost Regressor model is used to generate price predictions through an interactive Streamlit web application.

## 📊 Dataset
- Total Records: 10,668
- Input Features: 8
- Target Variable: Price

### Features
- Model
- Year
- Transmission
- Mileage
- Fuel Type
- Tax
- MPG
- Engine Size

## 🛠️ Technologies Used
- Python
- Pandas & NumPy
- Matplotlib & Seaborn
- Scikit-learn
- CatBoost
- Streamlit
- Joblib
- Jupyter Notebook

## 🤖 Machine Learning Models
The following regression models were trained and evaluated:

- Linear Regression
- Random Forest Regressor
- Extra Trees Regressor
- CatBoost Regressor

CatBoost achieved the best overall performance among the evaluated models.

## 📈 Model Performance

| Metric | CatBoost |
|---|---:|
| R² Score | 96.02% |
| MAE | £1,502.02 |
| RMSE | £2,372.01 |

## 🌟 Key Features
- Exploratory Data Analysis
- Data Preprocessing
- Feature Engineering
- Multiple Model Comparison
- Feature Importance Analysis
- Hyperparameter Tuning
- Interactive Price Prediction Web App

## 🚀 Run the Application

Install the required libraries:

```bash
pip install pandas numpy scikit-learn catboost streamlit joblib
