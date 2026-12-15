# gold-price-prediction
Gold price prediction using Python and Machine Learning


## Project Overview
This project focuses on analyzing and predicting Indian 24K gold prices using Python and Machine Learning.

The dataset contains historical gold prices in Indian Rupees per 10 grams.

## Objectives
- Analyze historical gold price trends.
- Perform Exploratory Data Analysis (EDA).
- Create features using historical gold prices.
- Experiment with regression models.
- Evaluate model performance.

## Technologies Used
- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Google Colab

## Machine Learning Models
- Linear Regression
- Random Forest Regression
- Baseline Forecasting

## Feature Engineering
- Previous price (Lag 1)
- Previous 7 observations (Lag 7)
- Previous 30 observations (Lag 30)
- 7-observation Moving Average
- 30-observation Moving Average

## Model Evaluation
Models were evaluated using:
- Mean Absolute Error (MAE)
- R² Score

The baseline forecasting approach performed better than the tested machine learning models on the test dataset.

## Project Status
Completed initial analysis, feature engineering, model experimentation, and evaluation.
