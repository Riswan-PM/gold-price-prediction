import joblib
import streamlit as st
import requests
def get_actual_gold_price():
    url = "https://api.dharun.dev/v1/bullion"

    response = requests.get(url, timeout=10)
    response.raise_for_status()

    data = response.json()

    for rate in data["data"]["rates"]:
        if rate["metal"] == "gold" and rate["karat"] == "24K":
            return rate["rupees"]

    return None

# Load the trained gold price model
model = joblib.load("gold_price_model.pkl")

print("Gold Price Model Loaded Successfully!")

# Display the features expected by the model
print("Model Input Features:")
print(model.feature_names_in_)
import pandas as pd

# Load historical gold price dataset
gold = pd.read_csv("bhavflow-daily-rates.csv")

# Convert date column into datetime format
gold['date'] = pd.to_datetime(gold['date'])

# Sort data by date
gold = gold.sort_values(by='date')

print("\nHistorical Gold Price Data:")
print(gold.tail())

print("\nTotal Records:", len(gold))

print("\nLatest Gold Price:")
print(gold.iloc[-1])

# Get historical 24K gold prices
prices = gold['gold24_inr_per_10g']

# Calculate the next date
next_date = gold['date'].iloc[-1] + pd.Timedelta(days=1)

# Prepare input features for the next prediction
new_data = pd.DataFrame([{
    'year': next_date.year,
    'month': next_date.month,
    'day': next_date.day,
    'price_1_day_ago': prices.iloc[-1],
    'price_7_days_ago': prices.iloc[-7],
    'price_30_days_ago': prices.iloc[-30],
    'moving_avg_7': prices.tail(7).mean(),
    'moving_avg_30': prices.tail(30).mean()
}])

# Predict the next gold price
prediction = model.predict(new_data)

print("\nNext Date:", next_date.date())
print("Predicted Gold Price: ₹", round(prediction[0], 2))

def predict_future(days):

    future_prices = []
    historical_prices = list(gold['gold24_inr_per_10g'])

    last_date = gold['date'].iloc[-1]

    for i in range(days):

        next_date = last_date + pd.Timedelta(days=i + 1)

        new_data = pd.DataFrame([{
            'year': next_date.year,
            'month': next_date.month,
            'day': next_date.day,
            'price_1_day_ago': historical_prices[-1],
            'price_7_days_ago': historical_prices[-7],
            'price_30_days_ago': historical_prices[-30],
            'moving_avg_7': sum(historical_prices[-7:]) / 7,
            'moving_avg_30': sum(historical_prices[-30:]) / 30
        }])

        predicted_price = model.predict(new_data)[0]

        historical_prices.append(predicted_price)

        future_prices.append({
            'date': next_date,
            'predicted_price': predicted_price
        })

    return pd.DataFrame(future_prices)

# Predict the next 7 days
future_result = predict_future(7)

print("\nFuture Gold Price Predictions:")
print(future_result)
st.set_page_config(
    page_title="Gold Price Predictor",
    page_icon="🪙",
    layout="centered"
)

st.title("🪙 Gold Price Predictor")

st.write(
    "Predict future Indian 24K gold prices "
    "using Machine Learning."
)

st.caption("Gold price is displayed in INR per 10 grams.")

latest_date = gold['date'].max().date()

selected_date = st.date_input(
    "Select a future date",
    value=latest_date + pd.Timedelta(days=7),
    min_value=latest_date + pd.Timedelta(days=1)
)

if st.button("Predict Gold Price"):

    days = (selected_date - latest_date).days

    future_result = predict_future(days)

    predicted_price = future_result.iloc[-1]['predicted_price']

    st.success("Prediction Completed!")

    actual_price = get_actual_gold_price()

    col1, col2 = st.columns(2)

    with col1:
      st.metric(
        label="Latest Actual Gold Price (24K)",
        value=f"₹ {actual_price:,.2f}"
    )

    with col2:
      st.metric(
        label="Predicted Gold Price (24K)",
        value=f"₹ {predicted_price:,.2f}"
    )
    

    st.write("Selected Date:", selected_date)  
    st.subheader("Future Gold Price Trend")

    chart_data = future_result.set_index('date')

    st.line_chart(chart_data['predicted_price'])



 