
import streamlit as st
import pandas as pd
import pickle

# Load preprocessing
with open("preprocessing.pkl", "rb") as file:
    preprocessing = pickle.load(file)

# Load model
with open("best_model.pkl", "rb") as file:
    
    model = pickle.load(file)

st.title("YouTube Ad Revenue Prediction")


st.set_page_config(page_title="Content Monetization Modeler", page_icon="📊")
st.title("Content Monetization Modeler")
st.write("Predict YouTube ad revenue from video performance metrics.")

video_id = st.text_input("Video ID")
views = st.number_input("Views", min_value=0, step=1)
likes = st.number_input("Likes", min_value=0, step=1)
comments = st.number_input("Comments", min_value=0, step=1)
watch_time_minutes = st.number_input("Watch Time Minutes", min_value=0.0)
video_length_minutes = st.number_input("Video Length Minutes", min_value=0.0)
subscribers = st.number_input("Subscribers", min_value=0, step=1)
category = st.selectbox("Category", ["Entertainment", "Gaming", "Education", "Music", "Tech","Lifestyle"])
device = st.selectbox("Device", ["Mobile", "Desktop", "Tablet"])
country = st.selectbox("Country", ["IN", "CA", "UK", "US", "DE", "AU"])
date = st.date_input("Upload Date")


if st.button("Predict Revenue"):
    input_data = pd.DataFrame({
        "video_id": [video_id],
        "date": [str(date)],
        "views": [views],
        "likes": [likes],
        "comments": [comments],
        "watch_time_minutes": [watch_time_minutes],
        "video_length_minutes": [video_length_minutes],
        "subscribers": [subscribers],
        "category": [category],
        "device": [device],
        "country": [country],
    })

input_data["like_rate"] = input_data["likes"] / (input_data["views"] + 1)

input_data["comment_rate"] = input_data["comments"] / (input_data["views"] + 1)

input_data["engagement_rate"] = (input_data["likes"] + input_data["comments"]) / (input_data["views"] + 1)

input_data["revenue_per_view"] = 0
input_data["revenue_per_minute"] = 0

input_data["likes_per_subscriber"] = input_data["likes"] / (input_data["subscribers"] + 1)

input_data["comments_per_subscriber"] = input_data["comments"] / (input_data["subscribers"] + 1)

input_data["views_per_subscriber"] = input_data["views"] / (input_data["subscribers"] + 1)

input_data["date"] = pd.to_datetime(input_data["date"])

input_data["years"] = input_data["date"].dt.year
input_data["month"] = input_data["date"].dt.month
input_data["day"] = input_data["date"].dt.day
input_data["hour"] = input_data["date"].dt.hour
input_data["dayofweek"] = input_data["date"].dt.dayofweek

input_data = input_data.drop("date", axis=1)

try:
        input_encoded = preprocessing.transform(input_data)

        predicted_revenue = model.predict(input_encoded)[0]
        
        st.write("Raw Prediction:", predicted_revenue)
        predicted_revenue = max(0, predicted_revenue)

        #st.success( f"Predicted Ad Revenue: ${predicted_revenue:,.2f}")
        st.success(f"Predicted Ad Revenue: ₹{predicted_revenue:.2f}")

except Exception as e:
        st.error(f"Error: {e}")
