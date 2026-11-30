from pathlib import Path
import pickle

import pandas as pd
import streamlit as st


APP_DIR = Path(__file__).resolve().parent

with (APP_DIR / "model.pkl").open("rb") as model_file:
    model = pickle.load(model_file)

with (APP_DIR / "preprocessing.pkl").open("rb") as preprocessing_file:
    preprocessing = pickle.load(preprocessing_file)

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
category = st.selectbox("Category", ["Education", "Gaming", "Music", "Entertainment"])
device = st.selectbox("Device", ["Mobile", "Desktop", "Tablet"])
country = st.selectbox("Country", ["USA", "India", "UK", "Canada", "Australia"])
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
st.write(input_data)
st.write(input_data.columns.tolist())
st.write(input_data)

st.write(preprocessing.feature_names_in_)
processed_data = preprocessing.transform(input_data)

predicted_revenue = model.predict(processed_data)[0]

st.success(f"Predicted Ad Revenue: ${predicted_revenue:.2f}")




