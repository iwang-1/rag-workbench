#!/usr/bin/env python
# coding: utf-8

import time

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from sklearn.datasets import load_digits
from sklearn.ensemble import RandomForestClassifier

# Page Configuration
st.set_page_config(page_title="Awesome Streamlit App", page_icon="🚀")

# Title
st.title("Explore Streamlit Features")

# Sidebar
st.sidebar.header("Settings")
color = st.sidebar.color_picker("Pick a color", "#00f")
selected_option = st.sidebar.radio("Select Option", ["Option 1", "Option 2", "Option 3"])

# Widgets
st.markdown("### Interactive Widgets")
user_input = st.text_input("Enter something:")
st.write(f"You entered: {user_input}")

# Interactive widgets
age = st.slider("Select Age", 0, 100, 25)
if st.button("Submit"):
    st.write(f"Selected Age: {age}")

st.markdown("### Plotting and Visualization")

data = pd.DataFrame({"X": [1, 2, 3], "Y": [10, 5, 8]})
st.line_chart(data)

# Interactive Plot
fig, ax = plt.subplots()
data = np.random.randn(10, 2)
ax.scatter(data[:, 0], data[:, 1])
st.pyplot(fig)

# Interactive Plotly Chart
df_plotly = px.data.iris()
fig_plotly = px.scatter(df_plotly, x="sepal_width", y="sepal_length", color="species")
st.plotly_chart(fig_plotly)

# Map Integration
st.markdown("### Interactive Maps")
st.map(pd.DataFrame({
    'latitude': [40.7128],
    'longitude': [-74.0060],
    'name': ['New York']
}))

# Custom Layout
st.markdown("### Custom layout")
col1, col2 = st.columns(2)
col1.button("Click me in Column 1")

# Session State
st.markdown("### Session State")
if "count" not in st.session_state:
    st.session_state.count = 0

st.write(f"Session State Count: {st.session_state.count}")
if st.button("Increment Count"):
    st.session_state.count += 1


# Function to simulate a process
st.markdown("### Progress bar")
def simulate_process():
    progress_bar = st.progress(0)  # Initialize progress bar
    progress_text = st.empty()  # Create an empty slot for dynamic text

    for i in range(100):
        time.sleep(0.1)  # Simulate some processing time
        progress_bar.progress(i + 1)
        progress_text.text(f"Progress: {i + 1}%")  # Display percentage in a single line

    st.success("Process completed successfully!")

# Button to start the process
if st.button("Start Process"):
    st.write("Processing... Please wait.")
    simulate_process()

# Create a form
st.markdown("### User input form ")
with st.form("user_input_form"):
    username = st.text_input("Enter your username:")
    password = st.text_input("Enter your password:", type="password")
    submit_button = st.form_submit_button("Submit")

# Validate inputs
if submit_button and username != "" and password != "":
    st.success(f"Welcome, {username}!")
else:
    st.warning("Please fill in both username and password.")

# Create a custom component using HTML
st.markdown("""
    <div style="background-color: #f8d7da; padding: 10px; border-radius: 5px;">
        <p style="color: #721c24; font-weight: bold;">This is a custom component!</p>
        <p style="color: #721c24;">You can customize it with HTML and CSS.</p>
    </div>
""", unsafe_allow_html=True)

# User Feedback
st.markdown("### User Feedback")
user_feedback = st.text_area("Provide feedback:")
if st.button("Submit Feedback"):
    st.success("Feedback submitted successfully!")

# Embed a YouTube video
st.markdown("### Embed a YouTube video")
st.video("https://www.youtube.com/watch?v=UIZAiXYceBI")

# Input box for Latex
latex_input = st.text_area("Enter Latex Equation", height=100)

# Render and display Latex equation
if st.button("Render Latex"):
    st.latex(latex_input)

# Sidebar for username input
username = st.sidebar.text_input("Enter your username", "Guest")

# Main chat area
st.subheader("Chat Room")

# Create a placeholder for messages
messages_placeholder = st.empty()

# Input box for typing messages
message_input = st.text_input("Type your message here", key="message_input")

# Button to send messages
if st.button("Send"):
    # Append the new message to the placeholder
    messages_placeholder.text(f"{username}: {message_input}")

# Function to simulate real-time updates
def simulate_realtime_chat():
    while True:
        time.sleep(1)
        st.experimental_rerun()

# Start a background thread for real-time updates
if st.checkbox("Enable Real-time Updates"):
    simulate_realtime_chat()

# Load MNIST dataset
digits = load_digits()

# Streamlit app layout
st.title("MNIST Digit Recognition App")

# Sidebar for user input
st.sidebar.title("ML Model Configuration")

# Prepare data
X, y = digits.data, digits.target

# Train the ML model
model = RandomForestClassifier()
model.fit(X, y)

# User input for prediction
st.sidebar.subheader("Select Digit Image for Prediction")
selected_digit_index = st.sidebar.slider("Select Digit", 0, 9, 0)  # Use slider for digit selection

# Normalize the selected digit for display
selected_digit = digits.images[selected_digit_index] / 16.0
st.image(selected_digit, caption=f"Selected Digit (Label: {int(digits.target[selected_digit_index])})", width=64, use_column_width=False, clamp=True)

# Flatten the selected digit for prediction
user_input = digits.data[selected_digit_index].reshape(1, -1)

# Make prediction for user input
if st.sidebar.button("Predict"):
    prediction = model.predict(user_input)
    st.sidebar.write(f"Prediction: {int(prediction[0])}")

# Display digits as individual images in two rows and five columns
st.subheader("MNIST Digit Samples (Small Images - Two Rows, Five Columns)")
small_images = digits.images[:10] / 16.0  # Display the first 10 digits
rows = st.columns(5)
for i in range(10):
    with rows[i % 5]:
        st.image(small_images[i], caption=f"Digit {i}", width=64, use_column_width=False, clamp=True)
