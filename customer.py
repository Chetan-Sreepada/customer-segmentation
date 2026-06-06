import streamlit as st
import pickle
import numpy as np

# Load model and scaler
kmeans = pickle.load(open('customer.sav', 'rb'))
scaler = pickle.load(open('scaler.sav', 'rb'))

st.title("Customer Segmentation using K-Means")

st.write("Enter customer details below:")

# Example inputs (change based on your dataset features)
income = st.number_input("Annual Income")
spending = st.number_input("Spending Score")


# Predict button
if st.button("Predict Cluster"):
    input_data = np.array([[income, spending]])
    
    # scale input
    scaled_data = scaler.transform(input_data)
    
    # predict cluster
    cluster = kmeans.predict(scaled_data)[0]
    
    st.success(f"Customer belongs to Cluster: {cluster}")