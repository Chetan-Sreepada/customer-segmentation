# Customer Segmentation using K-Means Clustering

Unsupervised learning project that groups customers based on purchasing behavior and demographics. The model uses K-Means clustering and is deployed as an interactive Streamlit app for predicting segments for new customers.

## Overview

Businesses need to understand their customer base to target marketing effectively. This project solves that by clustering customers into distinct groups using annual income and spending score data. Unlike classification, clustering discovers natural groupings without labeled examples.

Users can input customer data (income, spending score) and receive a segment assignment, or visualize the entire customer base's cluster distribution.

## Features

- K-Means clustering on customer income and spending data
- Data preprocessing with StandardScaler
- Cluster prediction for individual new customers
- Interactive visualization of cluster boundaries
- Pre-trained model and scaler serialized with pickle
- Jupyter notebook containing EDA, elbow method, and model training

## Tech Stack

### Frontend / Interface
- Streamlit

### Machine Learning
- scikit-learn (KMeans, StandardScaler)
- pandas
- numpy

### Visualization
- matplotlib

### Development
- Python 3.x
- Jupyter Notebook

## System Architecture

New Customer Data (Income, Spending Score)
↓
Streamlit UI (customer.py)
↓
Load StandardScaler (scaler.sav) → Transform Input
↓
Load K-Means Model (customer.sav) → Predict Cluster
↓
Display Segment Assignment + Visualization

## Dataset and Data Processing

**Dataset source:** Synthetic customer data generated within `customer-kmeans.ipynb`. Based on typical mall customer segmentation datasets.

**Features used:**
- Annual Income (normalized range)
- Spending Score (1-100 scale)

**Data generation:**
- Created using numpy random sampling
- Designed with four natural groupings (clusters)
- Approximately 200 customer records

**Processing steps:**
1. Feature extraction (income, spending_score)
2. Standardization using `StandardScaler` (zero mean, unit variance)
3. No missing value handling (synthetic data has no missing values)

**Why scaling:** K-Means relies on Euclidean distance. Without scaling, income (larger range) would dominate spending score (smaller range).

## Methodology

**Algorithm:** K-Means Clustering from scikit-learn.

**Why K-Means:**
- Simple, interpretable, and efficient for numerical features
- Works well for spherical clusters
- Easy to deploy and predict on new points

**Model selection:**
- Elbow method used in notebook to determine optimal K
- Inertia (within-cluster sum of squares) plotted for K=1 to 10
- Elbow point identified at K=4

**Training setup:**
- Number of clusters: 4
- Random state: 42 (for reproducibility)
- Max iterations: 300
- Initialization: k-means++ (smarter centroid seeding)

## Results

*Note: Results are from notebook execution.*

**Optimal clusters:** 4 (determined via elbow method)

**Cluster characteristics (interpreted from centroids):**
- Cluster 0: Low income, low spending
- Cluster 1: High income, high spending
- Cluster 2: Medium income, medium spending
- Cluster 3: High income, low spending

 
