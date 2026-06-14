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

  Challenges and Learnings
Challenge 1 – Determining the right number of clusters
The elbow method is subjective. For some datasets, the elbow isn't sharp. I used inertia but should add silhouette score for validation.

Challenge 2 – Scaling matters more than I expected
Initially I forgot to scale features. Income dominated spending score, so clusters were just income buckets. Adding StandardScaler fixed this.

Challenge 3 – Interpreting clusters
K-Means gives labels, not meaning. I had to manually analyze centroids to understand each segment. Domain expertise is required to make clusters actionable.

Challenge 4 – Predicting new customers
K-Means always assigns a cluster, even for outliers. The model has no concept of "distance too large." Outlier detection would be a useful addition.

Limitations
Synthetic dataset only. Real customer data is messier.

Only two features (income and spending). No age, location, or purchase history.

K-Means assumes spherical clusters of similar size.

No ground truth to validate segments.

Static model requires retraining via notebook.

No silhouette score or other evaluation metrics.

Future Improvements
Use real dataset (UCI Mall Customer dataset)

Add more features (age, gender, purchase frequency)

Try DBSCAN or hierarchical clustering

Implement silhouette score for validation

Add outlier detection for new predictions

Create dashboard with segment distribution

Add PCA for high-dimensional visualization

Skills Demonstrated
Unsupervised Learning: K-Means, elbow method, centroid interpretation

Data Preprocessing: StandardScaler, feature scaling

Python: pandas, numpy, scikit-learn, matplotlib

Model Deployment: Streamlit with preprocessing pipeline

Serialization: pickle for model and transformer

Development: Jupyter for exploration, .py for production



