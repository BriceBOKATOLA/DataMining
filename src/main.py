# ==========================================================
# FULL TD – RETAIL DATA MINING
# Segmentation Clients + Clustering Produits
# ==========================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import re

from datetime import timedelta

# Sklearn
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans, DBSCAN
from sklearn.metrics import silhouette_score
from sklearn.feature_extraction.text import TfidfVectorizer

# Deep Learning
import tensorflow as tf
from tensorflow.keras import layers

# ==========================================================
# 1. LOAD DATA
# ==========================================================

df = pd.read_excel("../data/Online Retail.xlsx")

print("Initial shape:", df.shape)

# ==========================================================
# 2. DATA CLEANING
# ==========================================================

df = df.dropna(subset=["CustomerID"])
df = df[~df["InvoiceNo"].astype(str).str.startswith("C")]
df = df[df["UnitPrice"] > 0]
df = df[df["Quantity"] > 0]

df["Revenue"] = df["Quantity"] * df["UnitPrice"]

print("Cleaned shape:", df.shape)

# ==========================================================
# 3. RFM CALCULATION
# ==========================================================

snapshot_date = df["InvoiceDate"].max() + timedelta(days=1)

rfm = df.groupby("CustomerID").agg({
    "InvoiceDate": lambda x: (snapshot_date - x.max()).days,
    "InvoiceNo": "nunique",
    "Revenue": "sum"
})

rfm.columns = ["Recency", "Frequency", "Monetary"]

print("\nRFM Head:\n", rfm.head())

# ==========================================================
# 4. DISTRIBUTION ANALYSIS
# ==========================================================

print("\nSkewness:")
print(rfm.skew())

sns.histplot(rfm["Monetary"], bins=50)
plt.title("Monetary Distribution (Raw)")
plt.show()

# Log transformation
rfm_log = np.log1p(rfm)

sns.histplot(rfm_log["Monetary"], bins=50)
plt.title("Monetary Distribution (Log Transformed)")
plt.show()

# ==========================================================
# 5. STANDARDIZATION
# ==========================================================

scaler = StandardScaler()
rfm_scaled = scaler.fit_transform(rfm_log)

# ==========================================================
# 6. PCA
# ==========================================================

pca = PCA()
rfm_pca = pca.fit_transform(rfm_scaled)

# Scree Plot
plt.plot(np.cumsum(pca.explained_variance_ratio_))
plt.xlabel("Number of Components")
plt.ylabel("Cumulative Explained Variance")
plt.title("Scree Plot")
plt.show()

# Use 2 components
pca_2 = PCA(n_components=2)
rfm_2d = pca_2.fit_transform(rfm_scaled)

# ==========================================================
# 7. K-MEANS
# ==========================================================

wcss = []

for k in range(1, 11):
    model = KMeans(n_clusters=k, random_state=42)
    model.fit(rfm_scaled)
    wcss.append(model.inertia_)

plt.plot(range(1, 11), wcss)
plt.title("Elbow Method")
plt.xlabel("K")
plt.ylabel("WCSS")
plt.show()

# Final K = 4
kmeans = KMeans(n_clusters=4, random_state=42)
rfm["Cluster"] = kmeans.fit_predict(rfm_scaled)

score = silhouette_score(rfm_scaled, rfm["Cluster"])
print("\nSilhouette Score:", score)

# Visualization PCA clusters
plt.scatter(rfm_2d[:, 0], rfm_2d[:, 1], c=rfm["Cluster"], cmap="viridis")
plt.title("Customer Clusters (PCA 2D)")
plt.show()

# ==========================================================
# 8. DBSCAN
# ==========================================================

db = DBSCAN(eps=0.5, min_samples=5)
rfm["DBSCAN_Cluster"] = db.fit_predict(rfm_scaled)

print("\nDBSCAN clusters:", rfm["DBSCAN_Cluster"].unique())

# ==========================================================
# 9. RADAR CHART PERSONAS
# ==========================================================

cluster_means = rfm.groupby("Cluster").mean()

labels = ["Recency", "Frequency", "Monetary"]
num_vars = len(labels)

angles = np.linspace(0, 2 * np.pi, num_vars, endpoint=False).tolist()
angles += angles[:1]

for i in cluster_means.index:
    values = cluster_means.loc[i].values.flatten().tolist()
    values += values[:1]
    
    fig, ax = plt.subplots(figsize=(6, 6), subplot_kw=dict(polar=True))
    ax.plot(angles, values)
    ax.fill(angles, values, alpha=0.25)
    ax.set_thetagrids(np.degrees(angles[:-1]), labels)
    plt.title(f"Cluster {i} Profile")
    plt.show()

# ==========================================================
# PART 2 – PRODUCT CLUSTERING
# ==========================================================

products = df[["StockCode", "Description"]].drop_duplicates()

def clean_text(text):
    text = str(text).lower()
    text = re.sub(r'[^a-zA-Z ]', '', text)
    return text

products["CleanDescription"] = products["Description"].apply(clean_text)

# TF-IDF
vectorizer = TfidfVectorizer(stop_words="english", max_features=500)
tfidf_matrix = vectorizer.fit_transform(products["CleanDescription"])

# ==========================================================
# AUTOENCODER
# ==========================================================

input_dim = tfidf_matrix.shape[1]

input_layer = layers.Input(shape=(input_dim,))
encoded = layers.Dense(128, activation="relu")(input_layer)
encoded = layers.Dense(64, activation="relu")(encoded)
latent = layers.Dense(32, activation="relu")(encoded)

decoded = layers.Dense(64, activation="relu")(latent)
decoded = layers.Dense(128, activation="relu")(decoded)
output = layers.Dense(input_dim, activation="sigmoid")(decoded)

autoencoder = tf.keras.Model(input_layer, output)
autoencoder.compile(optimizer="adam", loss="mse")

autoencoder.fit(
    tfidf_matrix.toarray(),
    tfidf_matrix.toarray(),
    epochs=20,
    batch_size=256
)

encoder = tf.keras.Model(input_layer, latent)
latent_vectors = encoder.predict(tfidf_matrix.toarray())

# ==========================================================
# PRODUCT CLUSTERING
# ==========================================================

kmeans_products = KMeans(n_clusters=5, random_state=42)
products["Cluster"] = kmeans_products.fit_predict(latent_vectors)

# PCA Visualization
pca_prod = PCA(n_components=2)
prod_2d = pca_prod.fit_transform(latent_vectors)

plt.scatter(prod_2d[:, 0], prod_2d[:, 1], c=products["Cluster"], cmap="viridis")
plt.title("Product Clusters (Latent Space)")
plt.show()

print("\nTD Completed Successfully.")
