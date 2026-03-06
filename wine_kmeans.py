import pandas as pd
import matplotlib.pyplot as plt
from sklearn.datasets import load_wine
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
wine = load_wine()
X = pd.DataFrame(wine.data, columns=wine.feature_names)
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
kmeans = KMeans(n_clusters=3, random_state=42)
clusters = kmeans.fit_predict(X_scaled)
pca = PCA(n_components=2)
X_pca = pca.fit_transform(X_scaled)
df = pd.DataFrame(X_pca, columns=["PC1","PC2"])
df["cluster"] = clusters
plt.figure(figsize=(8,6))
for c in range(3):
    plt.scatter(
        df[df["cluster"]==c]["PC1"],
        df[df["cluster"]==c]["PC2"],
        label=f"Cluster {c}"
    )
plt.xlabel("PC1")
plt.ylabel("PC2")
plt.title("Wine Dataset KMeans Clustering")
plt.legend()
plt.show()