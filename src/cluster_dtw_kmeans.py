from __future__ import annotations
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from tslearn.clustering import TimeSeriesKMeans

def run_clustering(series: np.ndarray, k: int = 3, max_iter: int = 10, seed: int = 42):
    model = TimeSeriesKMeans(n_clusters=k, metric="dtw", max_iter=max_iter, random_state=seed)
    labels = model.fit_predict(series)
    centroids = model.cluster_centers_
    return labels, centroids

def plot_clusters(series: np.ndarray, labels: np.ndarray, out_path: Path):
    k = len(np.unique(labels))
    plt.figure(figsize=(12, 4))
    for cluster in range(k):
        plt.subplot(1, k, cluster + 1)
        for s in series[labels == cluster]:
            plt.plot(s.ravel(), alpha=0.5)
        plt.title(f"Cluster {cluster+1}")
        plt.grid(True)
    plt.suptitle("Time Series Clustering using DTW + KMeans")
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()

def plot_centroids(centroids: np.ndarray, out_path: Path):
    plt.figure(figsize=(6, 4))
    for c in centroids:
        plt.plot(c.ravel(), linewidth=2)
    plt.title("Cluster Centroids (DTW-KMeans)")
    plt.grid(True)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()

def save_labels(labels, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"label": labels}).to_csv(path, index=False)
