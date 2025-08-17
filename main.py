from pathlib import Path
import numpy as np

from src.generate_data import generate_synthetic, save_series
from src.cluster_dtw_kmeans import run_clustering, plot_clusters, plot_centroids, save_labels

DATA_SERIES = Path("data/series.npy")
LABELS_CSV = Path("data/labels.csv")
PLOT_CLUSTERS = Path("plots/clusters.png")
PLOT_CENTROIDS = Path("plots/centroids.png")

def main():
    # 1) Generate synthetic series
    series = generate_synthetic(n_series=60, length=50, noise=0.1, seed=0)
    save_series(series, DATA_SERIES)

    # 2) Cluster with DTW
    labels, centroids = run_clustering(series, k=3, max_iter=10, seed=42)
    save_labels(labels, LABELS_CSV)

    # 3) Plots
    plot_clusters(series, labels, PLOT_CLUSTERS)
    plot_centroids(centroids, PLOT_CENTROIDS)

    print("Saved:")
    print(f"- {DATA_SERIES}")
    print(f"- {LABELS_CSV}")
    print(f"- {PLOT_CLUSTERS}")
    print(f"- {PLOT_CENTROIDS}")

if __name__ == "__main__":
    main()
