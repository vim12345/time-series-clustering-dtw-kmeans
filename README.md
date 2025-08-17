# Time Series Clustering with DTW + KMeans

This project demonstrates **shape-based time series clustering** using **Dynamic Time Warping (DTW)** distance with `tslearn`'s `TimeSeriesKMeans`.

## Features
- Generate synthetic time series from 3 distinct groups (sine, cosine, linear trend)
- Compute DTW-based clusters (K=3)
- Save labels, centroids, and plots
- Simple, modular Python package structure with a single `main.py` entry point

## Project Structure
```
time-series-clustering-dtw-kmeans/
├── README.md
├── LICENSE
├── requirements.txt
├── main.py
├── src/
│   ├── generate_data.py
│   ├── cluster_dtw_kmeans.py
│   └── utils.py
├── data/
│   ├── series.npy            # generated time series (n_series, length, 1)
│   └── labels.csv            # cluster labels after running
├── plots/
│   ├── clusters.png          # all clusters with members
│   └── centroids.png         # learned centroids
└── notebooks/
    └── 01_exploration.ipynb  # optional starter notebook
```

## Quickstart

1. **Create a fresh Python environment** (recommended):
```bash
python -m venv .venv && source .venv/bin/activate  # on Windows: .venv\Scripts\activate
```

2. **Install dependencies**:
```bash
pip install -r requirements.txt
```

3. **Run**:
```bash
python main.py
```

This will:
- generate synthetic data into `data/series.npy`
- run DTW KMeans clustering (k=3)
- write labels to `data/labels.csv`
- save plots into `plots/`

## Notes
- DTW allows alignment-insensitive similarity, which is helpful when similar patterns are phase-shifted.
- We use `TimeSeriesKMeans(metric="dtw")` from `tslearn` which internally handles DTW distances efficiently.
- For larger datasets, consider using `softdtw` metric for differentiability, or sub-sequence DTW (SBD/Euclidean on features) for speed.
