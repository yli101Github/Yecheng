import numpy as np
import pandas as pd
def k_means(data, k, max_iters=100):
    # initialize centroids
    np.random.seed(0)
    indices = np.random.choice(len(data), k, replace=False)
    centroids = data[indices]

    for i in range(max_iters):
        # assign each point to nearest centroid
        distances = np.linalg.norm(data[:, None] - centroids[None, :], axis=2)
        cluster_labels = np.argmin(distances, axis=1)

        # compute new centroids (mean value)
        new_centroids = np.array([
            data[cluster_labels == j].mean(axis=0) for j in range(k)])

        # convergence check
        if np.allclose(new_centroids, centroids):
            break

        centroids = new_centroids

    return centroids, cluster_labels

df = pd.read_csv("letter-recognition.data", header=None)
# Drop the first column （not a feature)
data = df.iloc[:, 1:].values
k = 25   
centroids, cluster_labels = k_means(data, k)