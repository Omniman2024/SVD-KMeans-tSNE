# Unsupervised Learning: SVD, K-means Clustering & t-SNE

A collection of three self-contained Jupyter Notebooks exploring core unsupervised learning techniques—**Singular Value Decomposition (SVD)**, **K-means Clustering**, and **t-Distributed Stochastic Neighbor Embedding (t-SNE)**—adapted from **McClarren's *Machine Learning for Engineers* (Chapter 4)**.

Each notebook isolates one algorithm on its corresponding textbook benchmark: noisy time-series denoising (**Problem 4.1**), 2D Gaussian cluster discovery and model selection (**Section 4.3.1**), and high-dimensional image manifold visualization on Fashion-MNIST (**Section 4.4.2**).

---

## Algorithms & Methodology

### 1. Singular Value Decomposition (`svd_time_series.ipynb`)
Factors a data matrix $X \in \mathbb{R}^{I \times J}$ into orthogonal modes ordered by singular value strength:

$$X = U S V^T, \qquad X_\ell = U_\ell S_\ell V_\ell^T$$

* **Dataset:** 100 noisy time series over $t \in [0, 1]$ ($\Delta t = 0.05$, 21 points $\rightarrow 100 \times 21$ matrix) generated from $`y(t) = w_1\sin(2\pi t) + w_2\cos(2\pi t) + \epsilon_t`$ with $w_1, w_2 \sim \mathcal{U}(0, 1)$ and $\epsilon_t \sim \mathcal{N}(0, 0.05^2)$.
* **Variation Metric (Eq. 4.3):** Evaluates the cumulative singular value fraction $`m_\ell = \frac{\sum_{n=1}^\ell s_n}{\sum_{n=1}^r s_n}`$ alongside low-rank reconstruction RMSE against both noisy observations $X$ and the hidden ground truth $X_{\text{clean}}$.

### 2. K-means Clustering (`k_means_clustering.ipynb`)
Partitions $I$ observations into $K$ clusters $S_1, \dots, S_K$ by minimizing within-cluster squared distance to centroids $\mu_k$ (Eq. 4.8):

$$L = \sum_{k=1}^{K} \sum_{\mathbf{x}_i \in S_k} \Vert{}\mathbf{x}_i - \boldsymbol{\mu}_k\Vert{}^2$$

* **Datasets:** Two 152-point 2D Gaussian datasets (51, 49, and 52 samples) centered at $(1.0, 0.0)$, $(1.75, 2.0)$, and $(4.0, 0.5)$ with $\sigma = 0.6$ (separated) and $\sigma = 0.75$ (overlapping).
* **Model Selection:** Compares $K \in \{2, 3, 5\}$ and sweeps $K = 1 \dots 20$ using the parsimony heuristic $L \cdot K$ to locate the optimal cluster count.

### 3. SVD + t-SNE (`tsne_fashion_mnist.ipynb`)
Maps high-dimensional data into 2D by minimizing the Kullback–Leibler (KL) divergence between high-dimensional Gaussian neighbor probabilities $p_{ij}$ and low-dimensional Student-$t$ (Cauchy) probabilities $q_{ij}$ (Eq. 4.15):

$$L_{\text{KL}} = \sum_{i} \sum_{j} p_{ij} \log \frac{p_{ij}}{q_{ij}}$$

* **Dataset:** 6,000 randomly sampled $28 \times 28$ grayscale Fashion-MNIST images ($6000 \times 784$, normalized to $[0, 1]$) across 10 clothing classes, loaded via `scikit-learn`.
* **Pipeline:** Mean-centers the pixels, pre-reduces from $784 \to 200$ dimensions via SVD ($U_{200}S_{200}$), and embeds into 2D using t-SNE.

---

## Repository Structure

```text
svd-kmeans-tsne/
├── svd_time_series.ipynb      # Problem 4.1: SVD spectrum, singular vectors & denoising
├── k_means_clustering.ipynb   # Section 4.3.1: K-means on separated/overlapping clusters & L*K sweep
├── tsne_fashion_mnist.ipynb   # Section 4.4.2: SVD pre-reduction, 2D t-SNE & image archipelago
└── README.md
```

---

## Results and Discussion

### 1. SVD on Noisy Time Series (Problem 4.1)
*True physical rank = `2` | Singular values: $`s_1 = 24.0611`$, $`s_2 = 9.6598`$, $`s_3 = 0.6828 \dots s_{21} = 0.2977`$ | 95% $`m_\ell`$ cutoff = Rank `15`*

| Rank ($\ell$) | $m_\ell$ (Eq. 4.3) | RMSE vs. Noisy $X$ | RMSE vs. Clean $X_{\text{clean}}$ | Behavior |
| :---: | :---: | :---: | :---: | :--- |
| **1** | 0.5622 | 0.2159 | 0.2111 | Underfitting (single fixed wave cannot shift phase) |
| **2** | 0.7879 | 0.0467 | **0.0168** | **Optimal denoising** (~3× cleaner than raw $\sigma = 0.05$ noise) |
| **15** | 0.9500 | 0.0192 | 0.0457 | Overfitting (chases random noise across modes 3–15) |

![SVD Low-Rank Reconstruction](img/svd_time_series.png)

*Fig-1 : Low-rank SVD reconstructions of two sample time series: Rank 1 underfits due to phase shift, Rank 2 recovers the true noiseless signal (RMSE = 0.0168), and Rank 15 (95% $`m_\ell`$ cutoff) overfits by chasing random noise.*

---

### 2. K-means Clustering (Section 4.3.1)

**A. $K = 3$ Centroid Recovery & Mismatches (Figs. 4.7 & 4.8)**

| Dataset | Cluster 1 Center *(True: `[1.0, 0.0]`)* | Cluster 2 Center *(True: `[1.75, 2.0]`)* | Cluster 3 Center *(True: `[4.0, 0.5]`)* | Mismatches | Loss $(L)$ |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Separated ($\sigma = 0.6$)** | `(0.926, -0.049)` | `(1.709, 2.091)` | `(4.113, 0.513)` | 1 / 152 | 100.37 |
| **Overlapping ($\sigma = 0.75$)** | `(1.141, -0.021)` | `(1.654, 2.019)` | `(4.009, 0.436)` | 15 / 152 | 143.67 |

**B. Choosing $K$ via $L \cdot K$ on Separated Clusters (Figs. 4.9 & 4.10)**

| $K$ | Loss ($L$) | $L \cdot K$ | Interpretation |
| :---: | :---: | :---: | :--- |
| **2** | 231.33 | 462.65 | Under-clustered (left centroid sits in empty space between two groups) |
| **3** | 100.37 | **301.12** | **Local minimum** (matches true 3-cluster structure) |
| **5** | 70.71 | 353.54 | Over-clustered (artificially splits existing clusters) |

Sweeping $K = 1 \dots 20$ produces a sharp local minimum at **$K = 3$** on both $\sigma = 0.6$ and $\sigma = 0.75$ datasets before $L \cdot K$ gradually drifts downward at large $K$.

![K-means L*K Selection Curve](img/k_means_clustering.png)

*Fig-2 : $`L \cdot K`$ versus $`K`$ for both separated ($`\sigma = 0.6`$) and overlapping ($`\sigma = 0.75`$) datasets, highlighting the parsimonious local minimum at $`K = 3`$ before $``L \cdot K`$ drifts lower at large $`K`$.*

---

### 3. SVD + t-SNE on Fashion-MNIST (Section 4.4.2)

* **SVD Pre-Reduction ($784 \to 200$):** Reduces dimensionality by ~75% (`(6000, 784)` $\to$ `(6000, 200)`) while retaining **95.62%** of squared variance ($\sum s_n^2$) and **64.77%** under the linear $m_\ell$ metric ($\sum s_n$).
* **2D t-SNE Clustering (Fig. 4.13):** Without ever seeing class labels, t-SNE separates the 6,000 images into distinct visual regions—isolated islands for **Bag** and **Trouser**, a unified **Footwear** continent (**Ankle boot**, **Sneaker**, **Sandal**), and an **Upper-body/Dresses** continent where **Dress** and **T-shirt/top** pull apart while **Pullover**, **Coat**, and **Shirt** overlap due to nearly identical $28 \times 28$ silhouettes.
* **Image Archipelago (Fig. 4.14):** Rendering thinned, non-overlapping $28 \times 28$ thumbnails at their embedded coordinates reveals continuous internal gradients by shape and brightness (e.g., clutches transitioning to long-strap bags; boots transitioning through heeled sandals and flat sandals to sneakers; dark heavy coats separating from lighter shirts).

![Fashion-MNIST t-SNE Image Archipelago](img/tsne_fashion_mnist.png)

*Fig-3 : 2D t-SNE embedding of 6,000 Fashion-MNIST images (pre-reduced from 784 to 200 dimensions via SVD), with thinned $`28 \times 28`$ thumbnails showing unsupervised grouping by silhouette and brightness.*

---

## Key Takeaways

1. **Spectrum Cliff vs. Cumulative $m_\ell$ in SVD:** Because Eq. (4.3) sums *unsquared* singular values, 19 tiny Gaussian noise modes accumulate linearly and push the 95% threshold to **Rank 15**. Inspecting the singular value cliff identifies the true **Rank 2** signal, projecting out ~90% of the noise and reducing clean RMSE to `0.0168` (3× cleaner than the raw data).
2. **Local Minimum & Parsimony in K-means:** Raw inertia $L$ decreases monotonically with $K$ and hits zero at $K = N$, forcing $L \cdot K \to 0$ at extreme $K$. Applying parsimony selects the first clear **local minimum at $K = 3$**, even when cluster overlap increases point mismatches from 1 to 15.
3. **SVD + t-SNE Synergy:** Pre-reducing Fashion-MNIST from 784 pixels to 200 SVD components removes high-frequency pixel noise and accelerates t-SNE without losing visual structure (95.62% variance retained). Plotting actual thumbnails in the 2D embedding exposes *why* classes overlap—pixel-level similarity groups items by both silhouette and shading.

---

## How to Run This Project

### 1. Clone the Repository
```bash
git clone [https://github.com/Omniman2024/svd-kmeans-tsne.git](https://github.com/Omniman2024/svd-kmeans-tsne.git)
cd svd-kmeans-tsne
```

### 2. Install Dependencies
```bash
pip install numpy matplotlib scikit-learn notebook
```

### 3. Launch Jupyter Notebook
```bash
jupyter notebook
```

Open and run any of the three notebooks cell-by-cell (`Shift + Enter`):
* `svd_time_series.ipynb` — No external downloads required (synthetic data generated in Cell 1).
* `k_means_clustering.ipynb` — No external downloads required (synthetic data generated in Cell 1).
* `tsne_fashion_mnist.ipynb` — Automatically downloads and caches Fashion-MNIST from OpenML on the first run (~15–30 seconds).