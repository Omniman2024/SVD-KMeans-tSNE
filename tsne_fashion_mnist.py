# ---
# jupyter:
#   jupytext:
#     formats: ipynb,py:percent
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.19.7
#   kernelspec:
#     display_name: Python 3 (ipykernel)
#     language: python
#     name: python3
# ---

# %% [markdown]
# ### IMPORTS & LOADING FASHION MNIST

# %%
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import fetch_openml
from sklearn.manifold import TSNE
np.random.seed(42)

class_names = ["T-shirt/top", "Trouser", "Pullover", "Dress", "Coat","Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot"]
print("Loading Fashion-MNIST...")
fmnist = fetch_openml("Fashion-MNIST", version=1, as_frame=False, parser="liac-arff")
X_full = fmnist.data.astype(np.float32) / 255.0
y_full = fmnist.target.astype(int)
n_samples = 6000
idx = np.random.choice(len(X_full), size=n_samples, replace=False)
X = X_full[idx]
y = y_full[idx]
print("Sampled X shape:", X.shape)
print("Sampled y shape:", y.shape)
print("Pixel range:", X.min(), "to", X.max())
print("\nSamples per class:")
for k, name in enumerate(class_names):
    print(f"  {k} ({name:11s}): {np.sum(y == k)}")

# %% [markdown]
# ### SAMPLE IMAGE GRID

# %%
fig, axes = plt.subplots(3, 10, figsize=(13, 4.2))
for col, name in enumerate(class_names):
    class_idx = np.where(y == col)[0]
    chosen = class_idx[:3]
    for row, img_idx in enumerate(chosen):
        ax = axes[row, col]
        ax.imshow(X[img_idx].reshape(28, 28), cmap="gray_r")
        ax.axis("off")
        if row == 0:
            ax.set_title(name, fontsize=9)
plt.suptitle("Sample Fashion-MNIST Images by Class", fontsize=12)
plt.tight_layout()
plt.show()

# %% [markdown]
# ### SVD PRE-REDUCTION

# %%
X_centered = X - np.mean(X, axis=0)
print("Computing SVD...")
U, s, Vt = np.linalg.svd(X_centered, full_matrices=False)
m_l = np.cumsum(s) / np.sum(s)
var_explained = np.cumsum(s ** 2) / np.sum(s ** 2)
rank_l = 200
X_svd = U[:, :rank_l] * s[:rank_l]
print(f"SVD shapes -> U: {U.shape}, s: {s.shape}, Vt: {Vt.shape}")
print(f"Reduced matrix X_svd shape: {X_svd.shape}")
print(f"At rank l = {rank_l}:")
print(f"  m_l (Eq. 4.3, sum of s)      = {m_l[rank_l - 1]:.4f} ({m_l[rank_l - 1]*100:.2f}%)")
print(f"  Variance explained (sum s^2) = {var_explained[rank_l - 1]:.4f} ({var_explained[rank_l - 1]*100:.2f}%)")
ranks = np.arange(1, len(s) + 1)
fig, axes = plt.subplots(1, 2, figsize=(11, 4))
axes[0].plot(ranks, s)
axes[0].axvline(rank_l, color="red", linestyle="--", linewidth=1, label=f"Cutoff (l = {rank_l})")
axes[0].set_xlabel("Rank (l)")
axes[0].set_ylabel("Singular Value (s_l)")
axes[0].set_title("Fashion-MNIST Singular Value Spectrum")
axes[0].legend()
axes[0].spines["top"].set_visible(False)
axes[0].spines["right"].set_visible(False)
axes[1].plot(ranks, m_l, label="m_l (Eq. 4.3: sum of s)")
axes[1].plot(ranks, var_explained, linestyle="--", label="Variance explained (sum of s^2)")
axes[1].axvline(rank_l, color="red", linestyle=":", linewidth=1, label=f"l = {rank_l}")
axes[1].set_xlabel("Rank (l)")
axes[1].set_ylabel("Cumulative Fraction")
axes[1].set_title("Cumulative Variation Captured")
axes[1].legend()
axes[1].spines["top"].set_visible(False)
axes[1].spines["right"].set_visible(False)
plt.tight_layout()
plt.show()

# %% [markdown]
# ### 2D t-SNE & CLASS SCATTER PLOT

# %%
import time
print("Running 2D t-SNE on X_svd (6000 x 200)...")
t0 = time.time()
tsne = TSNE(n_components=2,perplexity=40,learning_rate=1200,init="pca",random_state=42,)
X_tsne = tsne.fit_transform(X_svd)
print(f"Done in {time.time() - t0:.1f} seconds. Embedded shape: {X_tsne.shape}")
cmap = plt.get_cmap("tab10")
plt.figure(figsize=(10, 7.5))
for k, name in enumerate(class_names):
    mask = (y == k)
    plt.scatter(X_tsne[mask, 0],X_tsne[mask, 1],color=cmap(k),s=10,alpha=0.75,label=f"{k}: {name}")
plt.xlabel("t-SNE Dimension 1")
plt.ylabel("t-SNE Dimension 2")
plt.title("Fashion-MNIST 2D t-SNE Embedding")
plt.legend(markerscale=2.5, bbox_to_anchor=(1.02, 1), loc="upper left", frameon=False)
plt.gca().spines["top"].set_visible(False)
plt.gca().spines["right"].set_visible(False)
plt.tight_layout()
plt.show()

# %% [markdown]
# ### t-SNE IMAGE ARCHIPELAGO

# %%
from matplotlib.offsetbox import OffsetImage, AnnotationBbox
coord_span = np.max(np.ptp(X_tsne, axis=0))
min_dist = 0.042 * coord_span
selected_idx = []
selected_coords = []
for i in range(len(X_tsne)):
    pt = X_tsne[i]
    if not selected_coords:
        selected_idx.append(i)
        selected_coords.append(pt)
    else:
        dists = np.linalg.norm(np.array(selected_coords) - pt, axis=1)
        if np.min(dists) >= min_dist:
            selected_idx.append(i)
            selected_coords.append(pt)
print(f"Displaying {len(selected_idx)} non-overlapping thumbnails out of {len(X_tsne)} images.")
fig, ax = plt.subplots(figsize=(12, 10))
ax.scatter(X_tsne[:, 0], X_tsne[:, 1], s=4, color="lightgray", alpha=0.4)
for idx in selected_idx:
    img = X[idx].reshape(28, 28)
    imagebox = OffsetImage(img, cmap="gray_r", zoom=0.65)
    ab = AnnotationBbox(imagebox, X_tsne[idx], frameon=False, pad=0)
    ax.add_artist(ab)
x_min, x_max = X_tsne[:, 0].min(), X_tsne[:, 0].max()
y_min, y_max = X_tsne[:, 1].min(), X_tsne[:, 1].max()
pad_x = 0.05 * (x_max - x_min)
pad_y = 0.05 * (y_max - y_min)
ax.set_xlim(x_min - pad_x, x_max + pad_x)
ax.set_ylim(y_min - pad_y, y_max + pad_y)
ax.set_xlabel("t-SNE Dimension 1")
ax.set_ylabel("t-SNE Dimension 2")
ax.set_title("Fashion-MNIST 2D t-SNE Image Archipelago")
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
plt.tight_layout()
plt.show()

# %%
