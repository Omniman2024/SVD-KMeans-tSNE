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
# ### IMPORTS AND DATA GENERATION


# %%
import numpy as np
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
np.random.seed(42)

centers = [[1.0, 0.0],[1.75, 2.0],[4.0, 0.5],]
counts = [51, 49, 52]
def generate_clusters(std):
    X_list = []
    y_list = []
    for k in range(3):
        points = np.random.normal(loc=centers[k], scale=std, size=(counts[k], 2))
        X_list.append(points)
        y_list.append(np.full(counts[k], k))
    return np.vstack(X_list), np.concatenate(y_list)
X_sep, y_true = generate_clusters(std=0.6)
X_ovl, _ = generate_clusters(std=0.75)
print("Separated dataset shape:", X_sep.shape)
print("Overlapping dataset shape:", X_ovl.shape)
markers = ["o", "^", "s"]
colors = ["tab:blue", "tab:orange", "tab:green"]
fig, axes = plt.subplots(1, 2, figsize=(11, 4))
for ax, X_data, title in zip(axes,[X_sep, X_ovl],["Separated Clusters (std = 0.6)", "Overlapping Clusters (std = 0.75)"],):
    for k in range(3):
        mask = (y_true == k)
        ax.scatter(X_data[mask, 0], X_data[mask, 1],marker=markers[k], color=colors[k], label=f"Group {k+1}", alpha=0.8)
    ax.set_xlabel("x1")
    ax.set_ylabel("x2")
    ax.set_title(title)
    ax.legend()
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
plt.tight_layout()
plt.show()

# %% [markdown]
# ### K-MEANS WITH K = 3 ON SEPARATED CLUSTERS

# %%
kmeans_sep = KMeans(n_clusters=3, n_init=10, random_state=42)
raw_labels = kmeans_sep.fit_predict(X_sep)
raw_centers = kmeans_sep.cluster_centers_
true_centers = np.array(centers)
label_map = {}
aligned_centers = np.zeros_like(raw_centers)
for k in range(3):
    dists = np.linalg.norm(true_centers - raw_centers[k], axis=1)
    matched_k = np.argmin(dists)
    label_map[k] = matched_k
    aligned_centers[matched_k] = raw_centers[k]
y_pred_sep = np.array([label_map[lbl] for lbl in raw_labels])
print("True centers vs. K-means centers (std = 0.6):")
for k in range(3):
    print(f"  Cluster {k+1}: True = {true_centers[k]}  |  K-means = ({aligned_centers[k, 0]:.3f}, {aligned_centers[k, 1]:.3f})")
mismatches = np.sum(y_pred_sep != y_true)
print(f"\nMismatched points: {mismatches} out of {len(y_true)}")
print(f"Loss L (inertia): {kmeans_sep.inertia_:.2f}")
fig, axes = plt.subplots(2, 1, figsize=(6.5, 7.5))
for k in range(3):
    mask = (y_true == k)
    axes[0].scatter(X_sep[mask, 0], X_sep[mask, 1],marker=markers[k], color=colors[k], s=35, alpha=0.85, label=f"Group {k+1}")
axes[0].set_xlabel("x1")
axes[0].set_ylabel("x2")
axes[0].set_title("(a) Original Data (std = 0.6)")
axes[0].legend()
axes[0].spines["top"].set_visible(False)
axes[0].spines["right"].set_visible(False)
for k in range(3):
    correct = (y_pred_sep == k) & (y_true == k)
    axes[1].scatter(X_sep[correct, 0], X_sep[correct, 1],marker=markers[k], color=colors[k], s=35, alpha=0.85)
    wrong = (y_pred_sep == k) & (y_true != k)
    axes[1].scatter(X_sep[wrong, 0], X_sep[wrong, 1],marker=markers[k], facecolors="none", edgecolors=colors[k], s=45, linewidths=1.5)
    axes[1].scatter(aligned_centers[k, 0], aligned_centers[k, 1],marker=markers[k], color=colors[k], edgecolors="black", s=180, linewidths=1.2, zorder=5)
axes[1].set_xlabel("x1")
axes[1].set_ylabel("x2")
axes[1].set_title("(b) Clusters from K-means (K = 3)")
axes[1].spines["top"].set_visible(False)
axes[1].spines["right"].set_visible(False)
plt.tight_layout()
plt.show()

# %% [markdown]
# ### K-MEANS WITH K = 3 ON OVERLAPPING CLUSTERS

# %%
kmeans_ovl = KMeans(n_clusters=3, n_init=10, random_state=42)
raw_labels_ovl = kmeans_ovl.fit_predict(X_ovl)
raw_centers_ovl = kmeans_ovl.cluster_centers_
label_map_ovl = {}
aligned_centers_ovl = np.zeros_like(raw_centers_ovl)
for k in range(3):
    dists = np.linalg.norm(true_centers - raw_centers_ovl[k], axis=1)
    matched_k = np.argmin(dists)
    label_map_ovl[k] = matched_k
    aligned_centers_ovl[matched_k] = raw_centers_ovl[k]
y_pred_ovl = np.array([label_map_ovl[lbl] for lbl in raw_labels_ovl])
print("True centers vs. K-means centers (std = 0.75):")
for k in range(3):
    print(f"  Cluster {k+1}: True = {true_centers[k]}  |  K-means = ({aligned_centers_ovl[k, 0]:.3f}, {aligned_centers_ovl[k, 1]:.3f})")
mismatches_ovl = np.sum(y_pred_ovl != y_true)
print(f"\nMismatched points: {mismatches_ovl} out of {len(y_true)}")
print(f"Loss L (inertia): {kmeans_ovl.inertia_:.2f}")
fig, axes = plt.subplots(2, 1, figsize=(6.5, 7.5))
for k in range(3):
    mask = (y_true == k)
    axes[0].scatter(X_ovl[mask, 0], X_ovl[mask, 1],marker=markers[k], color=colors[k], s=35, alpha=0.85, label=f"Group {k+1}")
axes[0].set_xlabel("x1")
axes[0].set_ylabel("x2")
axes[0].set_title("(a) Original Data (std = 0.75)")
axes[0].legend()
axes[0].spines["top"].set_visible(False)
axes[0].spines["right"].set_visible(False)
for k in range(3):
    correct = (y_pred_ovl == k) & (y_true == k)
    axes[1].scatter(X_ovl[correct, 0], X_ovl[correct, 1],marker=markers[k], color=colors[k], s=35, alpha=0.85)
    wrong = (y_pred_ovl == k) & (y_true != k)
    axes[1].scatter(X_ovl[wrong, 0], X_ovl[wrong, 1],marker=markers[k], facecolors="none", edgecolors=colors[k], s=45, linewidths=1.5)
    axes[1].scatter(aligned_centers_ovl[k, 0], aligned_centers_ovl[k, 1],marker=markers[k], color=colors[k], edgecolors="black", s=180, linewidths=1.2, zorder=5)
axes[1].set_xlabel("x1")
axes[1].set_ylabel("x2")
axes[1].set_title("(b) Clusters from K-means (K = 3)")
axes[1].spines["top"].set_visible(False)
axes[1].spines["right"].set_visible(False)
plt.tight_layout()
plt.show()

# %% [markdown]
# ### TESTING WRONG VALUES OF K

# %%
kmeans_k2 = KMeans(n_clusters=2, n_init=10, random_state=42)
labels_k2 = kmeans_k2.fit_predict(X_sep)
centers_k2 = kmeans_k2.cluster_centers_
kmeans_k5 = KMeans(n_clusters=5, n_init=10, random_state=42)
labels_k5 = kmeans_k5.fit_predict(X_sep)
centers_k5 = kmeans_k5.cluster_centers_
print("K |   Loss (L) |     L * K")
print("-" * 28)
for k, model in [(2, kmeans_k2), (3, kmeans_sep), (5, kmeans_k5)]:
    L = model.inertia_
    print(f"{k} | {L:10.2f} | {L * k:9.2f}")
markers_5 = ["o", "^", "s", "D", "v"]
colors_5 = ["tab:blue", "tab:orange", "tab:green", "tab:red", "tab:purple"]
fig, axes = plt.subplots(2, 1, figsize=(6.5, 7.5))
for k in range(2):
    mask = (labels_k2 == k)
    axes[0].scatter(X_sep[mask, 0], X_sep[mask, 1],marker=markers_5[k], color=colors_5[k], s=35, alpha=0.85)
    axes[0].scatter(centers_k2[k, 0], centers_k2[k, 1],marker=markers_5[k], color=colors_5[k], edgecolors="black", s=180, linewidths=1.2, zorder=5)
axes[0].set_xlabel("x1")
axes[0].set_ylabel("x2")
axes[0].set_title("(a) K = 2")
axes[0].spines["top"].set_visible(False)
axes[0].spines["right"].set_visible(False)
for k in range(5):
    mask = (labels_k5 == k)
    axes[1].scatter(X_sep[mask, 0], X_sep[mask, 1],marker=markers_5[k], color=colors_5[k], s=35, alpha=0.85)
    axes[1].scatter(centers_k5[k, 0], centers_k5[k, 1],marker=markers_5[k], color=colors_5[k], edgecolors="black", s=180, linewidths=1.2, zorder=5)
axes[1].set_xlabel("x1")
axes[1].set_ylabel("x2")
axes[1].set_title("(b) K = 5")
axes[1].spines["top"].set_visible(False)
axes[1].spines["right"].set_visible(False)
plt.tight_layout()
plt.show()

# %% [markdown]
# ### LK V/S K CURVE

# %%
K_values = range(1, 21)
lk_sep = []
lk_ovl = []
for k in K_values:
    km_s = KMeans(n_clusters=k, n_init=10, random_state=42).fit(X_sep)
    km_o = KMeans(n_clusters=k, n_init=10, random_state=42).fit(X_ovl)
    lk_sep.append(km_s.inertia_ * k)
    lk_ovl.append(km_o.inertia_ * k)
plt.figure(figsize=(7.5, 4.5))
plt.plot(K_values, lk_sep, marker="o", markersize=5, label="Std. = 0.6")
plt.plot(K_values, lk_ovl, marker="s", markersize=5, linestyle="--", label="Std. = 0.75")
plt.axvline(3, color="red", linestyle=":", linewidth=1.2, label="Local minimum (K = 3)")
plt.xlabel("K")
plt.ylabel("L * K")
plt.title("K-means Loss Multiplied by K")
plt.xticks(range(1, 21, 2))
plt.legend()
plt.gca().spines["top"].set_visible(False)
plt.gca().spines["right"].set_visible(False)
plt.tight_layout()
plt.show()

# %%
