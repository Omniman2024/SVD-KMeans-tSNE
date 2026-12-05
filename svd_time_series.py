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

np.random.seed(42)
t = np.linspace(0, 1, 21)
n_series = 100
w1 = np.random.rand(n_series, 1)
w2 = np.random.rand(n_series, 1)
X_clean = w1 * np.sin(2 * np.pi * t) + w2 * np.cos(2 * np.pi * t)
noise = np.random.normal(0, 0.05, size=X_clean.shape)
X = X_clean + noise
print("Data matrix X shape:", X.shape)
plt.figure(figsize=(7, 4))
for i in range(5):
    plt.plot(t, X[i], marker="o", markersize=3, label=f"Series {i}")
plt.xlabel("t")
plt.ylabel("y(t)")
plt.title("Sample Noisy Time Series")
plt.legend()
plt.tight_layout()
plt.show()

# %% [markdown]
# ### SVD COMPUTATION AND 95% RANK

# %%
U, s, Vt = np.linalg.svd(X, full_matrices=False)
m_l = np.cumsum(s) / np.sum(s)
rank_95 = np.argmax(m_l >= 0.95) + 1
print(f"Shapes -> U: {U.shape}, s: {s.shape}, Vt: {Vt.shape}")
print(f"Rank needed for 95% of the data (m_l >= 0.95): {rank_95}\n")
print("Rank (l) | Singular Value (s_l) | m_l")
print("-" * 40)
for i in range(len(s)):
    print(f"{i+1:8d} | {s[i]:20.4f} | {m_l[i]:.4f}")

# %% [markdown]
# ### SINGULAR VALUES AND FRACTION OF VARIANCE EXPLAINED

# %%
ranks = np.arange(1, len(s) + 1)
fig, axes = plt.subplots(1, 2, figsize=(11, 4))
axes[0].plot(ranks, s, marker="o", markersize=5)
axes[0].axvline(2, color="red", linestyle="--", linewidth=1, label="True signal rank (l = 2)")
axes[0].set_xlabel("Rank (l)")
axes[0].set_ylabel("Singular Value (s_l)")
axes[0].set_title("Singular Value Spectrum")
axes[0].set_xticks(range(1, 22, 2))
axes[0].legend()
axes[0].spines["top"].set_visible(False)
axes[0].spines["right"].set_visible(False)
axes[1].plot(ranks, m_l, marker="o", markersize=5)
axes[1].axhline(0.95, color="red", linestyle="--", linewidth=1, label="95% threshold")
axes[1].axvline(rank_95, color="gray", linestyle=":", linewidth=1, label=f"Rank l = {rank_95}")
axes[1].scatter([rank_95], [m_l[rank_95 - 1]], color="red", zorder=5)
axes[1].set_xlabel("Rank (l)")
axes[1].set_ylabel("m_l")
axes[1].set_title("Fraction of Variation Explained (Eq. 4.3)")
axes[1].set_xticks(range(1, 22, 2))
axes[1].legend()
axes[1].spines["top"].set_visible(False)
axes[1].spines["right"].set_visible(False)
plt.tight_layout()
plt.show()

# %% [markdown]
# ### VISUALIZING THE RIGHT SINGULAR VECTORS


# %%
plt.figure(figsize=(8, 4))
plt.plot(t, Vt[0], marker="o", markersize=4, label="v1 (Signal mode 1)")
plt.plot(t, Vt[1], marker="*", markersize=6, label="v2 (Signal mode 2)")
plt.plot(t, Vt[2], marker="x", markersize=5, linestyle="--", alpha=0.8, label="v3 (First noise mode)")
plt.axhline(0, color="gray", linewidth=0.8, linestyle=":")
plt.xlabel("t")
plt.ylabel("Value")
plt.title("First Three Right Singular Vectors (Rows of Vt)")
plt.legend()
plt.gca().spines["top"].set_visible(False)
plt.gca().spines["right"].set_visible(False)
plt.tight_layout()
plt.show()


# %% [markdown]
# ### LOW RANK RECONSTRUCTION & DEIONIZING

# %%
def reconstruct(U, s, Vt, l):
    return (U[:, :l] * s[:l]) @ Vt[:l, :]
X_r1 = reconstruct(U, s, Vt, 1)
X_r2 = reconstruct(U, s, Vt, 2)
X_r15 = reconstruct(U, s, Vt, rank_95)
print("Rank (l) | RMSE vs Noisy X | RMSE vs Clean X_clean")
print("-" * 52)
for l, X_hat in [(1, X_r1), (2, X_r2), (rank_95, X_r15)]:
    rmse_noisy = np.sqrt(np.mean((X_hat - X) ** 2))
    rmse_clean = np.sqrt(np.mean((X_hat - X_clean) ** 2))
    print(f"{l:8d} | {rmse_noisy:15.4f} | {rmse_clean:21.4f}")
fig, axes = plt.subplots(1, 2, figsize=(11, 4))
for ax, idx in zip(axes, [0, 1]):
    ax.plot(t, X_clean[idx], color="black", linewidth=2, label="True clean signal")
    ax.scatter(t, X[idx], color="gray", s=20, alpha=0.7, label="Noisy data")
    ax.plot(t, X_r1[idx], linestyle="--", label="Rank 1")
    ax.plot(t, X_r2[idx], linestyle="-.", linewidth=1.8, label="Rank 2")
    ax.plot(t, X_r15[idx], linestyle=":", linewidth=1.5, label=f"Rank {rank_95} (95% m_l)")
    ax.set_xlabel("t")
    ax.set_ylabel("y(t)")
    ax.set_title(f"Series {idx} (w1={w1[idx,0]:.2f}, w2={w2[idx,0]:.2f})")
    ax.legend(fontsize=8)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
plt.tight_layout()
plt.show()

# %%
