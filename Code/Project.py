import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from ucimlrepo import fetch_ucirepo
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer, make_column_selector as selector
from sklearn.pipeline import make_pipeline
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from scipy.cluster.hierarchy import linkage, dendrogram, fcluster

sns.set_theme(style="whitegrid")


def show(title=None):
    if title:
        plt.title(title)
    plt.tight_layout()
    plt.show()


# 1. LOAD AND CLEAN
auto = fetch_ucirepo(id=10)
df = pd.concat([auto.data.features, auto.data.targets], axis=1)
df = df.loc[:, ~df.columns.duplicated()]
df.columns = df.columns.str.strip().str.lower().str.replace(r"[ -]", "_", regex=True)
df = df.replace("?", np.nan)

# Convert a text column to numeric only if ALL its values are numeric
# (the old hard-coded list wrongly turned num_of_cylinders into all-NaN)
for c in df.select_dtypes(exclude="number"):
    num = pd.to_numeric(df[c], errors="coerce")
    if num.notna().sum() == df[c].notna().sum():
        df[c] = num

print("Shape:", df.shape)
df.info()
print(df.describe(include="all").T)
print("\nMissing values:\n", df.isnull().sum().sort_values(ascending=False))

# 2. EDA
num_cols = df.select_dtypes("number").columns
cat_cols = df.select_dtypes(exclude="number").columns

df.isnull().sum().loc[lambda s: s > 0].sort_values(ascending=False).plot(
    kind="bar", figsize=(12, 5), ylabel="Number of Missing Values")
plt.xticks(rotation=45)
show("Missing Values Before Imputation")

df[num_cols].hist(figsize=(16, 12), bins=20, edgecolor="black")
plt.suptitle("Distribution of Numerical Variables")
show()

plt.figure(figsize=(8, 5))
sns.histplot(df["price"], kde=True, bins=25)
show("Distribution of Automobile Prices")

plt.figure(figsize=(14, 10))
sns.heatmap(df[num_cols].corr(), annot=True, cmap="coolwarm", fmt=".2f")
show("Correlation Matrix")

for c in cat_cols:
    if df[c].nunique() <= 20:
        plt.figure(figsize=(10, 5))
        sns.countplot(data=df, x=c, order=df[c].value_counts().index)
        plt.xticks(rotation=45)
        show(f"Distribution of {c}")

# 3. FEATURES + OUTLIER CAPPING (IQR)
X = df.drop(columns=["make", "symboling", "normalized_losses", "price"])
num = X.select_dtypes("number")
q1, q3 = num.quantile(0.25), num.quantile(0.75)
low, high = q1 - 1.5 * (q3 - q1), q3 + 1.5 * (q3 - q1)
print("\nOutliers per column:\n", ((num < low) | (num > high)).sum().to_string())
X[num.columns] = num.clip(lower=low, upper=high, axis=1)

# 4. PREPROCESSING (needs scikit-learn >= 1.2)
prep = ColumnTransformer([
    ("num", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()),
     selector(dtype_include="number")),
    ("cat", make_pipeline(SimpleImputer(strategy="most_frequent"),
                          OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
     selector(dtype_exclude="number")),
])
X_proc = prep.fit_transform(X)
print("Processed shape:", X_proc.shape)

# 5. PCA
pca = PCA(n_components=0.90)
X_pca = pca.fit_transform(X_proc)
print("PCA components:", pca.n_components_)
print("Total explained variance:", round(pca.explained_variance_ratio_.sum() * 100, 2), "%")

plt.figure(figsize=(9, 5))
plt.plot(range(1, pca.n_components_ + 1), np.cumsum(pca.explained_variance_ratio_), marker="o")
plt.axhline(0.90, color="red", linestyle="--", label="90% threshold")
plt.xlabel("Number of Principal Components")
plt.ylabel("Cumulative Explained Variance")
plt.legend()
show("PCA - Cumulative Explained Variance")

# 6. K-MEANS
Ks = list(range(2, 9))
fits = {k: KMeans(n_clusters=k, random_state=42, n_init=10).fit(X_pca) for k in Ks}
inertias = [m.inertia_ for m in fits.values()]
sil = [silhouette_score(X_pca, m.labels_) for m in fits.values()]
for k, s in zip(Ks, sil):
    print(f"K = {k}, Silhouette Score = {s:.4f}")

for y, ylabel, title in [(inertias, "Inertia", "K-Means - Elbow Method"),
                         (sil, "Silhouette Score", "K-Means - Silhouette Scores")]:
    plt.figure(figsize=(8, 5))
    plt.plot(Ks, y, marker="o")
    plt.xlabel("Number of Clusters (K)")
    plt.ylabel(ylabel)
    show(title)

best_k = Ks[int(np.argmax(sil))]
kmeans_labels = fits[best_k].labels_
print("Selected K:", best_k)


def scatter(labels, name):
    plt.figure(figsize=(9, 6))
    sns.scatterplot(x=X_pca[:, 0], y=X_pca[:, 1], hue=labels, palette="viridis", s=70)
    plt.xlabel("Principal Component 1")
    plt.ylabel("Principal Component 2")
    plt.legend(title="Cluster")
    show(f"{name} Clusters (First Two Principal Components)")


scatter(kmeans_labels, "K-Means")

# 7. HIERARCHICAL (WARD)
Z = linkage(X_pca, method="ward")
plt.figure(figsize=(14, 6))
dendrogram(Z, truncate_mode="lastp", p=30, leaf_rotation=45, leaf_font_size=10)
plt.xlabel("Data Points or Clusters")
plt.ylabel("Distance")
show("Hierarchical Clustering Dendrogram")

hac_labels = fcluster(Z, t=best_k, criterion="maxclust") - 1
scatter(hac_labels, "HAC")

# 8. COMPARE
km_sil = silhouette_score(X_pca, kmeans_labels)
hac_sil = silhouette_score(X_pca, hac_labels)
print(f"\nK-Means silhouette: {km_sil:.4f}\nHAC silhouette: {hac_sil:.4f}")
print("Higher:", "K-Means" if km_sil > hac_sil else "HAC" if hac_sil > km_sil else "Tie")

# 9. CLUSTER PROFILES
res = df.assign(KMeans_Cluster=kmeans_labels, HAC_Cluster=hac_labels)
print("\nK-Means cluster sizes:\n", res["KMeans_Cluster"].value_counts().sort_index())

profile_cols = [c for c in num_cols if c not in ("symboling", "normalized_losses")]
print("\nK-Means numerical profiles:\n",
      res.groupby("KMeans_Cluster")[profile_cols].mean().round(2))

for col in ("make", "body_style"):
    print(f"\nMost common {col} per cluster:")
    print(res.groupby("KMeans_Cluster")[col]
             .agg(lambda s: s.mode().iloc[0] if len(s.mode()) else "Unknown"))

for col, label in [("price", "Automobile Prices"), ("horsepower", "Horsepower"),
                   ("engine_size", "Engine Size")]:
    plt.figure(figsize=(9, 5))
    sns.boxplot(data=res, x="KMeans_Cluster", y=col)
    show(f"{label} by K-Means Cluster")

# 10. FINAL SUMMARY
print(f"\nOriginal shape: {df.shape}\nProcessed shape: {X_proc.shape}"
      f"\nPCA components: {X_pca.shape[1]}\nK: {best_k}"
      f"\nK-Means silhouette: {km_sil:.4f}\nHAC silhouette: {hac_sil:.4f}")