"""Quick diagnostic: improved fusion with HGB on all 120 features."""
import pandas as pd, numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score, classification_report
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression

df    = pd.read_parquet("data/detector/features.parquet")
india = df[df["kind"] == "india_check"].reset_index(drop=True)
main  = df[df["kind"].isin(["mn", "other", "ground"])].reset_index(drop=True)

BANDS      = ["B02", "B03", "B04", "B05", "B08", "B11", "B12"]
BAND_MEANS = [b + "__mean" for b in BANDS]
feat_cols  = sorted(c for c in df.columns if "__" in c)

train, test = train_test_split(main, test_size=0.30, random_state=42, stratify=main["kind"])

def impute(X_tr, *rest):
    mu = np.nanmean(X_tr, axis=0)
    out = []
    for X in (X_tr,) + rest:
        X = X.copy()
        nans = np.isnan(X)
        X[nans] = np.take(mu, np.where(nans)[1])
        out.append(X)
    return tuple(out)

# SAM
d_mn = train[train.kind == "mn"][BAND_MEANS].mean().to_numpy(float)
def sam(df_p):
    X  = df_p[BAND_MEANS].to_numpy(float)
    ct = X @ d_mn
    nX = np.linalg.norm(X, axis=1)
    nd = np.linalg.norm(d_mn)
    return 1.0 - np.degrees(np.arccos(np.clip(ct / (nX * nd + 1e-9), -1, 1))) / 90.0

# CEM
X_tr_b = train[BAND_MEANS].to_numpy(float)
R      = X_tr_b.T @ X_tr_b / len(X_tr_b)
R_inv  = np.linalg.inv(R + 1e-4 * np.eye(7))
w_cem  = R_inv @ d_mn / (d_mn @ R_inv @ d_mn)
def cem(df_p):
    return df_p[BAND_MEANS].to_numpy(float) @ w_cem

# PCA
X_tr_all, X_te_all, X_in_all = impute(
    train[feat_cols].to_numpy(float),
    test[feat_cols].to_numpy(float),
    india[feat_cols].to_numpy(float),
)
sc  = StandardScaler().fit(X_tr_all)
pca = PCA(n_components=15, random_state=0).fit(sc.transform(X_tr_all))
tr_pca = pca.transform(sc.transform(X_tr_all))
te_pca = pca.transform(sc.transform(X_te_all))
in_pca = pca.transform(sc.transform(X_in_all))
pca_clf = LogisticRegression(C=0.3, max_iter=500, class_weight="balanced", random_state=0)
pca_clf.fit(tr_pca, train.label)

# HGB on all features
hgb = HistGradientBoostingClassifier(
    max_iter=200, learning_rate=0.05, max_leaf_nodes=15,
    l2_regularization=1.0, class_weight="balanced", random_state=0
)
hgb.fit(X_tr_all, train.label)

# Fusion
tr_meta = np.column_stack([
    sam(train),
    cem(train),
    pca_clf.predict_proba(tr_pca)[:, 1],
    hgb.predict_proba(X_tr_all)[:, 1],
])
te_meta = np.column_stack([
    sam(test),
    cem(test),
    pca_clf.predict_proba(te_pca)[:, 1],
    hgb.predict_proba(X_te_all)[:, 1],
])
in_meta = np.column_stack([
    sam(india),
    cem(india),
    pca_clf.predict_proba(in_pca)[:, 1],
    hgb.predict_proba(X_in_all)[:, 1],
])

meta_sc = StandardScaler().fit(tr_meta)
meta    = LogisticRegression(C=0.5, max_iter=500, class_weight="balanced", random_state=0)
meta.fit(meta_sc.transform(tr_meta), train.label)

te_p = meta.predict_proba(meta_sc.transform(te_meta))[:, 1]
in_p = meta.predict_proba(meta_sc.transform(in_meta))[:, 1]

te_y = test.label.to_numpy(int)
in_y = india.label.to_numpy(int)

auc_te  = roc_auc_score(te_y, te_p)
auc_in  = roc_auc_score(in_y, in_p)
is_mn   = test.kind.to_numpy() == "mn"
is_oth  = test.kind.to_numpy() == "other"
is_gr   = test.kind.to_numpy() == "ground"
auc_oth = roc_auc_score(
    np.r_[np.ones(is_mn.sum()), np.zeros(is_oth.sum())],
    np.r_[te_p[is_mn], te_p[is_oth]],
)
auc_gr  = roc_auc_score(
    np.r_[np.ones(is_mn.sum()), np.zeros(is_gr.sum())],
    np.r_[te_p[is_mn], te_p[is_gr]],
)

print("Fusion AUC (Mn vs all):         ", round(auc_te, 4))
print("Fusion AUC (Mn vs other mines): ", round(auc_oth, 4))
print("Fusion AUC (Mn vs ground):      ", round(auc_gr, 4))
print("Fusion AUC India hold-out:      ", round(auc_in, 4))
print()
print(classification_report(te_y, (te_p >= 0.5).astype(int), target_names=["non-Mn", "Mn"], digits=3))
print("India checks:")
for i, row in india.iterrows():
    correct = (in_p[i] >= 0.5) == (row.label == 1)
    mark = "Mn" if row.label == 1 else "  "
    chk  = "OK" if correct else "XX"
    print(f"  [{chk}] {mark} {in_p[i]:.3f}  {row['name']}")
