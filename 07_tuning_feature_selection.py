"""
Step 7 - Hyperparameter tuning and feature selection.

Everything is chosen on the DEV set; the TEST set is used once, at the end.
  A) Grid search per model and per target (fit on train, pick by dev ROC-AUC).
  B) Model selection: the model with the best dev ROC-AUC is the final model of each target.
  C) Feature selection: features ranked on TRAIN only (mutual information);
     keep the top k (k = 5, 10, 15, 20, 30, 38), k chosen by dev ROC-AUC.
Outputs: data/results_tuning.csv, data/results_final.csv, data/results_feature_selection.csv

Run (inside the project folder):   python 07_tuning_feature_selection.py
"""
import itertools, time, warnings
import numpy as np, pandas as pd
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.feature_selection import mutual_info_classif
from sklearn.metrics import f1_score, roc_auc_score

warnings.filterwarnings("ignore")
TYPES = ["Block", "Prolongation", "SoundRep", "WordRep", "Interjection"]
TARGETS = TYPES + ["any_stutter"]
KEY = ["Show", "EpId", "ClipId"]

# ---------- data (same preparation as notebook 04) ----------
lab = pd.read_csv("data/master_labels.csv")
feat = pd.read_csv("data/features.csv")
df = lab.merge(feat, on=KEY, how="inner", validate="one_to_one")
df = df[df.quality_ok & df.split.notna()].copy()
FEATS = [c for c in feat.columns if c not in KEY]
df[FEATS] = df[FEATS].fillna(df[FEATS].median())
tr, dv, te = df[df.split == "train"], df[df.split == "dev"], df[df.split == "test"]
print(f"train {len(tr)} | dev {len(dv)} | test {len(te)} | {len(FEATS)} features")


def score(m, X):
    return m.decision_function(X) if hasattr(m, "decision_function") else m.predict_proba(X)[:, 1]


def best_threshold(y, s):
    cands = np.quantile(s, np.linspace(0.02, 0.98, 97))
    return max(cands, key=lambda c: f1_score(y, s >= c))


# ---------- A) search spaces ----------
def grid(**kw):
    keys = list(kw)
    return [dict(zip(keys, v)) for v in itertools.product(*kw.values())]

SPACES = {
    "LogReg": (lambda p: make_pipeline(StandardScaler(), LogisticRegression(C=p["C"], max_iter=3000, class_weight="balanced")),
               grid(C=[0.01, 0.1, 1, 10])),
    "SVM": (lambda p: make_pipeline(StandardScaler(), SVC(C=p["C"], gamma=p["gamma"], class_weight="balanced")),
            grid(C=[0.3, 1, 3], gamma=["scale", 0.01])),
    "RandomForest": (lambda p: RandomForestClassifier(n_estimators=300, max_depth=p["max_depth"], min_samples_leaf=p["min_samples_leaf"],
                                                      max_features=p["max_features"], class_weight="balanced", n_jobs=-1, random_state=0),
                     grid(max_depth=[None, 12], min_samples_leaf=[1, 5, 20], max_features=["sqrt", 0.5])),
    "GradBoost": (lambda p: HistGradientBoostingClassifier(max_iter=300, learning_rate=p["learning_rate"], max_leaf_nodes=p["max_leaf_nodes"],
                                                           min_samples_leaf=p["min_samples_leaf"], class_weight="balanced", random_state=0),
                  grid(learning_rate=[0.03, 0.1], max_leaf_nodes=[15, 31], min_samples_leaf=[20, 100])),
}


def evaluate(make, cols, t):
    """fit on train; threshold on dev; return model, dev AUC, test AUC, test F1"""
    ytr, ydv, yte = tr[t + "_y"].values, dv[t + "_y"].values, te[t + "_y"].values
    m = make().fit(tr[cols].values, ytr)
    s_dv, s_te = score(m, dv[cols].values), score(m, te[cols].values)
    thr = best_threshold(ydv, s_dv)
    return dict(dev_AUC=roc_auc_score(ydv, s_dv), test_AUC=roc_auc_score(yte, s_te), test_F1=f1_score(yte, s_te >= thr))


rows = []
t0 = time.time()
for t in TARGETS:
    for name, (build, space) in SPACES.items():
        for p in space:
            r = evaluate(lambda: build(p), FEATS, t)
            rows.append(dict(target=t, model=name, params=str(p), **r))
        print(f"{t:13s} {name:13s} done ({time.time() - t0:.0f}s)", flush=True)
tun = pd.DataFrame(rows)
tun.to_csv("data/results_tuning.csv", index=False)

# ---------- B) best setting per model (by dev AUC), then final model per target (by dev AUC) ----------
best_per_model = tun.loc[tun.groupby(["target", "model"]).dev_AUC.idxmax()].reset_index(drop=True)
final = best_per_model.loc[best_per_model.groupby("target").dev_AUC.idxmax()].set_index("target").loc[TARGETS].reset_index()
chance = {t: f1_score(te[t + "_y"].values, np.ones(len(te))) for t in TARGETS}
final["chance_F1"] = final.target.map(chance)
final.to_csv("data/results_final.csv", index=False)
print("\nBest setting per model (chosen on dev):")
print(best_per_model.round(3).to_string(index=False))
print("\nFINAL model per target (chosen on dev, scored once on test):")
print(final.round(3).to_string(index=False))

# ---------- C) feature selection for the final model of each target ----------
fs_rows = []
for _, row in final.iterrows():
    t, name, p = row.target, row.model, eval(row.params)
    mi = mutual_info_classif(tr[FEATS].values, tr[t + "_y"].values, random_state=0)   # TRAIN only
    ranked = [FEATS[i] for i in np.argsort(mi)[::-1]]
    for k in [5, 10, 15, 20, 30, len(FEATS)]:
        r = evaluate(lambda: SPACES[name][0](p), ranked[:k], t)
        fs_rows.append(dict(target=t, model=name, k=k, top_features=", ".join(ranked[:min(k, 5)]), **r))
    print(f"feature selection {t} done ({time.time() - t0:.0f}s)", flush=True)
fs = pd.DataFrame(fs_rows)
fs["chosen"] = False
fs.loc[fs.groupby("target").dev_AUC.idxmax(), "chosen"] = True
fs.to_csv("data/results_feature_selection.csv", index=False)
print("\nFeature selection (k chosen on dev):")
print(fs[["target", "model", "k", "dev_AUC", "test_AUC", "test_F1", "chosen"]].round(3).to_string(index=False))
# ---------- D) final model = best model and setting, with the number of features k chosen on dev ----------
chosen = fs[fs.chosen].set_index("target")
final = final.set_index("target")
final["k"] = chosen.k
for c in ["dev_AUC", "test_AUC", "test_F1"]:
    final[c] = chosen[c]
final = final.reset_index()[["target", "model", "params", "k", "dev_AUC", "test_AUC", "test_F1", "chance_F1"]]
final.to_csv("data/results_final.csv", index=False)
print("\nFINAL model per target (setting and k chosen on dev, scored once on test):")
print(final.round(3).to_string(index=False))
print(f"\nTotal time {time.time() - t0:.0f}s")
