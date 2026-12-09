"""
Step 05 - Final figures for the poster and slides, in AYBU colours (navy + turquoise).
Reads the outputs of notebooks 02 and 04 and of step 07. Run:  python 05_make_figures_aybu.py
Saves PNGs in figures/final/.
"""
import os, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt, seaborn as sns
from matplotlib.colors import LinearSegmentedColormap

NAVY, CYAN, LIGHT, GREY = "#1E3D7B", "#1BB5CE", "#CDEFF5", "#BFC6D1"
TYPES = ["Block", "Prolongation", "SoundRep", "WordRep", "Interjection"]
NICE = {"Block": "Block", "Prolongation": "Prolongation", "SoundRep": "Sound repetition",
        "WordRep": "Word repetition", "Interjection": "Interjection", "any_stutter": "Any stutter"}
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 12, "axes.edgecolor": "#888888",
                     "axes.titleweight": "bold", "axes.titlesize": 13})
os.makedirs("figures/final", exist_ok=True)
def save(name):
    plt.tight_layout(); plt.savefig(f"figures/final/{name}.png", dpi=220, facecolor="white"); plt.close()

lab = pd.read_csv("data/master_labels.csv")
feat = pd.read_csv("data/features.csv")
KEY = ["Show", "EpId", "ClipId"]
df = lab.merge(feat, on=KEY)
df = df[df.quality_ok & df.split.notna()].copy()

# 1 data funnel
vals = [28177, len(lab.merge(feat[KEY], on=KEY)), len(df)]
fig, ax = plt.subplots(figsize=(7, 2.4))
ax.barh(["Labeled (SEP-28k)", "Downloaded", "Usable"], vals, color=[GREY, CYAN, NAVY]); ax.invert_yaxis()
for i, v in enumerate(vals): ax.text(v, i, f"  {v:,}", va="center", fontsize=12)
ax.set_xlim(0, 34000); ax.set_xlabel("Clips"); ax.spines[["top", "right"]].set_visible(False)
save("fig1_funnel")

# 2 annotator agreement
agree = pd.DataFrame({NICE[t]: lab.loc[lab[t] > 0, t].value_counts(normalize=True).sort_index() for t in TYPES}).T
agree.columns = ["1 of 3", "2 of 3", "3 of 3"]
agree = agree.sort_values("3 of 3")
ax = agree.plot.barh(stacked=True, figsize=(7, 3.4), color=[LIGHT, CYAN, NAVY], width=0.7)
ax.set_xlabel("Share of clips (with at least one vote)")
ax.legend(title="Annotators who agreed", loc="upper center", bbox_to_anchor=(0.5, -0.28), ncol=3, frameon=False)
ax.set_xlim(0, 1.32)
for i, v in enumerate(agree["3 of 3"]): ax.text(1.02, i, f"{v:.0%} all agree", ha="left", va="center", color=NAVY, fontsize=11, fontweight="bold")
ax.spines[["top", "right"]].set_visible(False)
save("fig2_agreement")

# 3 effect sizes
st = pd.read_csv("data/results_stats.csv")
cols = {"rep_score": "Repetition\nscore", "n_pauses": "Pause\ncount", "silence_ratio": "Silence\nshare",
        "longest_pause": "Longest\npause", "pitch_std": "Pitch\nvariation", "rms_std": "Loudness\nvariation"}
eff = st.pivot(index="type", columns="feature", values="effect_r").loc[TYPES, list(cols)]
eff.index = [NICE[t] for t in eff.index]; eff.columns = list(cols.values())
cmap = LinearSegmentedColormap.from_list("aybu", [CYAN, "#FFFFFF", NAVY])
plt.figure(figsize=(8.2, 3.5))
ax = sns.heatmap(eff, annot=True, fmt=".2f", cmap=cmap, center=0, vmin=-0.5, vmax=0.5, linewidths=1, linecolor="white",
                 cbar_kws={"label": "effect size r"})
ax.set_xlabel(""); ax.set_ylabel(""); ax.tick_params(axis="x", rotation=0)
save("fig3_effect_sizes")

# 4 + 5 use the FINAL model of each type: tuned and chosen on the dev set (step 07), scored once on test
fin = pd.read_csv("data/results_final.csv").set_index("target")
res = pd.read_csv("data/results_f1.csv")

# 4 F1 vs chance
order = ["Prolongation", "Interjection", "SoundRep", "WordRep", "Block"]
best = fin.loc[order, "test_F1"]; ch = fin.loc[order, "chance_F1"]
y = np.arange(len(order))
fig, ax = plt.subplots(figsize=(7, 3.8))
ax.barh(y - 0.18, ch, 0.36, color=GREY, label="Chance (always 'yes')")
ax.barh(y + 0.18, best, 0.36, color=NAVY, label="Final model")
for i, (c, b) in enumerate(zip(ch, best)): ax.text(b, i + 0.18, f" {b:.2f}", va="center", fontsize=11)
ax.set_yticks(y, [NICE[t] for t in order]); ax.invert_yaxis(); ax.set_xlabel("F1 on unseen speakers (test set)")
ax.set_xlim(0, 0.5); ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=2, frameon=False); ax.spines[["top", "right"]].set_visible(False)
save("fig4_f1")

# 5 AUC per type (final model)
auc = fin.loc[["Prolongation", "SoundRep", "Interjection", "Block", "WordRep"], "test_AUC"]
fig, ax = plt.subplots(figsize=(7, 3.0))
ax.barh([NICE[t] for t in auc.index], auc.values, color=[NAVY, CYAN, CYAN, CYAN, CYAN]); ax.invert_yaxis()
ax.axvline(0.5, color="#888888", ls="--", lw=1); ax.text(0.503, -0.55, "guessing", color="#666666", fontsize=10, va="bottom")
for i, v in enumerate(auc.values): ax.text(v, i, f" {v:.2f}", va="center", fontsize=11)
ax.set_ylim(4.5, -0.8); ax.set_xlim(0.45, 0.8); ax.set_xlabel("ROC-AUC on unseen speakers (final model)"); ax.spines[["top", "right"]].set_visible(False)
save("fig5_auc")

# 6 SHAP (gradient boosting, same setup as notebook 04)
from sklearn.ensemble import HistGradientBoostingClassifier
import shap
FEATS = [c for c in feat.columns if c not in KEY]
df[FEATS] = df[FEATS].fillna(df[FEATS].median())
tr, te = df[df.split == "train"], df[df.split == "test"]
idx = np.random.default_rng(0).choice(len(te), size=min(2000, len(te)), replace=False)
imp = {}
for t in TYPES:
    m = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, class_weight="balanced", random_state=0).fit(tr[FEATS], tr[t + "_y"])
    sv = shap.TreeExplainer(m).shap_values(te[FEATS].values[idx]); sv = sv[1] if isinstance(sv, list) else sv
    imp[{"SoundRep": "Sound\nrep.", "WordRep": "Word\nrep.", "Prolongation": "Prolon-\ngation", "Interjection": "Inter-\njection"}.get(t, t)] = np.abs(sv).mean(axis=0)
imp = pd.DataFrame(imp, index=FEATS); imp = imp / imp.sum()
top = imp.max(axis=1).sort_values(ascending=False).index[:8]
names = {"rep_score": "Repetition score", "n_pauses": "Pause count", "longest_pause": "Longest pause",
         "silence_ratio": "Silence share", "zcr_mean": "Noisiness (ZCR)"}
show = imp.loc[top]; show.index = [names.get(i, i.replace("_", " ").upper().replace("MFCC", "MFCC ").replace(" MEAN", " mean").replace(" STD", " std")) for i in top]
cmap2 = LinearSegmentedColormap.from_list("aybu2", ["#FFFFFF", CYAN, NAVY])
plt.figure(figsize=(7.4, 3.8))
ax = sns.heatmap(show, annot=True, fmt=".0%", cmap=cmap2, cbar=False, linewidths=1, linecolor="white")
ax.set_xlabel(""); ax.set_ylabel(""); ax.tick_params(axis="x", rotation=0)
save("fig6_shap")
imp.to_csv("data/results_shap.csv")
print("Saved:", sorted(os.listdir("figures/final")))
print("SHAP top for Prolongation:", imp["Prolon-\ngation"].idxmax(), round(imp["Prolon-\ngation"].max(), 3),
      "| Block:", imp["Block"].idxmax(), round(imp["Block"].max(), 3))
