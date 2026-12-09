"""Draw one real example clip per stuttering type (waveform + mel spectrogram).
Examples: all 3 annotators chose the type and no other type; the clip with the
strongest typical cue is chosen (prolongation: rep_score, block: n_pauses)."""
import sys, numpy as np, pandas as pd, librosa, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

CLIPS = sys.argv[1] if len(sys.argv) > 1 else "D:/SEP28k_clips"
NAVY, CYAN = "#1E3D7B", "#1BB5CE"
CMAP = LinearSegmentedColormap.from_list("aybu", ["#FFFFFF", "#CDEFF5", CYAN, NAVY, "#0B1A3A"])
T = ["Block", "Prolongation", "SoundRep", "WordRep", "Interjection"]
CUE = {"Block": "n_pauses", "Prolongation": "rep_score", "SoundRep": "n_pauses",
       "WordRep": "rep_score", "Interjection": "rep_score", "Fluent": "rep_score"}

m = pd.read_csv("data/master_labels.csv")
f = pd.read_csv("data/features.csv")
d = m.merge(f, on=["Show", "EpId", "ClipId"])
d = d[d.quality_ok & d.clip_file.notna()]
picks = {}
for t in T + ["Fluent"]:
    if t == "Fluent":
        c = d[(d.NoStutteredWords == 3) & (d[T].sum(1) == 0)]
        c = c.iloc[(c.rep_score - c.rep_score.median()).abs().argsort()]   # a typical fluent clip
    else:
        c = d[(d[t] == 3) & (d[[o for o in T if o != t]].sum(1) == 0) & (d.Unsure == 0)]
        c = c.sort_values(CUE[t], ascending=False)
    picks[t] = c.iloc[0]

for t, row in picks.items():
    y, sr = librosa.load(f"{CLIPS}/{row.clip_file}", sr=16000)
    S = librosa.power_to_db(librosa.feature.melspectrogram(y=y, sr=sr, n_fft=400, hop_length=160, n_mels=80), ref=np.max)
    fig, ax = plt.subplots(2, 1, figsize=(16, 5.2), gridspec_kw={"height_ratios": [1, 2.4]}, dpi=150)
    tt = np.arange(len(y)) / sr
    ax[0].fill_between(tt, y, -y, color=NAVY, lw=0)
    ax[0].set_xlim(0, 3); ax[0].axis("off")
    ax[1].imshow(S, origin="lower", aspect="auto", cmap=CMAP, extent=[0, len(y) / sr, 0, 80], vmin=-70, vmax=0)
    ax[1].set_xlim(0, 3); ax[1].set_yticks([]); ax[1].set_xticks([0, 1, 2, 3]); ax[1].set_xticklabels(["0 s", "1 s", "2 s", "3 s"], fontsize=13, color="#3F4B5E")
    for s in ax[1].spines.values(): s.set_visible(False)
    ax[1].tick_params(length=0)
    plt.subplots_adjust(left=0.01, right=0.99, top=0.98, bottom=0.08, hspace=0.04)
    fig.savefig(f"figures/examples/example_{t}.png", facecolor="white")
    plt.close(fig)
    print(t, row.clip_file, round(row.rep_score, 3), int(row.n_pauses))
