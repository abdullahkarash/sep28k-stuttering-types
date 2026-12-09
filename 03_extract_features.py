"""
Step 03 - Turn every 3-second clip into numbers (features).

Run (Anaconda Prompt, inside this folder):
    pip install librosa
    python 03_extract_features.py --clips D:\\SEP28k_clips --test     # 200 clips, ~1 min
    python 03_extract_features.py --clips D:\\SEP28k_clips            # all clips

Output: data/features.csv  (one row per clip, ~40 numbers + clip key)

Features (all easy to explain):
  mfcc1..13_mean / _std : voice "fingerprint" (MFCC) average and how much it changes
  pitch_mean/std/range  : how high the voice is and how much it moves (Hz)
  voiced_ratio          : share of the clip with voiced sound
  rms_mean / rms_std    : loudness and how much it changes
  zcr_mean              : zero-crossing rate (noisy sounds like "sss" are high)
  centroid_mean         : spectral centroid ("brightness" of the sound, Hz)
  silence_ratio         : share of the clip that is silent
  n_pauses              : number of silent gaps longer than 0.15 s
  longest_pause         : longest silent gap (seconds)
  rep_score             : how much the sound repeats itself 0.1-0.6 s later (repetitions)
"""
import argparse, glob, os, time
from multiprocessing import Pool

import numpy as np
import pandas as pd
import librosa

SR, HOP = 16000, 160          # 10 ms frames
HERE = os.path.dirname(os.path.abspath(__file__))


def pauses(silent, min_len=15):
    """count silent runs >= min_len frames and the longest run (in frames)"""
    runs, cur = [], 0
    for s in silent:
        if s:
            cur += 1
        else:
            if cur: runs.append(cur)
            cur = 0
    if cur: runs.append(cur)
    long_runs = [r for r in runs if r >= min_len]
    return len(long_runs), (max(runs) if runs else 0)


def features(path):
    y, _ = librosa.load(path, sr=SR, mono=True)
    if len(y) < SR:                                   # broken / too short
        return None
    f = {}
    mfcc = librosa.feature.mfcc(y=y, sr=SR, n_mfcc=13, hop_length=HOP, n_fft=400)
    for i in range(13):
        f[f"mfcc{i+1}_mean"] = mfcc[i].mean()
        f[f"mfcc{i+1}_std"] = mfcc[i].std()

    rms = librosa.feature.rms(y=y, frame_length=400, hop_length=HOP)[0]
    f["rms_mean"], f["rms_std"] = rms.mean(), rms.std()
    f["zcr_mean"] = librosa.feature.zero_crossing_rate(y, frame_length=400, hop_length=HOP)[0].mean()
    f["centroid_mean"] = librosa.feature.spectral_centroid(y=y, sr=SR, n_fft=400, hop_length=HOP)[0].mean()

    # silence = frames quieter than 30 dB below the loudest frame of this clip,
    # OR quiet in absolute terms (below -45 dBFS), so near-silent clips count as silent
    db_rel = librosa.amplitude_to_db(rms + 1e-10, ref=np.max)
    db_abs = 20 * np.log10(rms + 1e-10)
    silent = (db_rel < -30) | (db_abs < -45)
    f["silence_ratio"] = silent.mean()
    n, longest = pauses(silent)
    f["n_pauses"], f["longest_pause"] = n, longest * HOP / SR

    # pitch with YIN, only on loud (voiced) frames
    f0 = librosa.yin(y, fmin=60, fmax=400, sr=SR, frame_length=1024, hop_length=HOP)
    m = min(len(f0), len(silent))
    voiced = f0[:m][~silent[:m]]
    f["voiced_ratio"] = (~silent).mean()
    f["pitch_mean"] = float(np.median(voiced)) if len(voiced) else np.nan
    f["pitch_std"] = float(voiced.std()) if len(voiced) else np.nan
    f["pitch_range"] = float(np.percentile(voiced, 90) - np.percentile(voiced, 10)) if len(voiced) > 5 else np.nan

    # repetition score: similarity of MFCC frames with the frames 0.1-0.6 s later
    z = (mfcc - mfcc.mean(1, keepdims=True)) / (mfcc.std(1, keepdims=True) + 1e-8)
    z = z / (np.linalg.norm(z, axis=0, keepdims=True) + 1e-8)
    sims = [np.mean(np.sum(z[:, :-lag] * z[:, lag:], axis=0)) for lag in range(10, 61, 5)]
    f["rep_score"] = float(np.max(sims))
    return f


def work(path):
    name = os.path.basename(path)[:-4]                # Show_EpId_ClipId
    show, epid, clip = name.rsplit("_", 2)
    try:
        f = features(path)
    except Exception:
        f = None
    if f is None:
        return None
    return {"Show": show, "EpId": int(epid), "ClipId": int(clip), **f}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--clips", default=r"D:\SEP28k_clips")
    ap.add_argument("--test", action="store_true")
    ap.add_argument("--workers", type=int, default=max(1, os.cpu_count() - 1))
    a = ap.parse_args()

    files = sorted(glob.glob(os.path.join(a.clips, "*", "*", "*.wav")))
    if a.test:
        files = files[:200]
    print(f"Clips found: {len(files)}  | workers: {a.workers}")
    t0, rows = time.time(), []
    with Pool(a.workers) as pool:
        for i, r in enumerate(pool.imap_unordered(work, files, chunksize=20), 1):
            if r: rows.append(r)
            if i % 500 == 0 or i == len(files):
                print(f"  {i}/{len(files)} clips  ({(time.time()-t0)/60:.1f} min)", flush=True)
    out = os.path.join(HERE, "data", "features_test.csv" if a.test else "features.csv")
    pd.DataFrame(rows).sort_values(["Show", "EpId", "ClipId"]).to_csv(out, index=False)
    print(f"Saved {out}  ({len(rows)} rows, {len(files) - len(rows)} skipped)")


if __name__ == "__main__":
    main()
