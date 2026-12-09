"""
SEP-28k: download each podcast episode, convert to 16 kHz mono WAV,
cut it into the labelled 3-second clips, then delete the big episode file.

Run (Anaconda Prompt, inside this folder):
    pip install pandas numpy scipy imageio-ffmpeg
    python 01_download_and_cut.py --test      # try 2 episodes first
    python 01_download_and_cut.py             # all 385 episodes (run overnight)
    python 01_download_and_cut.py --out D:\SEP28k_clips   # save clips on drive D

It is safe to stop and restart: finished episodes are skipped.
Results:
    clips/<Show>/<EpId>/<Show>_<EpId>_<ClipId>.wav
    data/download_log.csv   (one row per episode: ok / dead / error)
"""
import argparse, csv, os, subprocess, sys, tempfile, threading, time, urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np
import pandas as pd
from scipy.io import wavfile
import imageio_ffmpeg

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")
CLIPS = os.path.join(HERE, "clips")
LOG = os.path.join(DATA, "download_log.csv")
FFMPEG = imageio_ffmpeg.get_ffmpeg_exe()
lock = threading.Lock()


def load_tables():
    eps = pd.read_csv(os.path.join(DATA, "SEP-28k_episodes.csv"), header=None,
                      names=["podcast", "title", "url", "Show", "EpId"], skipinitialspace=True)
    lab = pd.read_csv(os.path.join(DATA, "SEP-28k_labels.csv"), skipinitialspace=True)
    for d in (eps, lab):
        d["Show"] = d["Show"].astype(str).str.strip()
    return eps, lab


def done_episodes():
    if not os.path.exists(LOG):
        return set()
    log = pd.read_csv(LOG)
    return set(zip(log.Show, log.EpId.astype(int))) if len(log) else set()


def write_log(row):
    with lock:
        new = not os.path.exists(LOG)
        with open(LOG, "a", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=["Show", "EpId", "status", "clips", "url", "note"])
            if new:
                w.writeheader()
            w.writerow(row)


def download(url, path):
    last = None
    for u in [url, url.replace("http://", "https://", 1)]:
        try:
            req = urllib.request.Request(u, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=60) as r, open(path, "wb") as f:
                while True:
                    chunk = r.read(1 << 20)
                    if not chunk:
                        break
                    f.write(chunk)
            if os.path.getsize(path) > 100_000:      # real audio, not an error page
                return
            last = "file too small"
        except Exception as e:
            last = str(e)[:120]
    raise RuntimeError(last)


def process(ep, clips_of_ep):
    show, epid, url = ep.Show, int(ep.EpId), ep.url
    out_dir = os.path.join(CLIPS, show, str(epid))
    with tempfile.TemporaryDirectory() as tmp:
        raw, wav = os.path.join(tmp, "raw"), os.path.join(tmp, "ep.wav")
        try:
            download(url, raw)
        except Exception as e:
            write_log(dict(Show=show, EpId=epid, status="dead", clips=0, url=url, note=str(e)))
            return "dead"
        r = subprocess.run([FFMPEG, "-y", "-loglevel", "error", "-i", raw,
                            "-ac", "1", "-ar", "16000", wav], capture_output=True)
        if r.returncode != 0:
            write_log(dict(Show=show, EpId=epid, status="error", clips=0, url=url,
                           note="ffmpeg: " + r.stderr.decode(errors="ignore")[:100]))
            return "error"
        sr, audio = wavfile.read(wav)
        os.makedirs(out_dir, exist_ok=True)
        n = 0
        for c in clips_of_ep.itertuples():
            if c.Stop <= len(audio):
                wavfile.write(os.path.join(out_dir, f"{show}_{epid}_{c.ClipId}.wav"),
                              sr, audio[c.Start:c.Stop])
                n += 1
        write_log(dict(Show=show, EpId=epid, status="ok", clips=n, url=url,
                       note=f"{len(clips_of_ep) - n} clips beyond end of audio" if n < len(clips_of_ep) else ""))
        return "ok"


def main():
    global CLIPS
    ap = argparse.ArgumentParser()
    ap.add_argument("--test", action="store_true", help="only 2 episodes")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", default=CLIPS, help=r"where to save clips, e.g. D:\SEP28k_clips")
    a = ap.parse_args()
    CLIPS = a.out
    print("Saving clips to:", CLIPS)

    eps, lab = load_tables()
    done = done_episodes()
    todo = [e for e in eps.itertuples() if (e.Show, int(e.EpId)) not in done]
    if a.test:
        todo = todo[:2]
    groups = {k: g for k, g in lab.groupby(["Show", "EpId"])}
    print(f"Episodes to process: {len(todo)}  (already done: {len(done)})")

    t0, counts = time.time(), {"ok": 0, "dead": 0, "error": 0}
    with ThreadPoolExecutor(a.workers) as pool:
        futs = {pool.submit(process, e, groups.get((e.Show, int(e.EpId)), lab.iloc[0:0])): e for e in todo}
        for i, f in enumerate(as_completed(futs), 1):
            e = futs[f]
            try:
                res = f.result()
            except Exception as ex:
                res = "error"
                write_log(dict(Show=e.Show, EpId=int(e.EpId), status="error", clips=0, url=e.url, note=str(ex)[:120]))
            counts[res] += 1
            print(f"[{i}/{len(todo)}] {e.Show} ep {e.EpId}: {res}   "
                  f"(ok {counts['ok']}, dead {counts['dead']}, error {counts['error']}, "
                  f"{(time.time() - t0) / 60:.1f} min)", flush=True)

    log = pd.read_csv(LOG)
    print("\nSUMMARY by podcast:")
    print(log.groupby(["Show", "status"]).clips.agg(["count", "sum"]).rename(columns={"count": "episodes", "sum": "clips"}))
    print(f"\nTotal clips saved: {int(log.clips.sum())} of {len(lab)}")


if __name__ == "__main__":
    main()
