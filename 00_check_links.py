"""
Check all 385 SEP-28k episode links WITHOUT downloading the audio.
Run (Anaconda Prompt, inside this folder):   python 00_check_links.py
Output: data/sep28k_link_status.csv + a summary table.
"""
import pandas as pd
import requests
from concurrent.futures import ThreadPoolExecutor

df = pd.read_csv("data/SEP-28k_episodes.csv", header=None)
df.columns = ["podcast_title", "episode_slug", "url", "show_tag", "episode_id"]
for col in ["podcast_title", "episode_slug", "url", "show_tag"]:
    df[col] = df[col].astype(str).str.strip()

HEADERS = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"}


def check_link(url):
    try:
        with requests.get(url, headers=HEADERS, allow_redirects=True, stream=True, timeout=20) as r:
            ctype = r.headers.get("Content-Type", "")
            is_audio = ctype.startswith("audio") or "octet-stream" in ctype or "mpeg" in ctype
            ok = r.status_code == 200 and is_audio
            return r.status_code, r.url, ctype, "WORKING" if ok else "BROKEN"
    except requests.RequestException as e:
        return "ERR", str(e)[:150], "", "BROKEN"


with ThreadPoolExecutor(max_workers=15) as ex:
    results = list(ex.map(check_link, df["url"]))

df["http_status"] = [r[0] for r in results]
df["final_url"] = [r[1] for r in results]
df["content_type"] = [r[2] for r in results]
df["status"] = [r[3] for r in results]
df.to_csv("data/sep28k_link_status.csv", index=False)

print(df.groupby(["show_tag", "status"]).size().unstack(fill_value=0))
lab = pd.read_csv("data/SEP-28k_labels.csv", skipinitialspace=True)
working = set(zip(df.loc[df.status == "WORKING", "show_tag"], df.loc[df.status == "WORKING", "episode_id"]))
n = sum((s.strip(), e) in working for s, e in zip(lab.Show, lab.EpId))
print(f"\nClips in WORKING episodes: {n} of {len(lab)} ({n/len(lab):.0%})")
