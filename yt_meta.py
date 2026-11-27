#!/usr/bin/env python3
"""Fetch YouTube metadata (no video, no transcript, no LLM) into a TSV.

Usage:  python yt_meta.py mjl_all_video_ids.txt -o mjl_video_meta.tsv
Needs:  pip install yt-dlp
Re-running skips IDs already in the output file (use --force to refetch).
"""
import argparse, csv, os, sys, time
from yt_dlp import YoutubeDL

COLS = ["id", "upload_date", "title", "channel", "duration_min", "description"]

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ids_file")
    ap.add_argument("-o", "--out", default="video_meta.tsv")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--sleep", type=float, default=1.0)
    a = ap.parse_args()
    ids = [l.strip() for l in open(a.ids_file) if l.strip() and not l.startswith("#")]
    done = set()
    if os.path.exists(a.out) and not a.force:
        done = {r["id"] for r in csv.DictReader(open(a.out), delimiter="\t")}
    new = not os.path.exists(a.out) or a.force
    f = open(a.out, "w" if a.force else "a", newline="")
    w = csv.DictWriter(f, COLS, delimiter="\t")
    if new: w.writeheader()
    failed = []
    with YoutubeDL({"quiet": True, "skip_download": True, "no_warnings": True}) as ydl:
        for i, vid in enumerate(ids, 1):
            if vid in done: continue
            try:
                info = ydl.extract_info(f"https://www.youtube.com/watch?v={vid}", download=False)
                d = info.get("upload_date") or ""
                w.writerow({"id": vid,
                    "upload_date": f"{d[:4]}-{d[4:6]}-{d[6:]}" if d else "",
                    "title": info.get("title", ""),
                    "channel": info.get("channel") or info.get("uploader", ""),
                    "duration_min": round((info.get("duration") or 0) / 60),
                    "description": (info.get("description") or "").replace("\t", " ").replace("\n", " ")[:600]})
                f.flush(); print(f"[{i}/{len(ids)}] {vid} {d}")
            except Exception as e:
                failed.append(vid); print(f"[{i}/{len(ids)}] {vid} FAILED: {str(e)[:100]}", file=sys.stderr)
            time.sleep(a.sleep)
    if failed:
        open(a.out + ".failed.txt", "w").write("\n".join(failed) + "\n")
        print(f"{len(failed)} failed, listed in {a.out}.failed.txt")

if __name__ == "__main__":
    main()
