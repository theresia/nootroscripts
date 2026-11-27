#!/usr/bin/env python3
'''
yt_transcripts.py: fetch YouTube transcripts only. No LLM calls, no Whisper, no audio download.

Writes the same file youtube2llm.py writes, so the --tf workflow still works:
    output/<id>-transcript.txt               plain text, captions joined with spaces (same as youtube2llm.py)
    output/<id>-transcript-timestamped.txt   one caption per line, prefixed with [h:mm:ss]

Usage
    ./yt_transcripts.py mjl_video_ids.txt                 # a file with one video ID or URL per line
    ./yt_transcripts.py 8wquzhWpRAE -ETj3VUhiPM           # IDs on the command line
    ./yt_transcripts.py mjl_video_ids_ko.txt --lang ko    # Korean captions
    ./yt_transcripts.py mjl_video_ids.txt --force         # re-fetch even if the transcript file exists

Later, to run an LLM mode on a fetched transcript:
    ./youtube2llm.py analyse --tf output/<id>-transcript.txt --mode note
'''
import argparse, os, sys, time
from urllib.parse import urlparse, parse_qs
from youtube_transcript_api import YouTubeTranscriptApi

def extract_video_id(s):
    s = s.strip()
    if s.startswith('http'):
        u = urlparse(s)
        if 'youtu.be' in u.netloc:
            return u.path.lstrip('/')
        if '/shorts/' in u.path or '/live/' in u.path:
            return u.path.rstrip('/').split('/')[-1]
        return parse_qs(u.query).get('v', [None])[0]
    return s

def ts(sec):
    sec = int(sec); h, m, s = sec // 3600, sec % 3600 // 60, sec % 60
    return f'{h}:{m:02d}:{s:02d}' if h else f'{m}:{s:02d}'

def main():
    p = argparse.ArgumentParser(description='fetch YouTube transcripts only (no LLM)')
    p.add_argument('items', nargs='+', help='video IDs/URLs, or text files with one per line')
    p.add_argument('--lang', default='en', help='caption language code (default: en)')
    p.add_argument('--out', default='output', help='output folder (default: output)')
    p.add_argument('--force', action='store_true', help='re-fetch even if the transcript file exists')
    p.add_argument('--sleep', type=float, default=2.0, help='seconds to wait between videos (default: 2)')
    a = p.parse_args()

    ids = []
    for it in a.items:
        if os.path.isfile(it):
            ids += [l.strip() for l in open(it) if l.strip() and not l.startswith('#')]
        else:
            ids.append(it)
    ids = [extract_video_id(i) for i in ids]
    os.makedirs(a.out, exist_ok=True)
    api = YouTubeTranscriptApi()
    ok, skipped, failed = [], [], []

    for n, vid in enumerate(ids, 1):
        plain = os.path.join(a.out, f'{vid}-transcript.txt')
        if os.path.exists(plain) and not a.force:
            print(f'[{n}/{len(ids)}] {vid}: already have it, skipping'); skipped.append(vid); continue
        try:
            tl = api.list(vid)
            available = [f'{t.language_code}{"" if t.is_generated else " (manual)"}' for t in tl]
            t = tl.find_transcript([a.lang])
            snippets = t.fetch().snippets
            with open(plain, 'w') as f:
                f.write(' '.join(s.text.replace(chr(10), ' ') for s in snippets))
            with open(os.path.join(a.out, f'{vid}-transcript-timestamped.txt'), 'w') as f:
                f.write('\n'.join(f'[{ts(s.start)}] {s.text.replace(chr(10), " ")}' for s in snippets) + '\n')
            kind = 'auto-generated' if t.is_generated else 'manual'
            print(f'[{n}/{len(ids)}] {vid}: OK, {len(snippets)} lines, {t.language_code} {kind}')
            ok.append(vid)
        except Exception as e:
            msg = str(e).strip().split('\n')[0][:200]
            extra = f' | available: {", ".join(available)}' if 'available' in locals() and available else ''
            print(f'[{n}/{len(ids)}] {vid}: FAILED, {type(e).__name__}: {msg}{extra}')
            failed.append(vid)
        available = []
        if n < len(ids):
            time.sleep(a.sleep)

    print(f'\nDone. {len(ok)} fetched, {len(skipped)} skipped, {len(failed)} failed.')
    if failed:
        fn = os.path.join(a.out, '_failed_transcript_ids.txt')
        with open(fn, 'w') as f:
            f.write('\n'.join(failed) + '\n')
        print(f'Failed IDs written to {fn} (retry with --lang, or check the video has captions).')

if __name__ == '__main__':
    main()
