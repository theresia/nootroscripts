#!/usr/bin/env python3
'''
url2md_plain.py: fallback for url2md.py when pyppeteer rendering fails
("Protocol error Target.detachFromTarget: Target closed").

No headless browser. For each URL it:
  1. fetches the plain HTML with requests (most article pages don't need JavaScript), and
  2. if that fails or gives too little text, retries through the Zyte API (browserHtml),
     when ZYTE_API_KEY is set. Use --zyte to go straight to Zyte for every URL.

Output matches url2md.py: same slug rule, same "Downloaded from:" header,
saved to output/mds/<list name>/ when --ul is used (or output/mds/<host>/ for a single --url).

Usage
    ./url2md_plain.py --ul mjl_article_urls.txt
    ./url2md_plain.py --url https://therumpus.net/2026/09/30/learned-wisdom-a-conversation-with-min-jin-lee/
    ./url2md_plain.py --ul mjl_article_urls.txt --zyte      # use Zyte for everything
    ./url2md_plain.py --ul mjl_article_urls.txt --redo      # overwrite existing .md files
'''
import os, argparse, time
from pathlib import Path
from urllib.parse import urlparse, parse_qs
import requests, html2text

UA = 'Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36'
MIN_TEXT = 1500  # below this many characters of markdown, treat the page as not really fetched

def slug_for(url):
    pu = urlparse(url)
    segs = [s for s in pu.path.split('/') if s]
    slug = segs[-1] if segs else pu.netloc
    if pu.query:
        for k, v in {k: v[0] for k, v in parse_qs(pu.query).items()}.items():
            slug += k + v.replace('/', '').replace(':', '').replace(',', '').replace(' ', '')
    return slug

def fetch_plain(url, timeout):
    r = requests.get(url, headers={'user-agent': UA, 'accept-language': 'en-US,en;q=0.9'}, timeout=timeout)
    r.raise_for_status()
    r.encoding = r.apparent_encoding or r.encoding
    return r.text

def fetch_zyte(url, key, timeout):
    r = requests.post('https://api.zyte.com/v1/extract', auth=(key, ''), json={'url': url, 'browserHtml': True}, timeout=max(timeout, 120))
    r.raise_for_status()
    return r.json()['browserHtml']

def main():
    p = argparse.ArgumentParser(description='get markdown for urls without a headless browser')
    p.add_argument('--url', type=str, help="url you'd like to markdown")
    p.add_argument('--ul', type=str, help='path to url list, one url per line')
    p.add_argument('--output_dir', type=str, help='dir to save the output files in')
    p.add_argument('--redo', action='store_true', help='overwrite existing md files')
    p.add_argument('--zyte', action='store_true', help='use the Zyte API for every url')
    p.add_argument('--timeout', type=int, default=30, help='seconds per plain request (default 30)')
    a = p.parse_args()

    urls = []
    if a.ul:
        urls += [l.strip() for l in open(a.ul) if l.strip()]
    if a.url:
        urls.append(a.url)
    if not urls:
        p.error('give --url or --ul')

    conv = html2text.HTML2Text(); conv.body_width = 0
    key = os.getenv('ZYTE_API_KEY')
    ok, skipped, failed = [], [], []

    for n, url in enumerate(urls, 1):
        out_dir = a.output_dir or ('output/mds/' + (Path(a.ul).stem if a.ul else urlparse(url).netloc))
        os.makedirs(out_dir, exist_ok=True)
        fn = os.path.join(out_dir, slug_for(url) + '.md')
        if os.path.exists(fn) and not a.redo:
            print(f'[{n}/{len(urls)}] exists, skipping: {fn}'); skipped.append(url); continue
        md, how, err = '', '', ''
        if not a.zyte:
            try:
                md = conv.handle(fetch_plain(url, a.timeout)); how = 'plain'
            except Exception as e:
                err = f'{type(e).__name__}: {str(e)[:150]}'
        if (a.zyte or len(md) < MIN_TEXT) and key:
            try:
                md = conv.handle(fetch_zyte(url, key, a.timeout)); how = 'zyte'
            except Exception as e:
                err += f' | zyte {type(e).__name__}: {str(e)[:150]}'
        if len(md) < MIN_TEXT:
            print(f'[{n}/{len(urls)}] FAILED ({len(md)} chars{"; " + err if err else ""}): {url}')
            failed.append(url)
        else:
            with open(fn, 'w', encoding='utf-8') as f:
                f.write('Downloaded from: ' + url + '\nFetched via: ' + how + '\n\n---\n\n' + md)
            print(f'[{n}/{len(urls)}] OK via {how}, {len(md)} chars: {fn}')
            ok.append(url)
        if n < len(urls):
            time.sleep(1)

    print(f'\nDone. {len(ok)} saved, {len(skipped)} skipped, {len(failed)} failed.')
    if failed:
        if not key:
            print('Tip: set ZYTE_API_KEY to retry the failed ones through the Zyte API.')
        print('Failed:\n' + '\n'.join(failed))

if __name__ == '__main__':
    main()
