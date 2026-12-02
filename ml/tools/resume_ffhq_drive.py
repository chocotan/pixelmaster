#!/usr/bin/env python3
"""Resume official FFHQ Google Drive image downloads, with per-file error isolation.

Uses the already downloaded official metadata (verified against NVlabs published MD5).
TLS verification stays enabled. Existing PNGs and downloads must match official size
and encoded-file MD5. Files are atomically published only after validation. Failures
remain in a status report and get bounded retry rounds; quota failures are not bypassed.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import html
import json
import os
from pathlib import Path, PurePosixPath
import tempfile
import threading
import time
from urllib.parse import urljoin, urlsplit

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

METADATA_MD5 = '425ae20f06a4da1d4dc0f46d40ba5fd6'
LOCAL = threading.local()


def md5_file(path):
    h = hashlib.md5()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def session():
    if not hasattr(LOCAL, 'session'):
        s = requests.Session()
        retry = Retry(total=3, connect=3, read=3, status=3,
                      status_forcelist=[429, 500, 502, 503, 504],
                      backoff_factor=2, respect_retry_after_header=True)
        s.mount('https://', HTTPAdapter(max_retries=retry))
        LOCAL.session = s
    return LOCAL.session


def save_status(path, state):
    fd, name = tempfile.mkstemp(dir=path.parent, prefix='.ffhq-status-', suffix='.json')
    with os.fdopen(fd, 'w') as f:
        json.dump(state, f, indent=2)
    target = path.resolve()
    if target.parent != path.parent.resolve():
        raise ValueError('Unexpected status target')
    os.replace(name, target)


def image_path(root, spec):
    rel = PurePosixPath(spec['file_path'])
    if rel.is_absolute() or '..' in rel.parts or rel.parts[0] != 'images1024x1024':
        raise ValueError('Unsafe image path in metadata')
    path = root.joinpath(*rel.parts)
    if not path.resolve().is_relative_to((root / 'images1024x1024').resolve()):
        raise ValueError('Image outside selected output')
    return path


def fetch(root, spec):
    path = image_path(root, spec)
    try:
        if (path.is_file() and path.stat().st_size == spec['file_size']
                and md5_file(path) == spec['file_md5']):
            return 'verified-existing', None
        path.parent.mkdir(parents=True, exist_ok=True)
        url = spec['file_url']
        for attempt in range(3):
            # Confirmation pages are followed only through normal public download links.
            with session().get(url, stream=True, timeout=(30, 90)) as response:
                response.raise_for_status()
                fd, name = tempfile.mkstemp(dir=path.parent, prefix='.' + path.name + '.', suffix='.part')
                h, size = hashlib.md5(), 0
                with os.fdopen(fd, 'wb') as f:
                    for chunk in response.iter_content(256 * 1024):
                        if chunk:
                            f.write(chunk); h.update(chunk); size += len(chunk)
                temp = Path(name)
            if size == spec['file_size'] and h.hexdigest() == spec['file_md5']:
                # Both absolute paths were checked and are inside the intended output folder.
                if temp.resolve().parent != path.resolve().parent:
                    raise ValueError('Unexpected temporary image path')
                os.replace(temp, path)
                return 'downloaded', None
            if size < 8192:
                data = temp.read_text(errors='replace')
                if 'quota' in data.lower() or 'Too many users' in data:
                    raise RuntimeError('Google Drive file quota exceeded')
                links = [html.unescape(link) for link in data.split('"') if 'export=download' in link]
                if len(links) == 1:
                    candidate = urljoin(url, links[0])
                    if urlsplit(candidate).hostname not in ('drive.google.com', 'drive.usercontent.google.com'):
                        raise RuntimeError('Unexpected confirmation download host')
                    url = candidate
                    continue
            raise RuntimeError(f'File validation failed (size={size}, MD5={h.hexdigest()})')
        raise RuntimeError('No verified download after public confirmation attempts')
    except (requests.RequestException, OSError, RuntimeError, ValueError) as exc:
        return 'failed', str(exc)[:600]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--root', type=Path, default=Path('data/shared/ffhq/google-drive'))
    ap.add_argument('--workers', type=int, default=12)
    ap.add_argument('--rounds', type=int, default=3)
    a = ap.parse_args()
    root = a.root.resolve()
    meta = root / 'ffhq-dataset-v2.json'
    if md5_file(meta) != METADATA_MD5:
        raise RuntimeError('Official FFHQ metadata MD5 does not match NVlabs specification')
    data = json.loads(meta.read_text())
    todo = [item['image'] for item in data.values()]
    state = dict(source='https://github.com/NVlabs/ffhq-dataset', metadata_md5=METADATA_MD5,
                 image_total=len(todo), verified_existing=0, downloaded=0, status='running', failures=[])
    report = root / 'resume_status.json'
    print(f'Official FFHQ resume: {len(todo)} images, verify MD5 before skip; workers={a.workers}', flush=True)
    started = time.monotonic()
    for round_no in range(1, a.rounds + 1):
        failed = []
        print(f'Round {round_no}: {len(todo)} candidates', flush=True)
        with ThreadPoolExecutor(max_workers=a.workers) as pool:
            futures = {pool.submit(fetch, root, spec): spec for spec in todo}
            for count, future in enumerate(as_completed(futures), 1):
                spec = futures[future]
                status, error = future.result()
                if status == 'failed':
                    failed.append((spec, error))
                    if len(failed) <= 5: print('File failed:', spec['file_path'], error, flush=True)
                else:
                    state[status.replace('-', '_')] += 1
                if count % 100 == 0 or count == len(todo):
                    state.update(round=round_no, processed_this_round=count,
                                 elapsed_seconds=round(time.monotonic() - started, 1),
                                 failed_this_round=len(failed))
                    save_status(report, state)
                    print(f"{count}/{len(todo)} checked | existing={state['verified_existing']} new={state['downloaded']} failures={len(failed)}", flush=True)
        todo = [spec for spec, _ in failed]
        state['failures'] = [dict(path=spec['file_path'], error=err) for spec, err in failed]
        save_status(report, state)
        if not todo: break
        if round_no < a.rounds:
            print('Retrying only failed images after 60s backoff (DSH background)', flush=True)
            time.sleep(60)
    state['status'] = 'verified-complete' if not todo else 'incomplete'
    save_status(report, state)
    print(json.dumps({k: v for k, v in state.items() if k != 'failures'}, indent=2), flush=True)
    return int(bool(todo))


if __name__ == '__main__':
    raise SystemExit(main())
