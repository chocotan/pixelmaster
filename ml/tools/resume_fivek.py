#!/usr/bin/env python3
"""Resume only missing FiveK DNGs after process or machine interruption.

Source is the official MIT server and the saved official filename list. TLS stays
verified. Each successful curl file is checked for a TIFF/DNG header and exact
HTTP Content-Length before atomic publication; old completed files are not fetched
again. This is transport/structure checking, not full RAW rendering qualification.
Run through a DSH managed background job; an advisory lock prevents duplicate writers.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import fcntl
import json
import os
from pathlib import Path
import re
import subprocess
import tempfile
import time
from urllib.parse import quote

TIFF_HEADERS = (b'II*\x00', b'MM\x00*', b'II+\x00', b'MM\x00+')


def atomic_json(path, value):
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix='.', suffix='.json.tmp')
    with os.fdopen(fd, 'w') as f:
        json.dump(value, f, indent=2)
    os.replace(tmp, path)


def header_ok(path):
    if not path.is_file() or path.stat().st_size < 1024:
        return False
    with path.open('rb') as f:
        return f.read(4) in TIFF_HEADERS


def completed(dest, name):
    path = dest / name
    return header_ok(path) and not any(Path(str(path)+suffix).exists()
                                      for suffix in ('.aria2', '.curl.part', '.recovery.part'))


def download_one(dest, name):
    if not re.fullmatch(r'a\d{4}-[^/\\]+\.dng', name):
        raise ValueError('unexpected filename in official list')
    if completed(dest, name):
        return dict(file=name, status='existing')
    out, part = dest/name, dest/(name+'.recovery.part')
    headers = dest/(name+'.recovery.headers')
    started = time.monotonic()
    base = ['curl', '--fail', '--location', '--http1.1', '--retry', '3', '--retry-all-errors',
            '--retry-delay', '10', '--connect-timeout', '25', '--max-time', '900',
            '--silent', '--show-error', '--dump-header', str(headers)]
    url = 'https://data.csail.mit.edu/graphics/fivek/img/dng/'+quote(name, safe='')
    # A preserved recovery partial may be resumed; a server that rejects Range is
    # retried from byte zero in the same temporary file, never as a final artifact.
    for ranged in [True, False]:
        args = base + (['--continue-at', '-'] if ranged else []) + ['--output', str(part), url]
        p = subprocess.run(args, capture_output=True, text=True)
        if p.returncode:
            if ranged and part.exists() and any(t in p.stderr for t in ('byte ranges', '(33)', '(416)')):
                continue
            return dict(file=name, status='failed', error=p.stderr[-800:])
        if not header_ok(part):
            return dict(file=name, status='failed', error='Downloaded file has no valid TIFF/DNG header')
        text = headers.read_text(errors='replace')
        # Only the final response header block describes the downloaded resource.
        blocks = re.split(r'\r?\n\r?\n', text.strip())
        last = next((b for b in reversed(blocks) if b.startswith('HTTP/')), '')
        length_match = re.search(r'(?im)^content-length:\s*(\d+)', last)
        range_match = re.search(r'(?im)^content-range:\s*bytes\s+\d+-\d+/(\d+)', last)
        expected = int(range_match.group(1)) if range_match else int(length_match.group(1)) if length_match else None
        if expected is None or expected != part.stat().st_size:
            return dict(file=name, status='failed', error='Final HTTP length does not match downloaded file',
                        expected_bytes=expected, actual_bytes=part.stat().st_size)
        if part.resolve().parent != dest.resolve() or out.resolve().parent != dest.resolve():
            raise RuntimeError('Unexpected output path')
        os.replace(part, out)
        # Exact checked controls refer to previous terminated downloaders. No active
        # aria2/curl job may own this directory while this recovery lock is held.
        for suffix in ('.aria2', '.curl.part'):
            stale = Path(str(out)+suffix)
            if stale.exists():
                assert stale.resolve().parent == dest.resolve() and stale.name == name+suffix
                stale.unlink()
        return dict(file=name, status='downloaded', bytes=expected,
                    seconds=round(time.monotonic()-started, 2), transport='HTTPS with certificate validation')
    return dict(file=name, status='failed', error='Range and full-download attempts failed')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, default=Path('data/shared/fivek'))
    p.add_argument('--workers', type=int, default=4)
    p.add_argument('--rounds', type=int, default=2)
    a = p.parse_args()
    root = a.root.resolve(); dest = root/'dng'; dest.mkdir(parents=True, exist_ok=True)
    names = (root/'filelist.txt').read_text().splitlines()
    if len(names) != 5000 or len(set(names)) != 5000:
        raise ValueError('Expected the complete 5000-entry saved official source list')
    with (root/'.recovery.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        todo = [name for name in names if not completed(dest, name)]
        state = dict(status='running', total=5000, existing=5000-len(todo), downloaded=0,
                     source='https://data.csail.mit.edu/graphics/fivek/', failures=[])
        report = root/'recovery_status.json'; atomic_json(report, state)
        print(f'FiveK: {state["existing"]}/5000 complete; {len(todo)} missing/partial', flush=True)
        for round_no in range(1, a.rounds+1):
            failed = []
            with ThreadPoolExecutor(max_workers=a.workers) as pool:
                tasks = {pool.submit(download_one, dest, n): n for n in todo}
                for number, future in enumerate(as_completed(tasks), 1):
                    result = future.result()
                    if result['status'] == 'failed':
                        failed.append(result)
                        if len(failed) <= 3: print('FAILED', result, flush=True)
                    elif result['status'] == 'downloaded':
                        state['downloaded'] += 1
                    if number % 10 == 0 or number == len(todo):
                        state.update(round=round_no, processed=number, failures=failed)
                        atomic_json(report, state)
                        print(f'Round{round_no} {number}/{len(todo)} new={state["downloaded"]} failed={len(failed)}', flush=True)
            todo = [x['file'] for x in failed]
            state['failures'] = failed; atomic_json(report, state)
            if not todo: break
            if round_no < a.rounds:
                print('DSH background backoff60s; only failed files retry next round', flush=True); time.sleep(60)
        count = sum(completed(dest, name) for name in names)
        state.update(completed=count, status='complete' if count == 5000 else 'incomplete')
        atomic_json(report, state); print('FiveK recovery result',state['status'],count,'/5000',flush=True)
        return int(count != 5000)


if __name__ == '__main__':
    raise SystemExit(main())
