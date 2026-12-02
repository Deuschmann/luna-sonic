"""Fetch paired ego RGB and action tables for a fixed nine-task HMG pilot."""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
from pathlib import Path
import shutil
import sys
import time
from urllib.request import urlopen


REVISION = 'acf6b53853dd0199bf852286ca68067cc37472ff'
DATASET = 'linkenv/humanoidmimicgen-g1-benchmark'
EPISODES = {'train': (0, 12, 24, 48, 72, 96), 'val': (36, 84), 'test': (60, 108)}


def fetch(url, destination):
    if destination.is_file() and destination.stat().st_size:
        return
    temporary = destination.with_suffix(destination.suffix+'.part')
    for attempt in range(3):
        try:
            with urlopen(url, timeout=25) as source, temporary.open('wb') as output:
                shutil.copyfileobj(source, output)
            temporary.replace(destination)
            return
        except OSError:
            if attempt == 2:
                raise
            time.sleep(2*(attempt+1))


def fetch_pair(root, task, index, local_drill=None):
    destination = root/task
    destination.mkdir(exist_ok=True)
    base = f'https://huggingface.co/datasets/{DATASET}/resolve/{REVISION}/datasets/{task}/shard_000/'
    stem = f'{index:06}'
    files = {'mp4': f'videos/chunk-000/observation.images.ego_view/episode_{stem}.mp4',
             'parquet': f'data/chunk-000/episode_{stem}.parquet'}
    for suffix, name in files.items():
        target = destination/f'{stem}.{suffix}'
        local = local_drill/f'{stem}.{suffix}' if local_drill and task == '05_drill_lift' else None
        if local and local.is_file() and not target.exists():
            shutil.copyfile(local, target)
        else:
            fetch(base+name, target)
    return {'task': task, 'episode': index,
            'sha256': {ext: hashlib.sha256((destination/f'{stem}.{ext}').read_bytes()).hexdigest() for ext in files}}


def main():
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from luna_sonic.sim.hmg_tasks import TASKS

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--reuse-drill', type=Path)
    parser.add_argument('--workers', type=int, choices=range(1,9), default=6)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    pairs = [(task, index) for task in TASKS for split in EPISODES.values() for index in split]
    available, errors = [], []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(fetch_pair, args.output, task, index, args.reuse_drill): (task, index)
                   for task,index in pairs}
        for future in as_completed(futures):
            task, index = futures[future]
            try:
                available.append(future.result())
            except OSError as exc:
                errors.append({'task': task, 'episode': index, 'error': str(exc)[:200]})
                print('Error', task, index, type(exc).__name__, flush=True)
            if (len(available)+len(errors)) % 10 == 0:
                print(f'{len(available)}/{len(pairs)} available, {len(errors)} errors', flush=True)
    manifest = {'dataset': DATASET, 'revision': REVISION, 'shard': 'shard_000', 'splits': EPISODES,
                'pairs': sorted(available, key=lambda row: (row['task'],row['episode'])), 'errors': errors}
    (args.output/'manifest.json').write_text(json.dumps(manifest, indent=2)+'\n')
    return int(bool(errors))


if __name__ == '__main__':
    raise SystemExit(main())
