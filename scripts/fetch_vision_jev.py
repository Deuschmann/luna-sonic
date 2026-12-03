"""Fetch only pinned 0.8B inference artifacts into this project's VLA directory."""
import argparse
import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
SPECS = [
    ('Qwen/Qwen3.5-0.8B', '2fc06364715b967f1860aea9cf38778875588b17', 'base',
     ['*.json', '*.safetensors', '*.jinja', '*.txt', 'README.md', 'LICENSE']),
    ('LMDHQ-0420/vision-jev', 'b42c2f29eb6572f4a2ee31bd99d85d45ae8510c7', 'release',
     ['vision-jev-0.8b/*', 'README.md', 'LICENSE']),
]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check', action='store_true', help='verify local files without network')
    args = parser.parse_args()
    root = ROOT/'models/vision_jev'
    manifest = root/'manifest.json'
    if args.check:
        rows = json.loads(manifest.read_text())
    else:
        from huggingface_hub import snapshot_download
        rows = []
        for repo, revision, name, patterns in SPECS:
            destination = root/name
            snapshot_download(repo_id=repo, revision=revision, allow_patterns=patterns,
                              local_dir=destination, max_workers=2)
            files = [p for p in sorted(destination.rglob('*')) if p.is_file() and '.cache' not in p.parts]
            rows.append(dict(repo=repo, revision=revision,
                             files=[dict(path=str(p.relative_to(root))) for p in files]))
    total = 0
    for row in rows:
        for item in row['files']:
            path = (root/item['path']).resolve()
            if not path.is_relative_to(root.resolve()):
                raise ValueError('Manifest path escapes the model directory')
            h = hashlib.sha256()
            with path.open('rb') as stream:
                for block in iter(lambda: stream.read(1024*1024), b''):
                    h.update(block)
            digest, size = h.hexdigest(), path.stat().st_size
            if args.check and (digest != item['sha256'] or size != item['bytes']):
                raise ValueError(f'Model checksum mismatch: {item["path"]}')
            item.update(sha256=digest, bytes=size)
            total += size
    if not args.check:
        manifest.write_text(json.dumps(rows, indent=2)+'\n')
    print(json.dumps(dict(verified=args.check, bytes=total, manifest=str(manifest))))


if __name__ == '__main__':
    main()
