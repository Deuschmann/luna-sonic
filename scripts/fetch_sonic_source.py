"""Fetch a pinned, source-only SONIC subset. Never fetches model weights/assets."""
from concurrent.futures import ThreadPoolExecutor
import argparse
import hashlib
import json
from pathlib import Path
from urllib.parse import quote
from urllib.request import urlopen

REPOSITORY = "NVlabs/GR00T-WholeBodyControl"
REVISION = "1e1ec4f5f27e6c3e03048f693bd7c60cce04afda"
FILES = (
    "LICENSE",
    "legal/Apache License - GEAR-SONIC.txt",
    "legal/THIRD-PARTY SOFTWARE NOTICES - GEAR-SONIC.txt",
    "legal/THIRD-PARTY SOFTWARE NOTICES AND ASSET LICENSES - GEAR-SONIC.txt",
    "gear_sonic/__init__.py",
    "gear_sonic/trl/__init__.py",
    "gear_sonic/trl/modules/__init__.py",
    "gear_sonic/trl/modules/actor_critic_modules.py",
    "gear_sonic/trl/modules/base_module.py",
    "gear_sonic/trl/modules/universal_token_modules.py",
    "gear_sonic/trl/utils/__init__.py",
    "gear_sonic/trl/utils/common.py",
    "gear_sonic/trl/utils/rl.py",
    "gear_sonic/utils/__init__.py",
    "gear_sonic/utils/batch_normalizer.py",
    "gear_sonic/utils/running_mean_std.py",
    "gear_sonic/config/actor_critic/mlp.yaml",
    "gear_sonic/config/actor_critic/critics/mlp.yaml",
    "gear_sonic/config/actor_critic/decoders/g1_dyn_mlp.yaml",
    "gear_sonic/config/actor_critic/decoders/g1_kin_mf_mlp.yaml",
    "gear_sonic/config/actor_critic/encoders/g1_mf_mlp.yaml",
    "gear_sonic/config/actor_critic/encoders/smpl_mlp.yaml",
    "gear_sonic/config/actor_critic/encoders/teleop_mlp.yaml",
    "gear_sonic/config/actor_critic/quantizers/fsq.yaml",
    "gear_sonic/config/actor_critic/universal_token/all_mlp_v1.yaml",
    "gear_sonic/config/manager_env/observations/policy/local_dir_hist.yaml",
    "gear_sonic/config/manager_env/observations/tokenizer/unitoken_all_noz.yaml",
)
DESTINATION = Path(__file__).resolve().parents[1] / "third_party" / "sonic"


def fetch(path: str) -> tuple[str, bytes]:
    url = f"https://raw.githubusercontent.com/{REPOSITORY}/{REVISION}/{quote(path)}"
    with urlopen(url, timeout=30) as response:
        data = response.read(1_000_001)
    if len(data) > 1_000_000 or data.startswith(b"version https://git-lfs.github.com/spec/"):
        raise ValueError(f"unexpected non-source artifact: {path}")
    data.decode("utf-8")
    return path, data


def verify() -> None:
    manifest = json.loads((DESTINATION / "SOURCE_MANIFEST.json").read_text())
    if manifest["revision"] != REVISION or {x["path"] for x in manifest["files"]} != set(FILES):
        raise ValueError("manifest does not match pinned source selection")
    for entry in manifest["files"]:
        data = (DESTINATION / entry["path"]).read_bytes()
        if hashlib.sha256(data).hexdigest() != entry["sha256"]:
            raise ValueError(f"source checksum mismatch: {entry['path']}")
    print(f"Verified {len(FILES)} pinned source/config/license files; no weights requested.")


def download() -> None:
    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(fetch, FILES))
    # Validate every destination before any write; preserve local modifications.
    for path, data in results:
        destination = DESTINATION / path
        if destination.exists() and destination.read_bytes() != data:
            raise FileExistsError(f"refusing to overwrite modified source: {path}")
    records = []
    for path, data in results:
        destination = DESTINATION / path
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(data)
        records.append({"path": path, "bytes": len(data),
                        "sha256": hashlib.sha256(data).hexdigest(),
                        "source": f"https://github.com/{REPOSITORY}/blob/{REVISION}/{quote(path)}"})
    manifest = {"repository": f"https://github.com/{REPOSITORY}",
                "revision": REVISION, "selection": "model source, structure configs, licenses",
                "weights_downloaded": False, "files": records}
    (DESTINATION / "SOURCE_MANIFEST.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    verify()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="verify local files without network")
    args = parser.parse_args()
    verify() if args.check else download()
