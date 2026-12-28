"""Download the selected P3 inference checkpoint and check every file against the course archive."""
import argparse
import hashlib
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DEST = ROOT / "checkpoints/course-a-pi0-stage2-P3"
SPEC = ROOT / "report/evidence/main/P3.json"
REPO = "funny-ice/ML-Final-Project-WidowX-VLA-Pi0-P3"
REVISION = "07a7284a68472dfab120df7c6326d2f094c56ff2"


def verify(folder, files):
    for name, item in files.items():
        path = folder / name
        if not path.is_file() or path.stat().st_size != item["bytes"]:
            raise ValueError(f"Missing file or unexpected size for {name}")
        h = hashlib.sha256()
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
                h.update(block)
        if h.hexdigest() != item["sha256"]:
            raise ValueError(f"SHA-256 mismatch for {name}")
        print(f"Verified {name}  {h.hexdigest()}", flush=True)


def download(dest, files):
    if dest.exists() or dest.is_symlink():
        # Never overwrite a training run, even if its name matches the published version.
        verify(dest, files)
        return
    for key in ["HTTP_PROXY","HTTPS_PROXY","ALL_PROXY","http_proxy","https_proxy","all_proxy"]:
        os.environ.pop(key, None)
    os.environ.update(NO_PROXY="*", no_proxy="*", HF_HUB_DISABLE_XET="1")
    from huggingface_hub import snapshot_download
    dest.parent.mkdir(parents=True, exist_ok=True)
    temp = dest.with_name(dest.name + ".partial-" + REVISION[:12])
    if temp.is_symlink():
        raise ValueError("Unexpected symlink for the temporary directory")
    snapshot_download(REPO, revision=REVISION, local_dir=temp, token=False,
                      allow_patterns=sorted(files), max_workers=4)
    verify(temp, files)
    if dest.exists() or dest.is_symlink():
        raise FileExistsError("Another run created the destination while downloading")
    temp.rename(dest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=DEST)
    parser.add_argument("--check-only", action="store_true", help="Check an existing local copy offline")
    opts = parser.parse_args()
    source = json.loads(SPEC.read_text(encoding="utf-8"))["files"]
    if set(source) != {"config.json", "model.json", "bridge_statistics.json", "model.safetensors"}:
        raise ValueError("Unexpected P3 manifest")
    if opts.check_only:
        verify(opts.directory, source)
    else:
        download(opts.directory, source)
