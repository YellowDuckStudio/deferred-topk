"""Obtain the exact local checkpoints. This script never prints a credential or ships weights."""
import argparse, hashlib, json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def verify(p, meta):
    if p.stat().st_size != meta["size"]:
        raise ValueError(f"Unexpected size {p.name}")
    if "lfs" in meta:
        with p.open("rb") as f:
            h = hashlib.file_digest(f, "sha256").hexdigest()
        if h != meta["lfs"]["sha256"]:
            raise ValueError(f"Unexpected checksum {p.name}")
    else:
        digest = hashlib.sha1(f"blob {p.stat().st_size}\0".encode() + p.read_bytes()).hexdigest()
        if digest != meta["blobId"]:
            raise ValueError(f"Unexpected Git object {p.name}")


def fetch(name, local):
    folder = ROOT / "model"
    m = json.loads((ROOT / f"{folder.name}.json").read_text())
    needed = {
        "config.json",
        "model.safetensors",
        "tokenizer.json",
        "tokenizer_config.json",
        "special_tokens_map.json",
        "generation_config.json",
        "tokenizer.model",
        "added_tokens.json",
        "README.md",
        "merges.txt",
        "vocab.json",
    }
    for meta in m["siblings"]:
        f = meta["rfilename"]
        if f not in needed:
            continue
        p = folder / f
        if not p.is_file() and not local:
            from huggingface_hub import hf_hub_download

            hf_hub_download(repo_id=m["id"], filename=f, revision=m["sha"], local_dir=folder)
        verify(p, meta)
        print(m["id"], f, p.stat().st_size, "verified", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("model", choices=["gemma"])
    p.add_argument("--local", action="store_true", help="only check existing files")
    a = p.parse_args()
    fetch(a.model, a.local)
