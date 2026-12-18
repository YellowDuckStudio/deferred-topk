"""Prefix completion on public test sets. The code samples are always plain text."""
import sys
from pathlib import Path
from records import DATA, require, sha


SOURCES = {
    "wiki": (
        "Salesforce/wikitext",
        "b08601e04326c79dfdd32d625aee71d232d685c3",
        "wikitext-2-raw-v1/test-00000-of-00001.parquet",
        "5f1bea067869d04849c0f975a2b29c4ff47d867f484f5010ea5e861eab246d91",
        "text",
    ),
    "mbpp": (
        "google-research-datasets/mbpp",
        "4bb6404fdc6cacfda99d4ac4205087b89d32030c",
        "full/test-00000-of-00001.parquet",
        "566fd53060ffba5766dace1d1e2f4c38906781526de222b0dfbdbc325b696c77",
        "code",
    ),
}
DIR = DATA / "transfer"
COUNT = 128
NINPUT = 32
LIMIT = 32


def source(name, download):
    repo, revision, path, expected, _ = SOURCES[name]
    out = DIR / (name + ".parquet")
    if download and not out.exists():
        from huggingface_hub import hf_hub_download

        data = Path(
            hf_hub_download(repo, path, repo_type="dataset", revision=revision)
        ).read_bytes()
        require(sha(data) == expected, (name, "download hash"))
        out.write_bytes(data)
    require(sha(out.read_bytes()) == expected, (name, "split digest"))
    return out


if __name__ == "__main__":
    DIR.mkdir(parents=True, exist_ok=True)
    if sys.argv[1:] != ["download"]:
        raise SystemExit("Usage: python study/transfer.py download")
    for name in SOURCES:
        source(name, True)
