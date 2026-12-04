"""Download model snapshots into the HF cache and pin each one's resolved revision in configs/revisions.json.

    uv run python scripts/prefetch.py qwen3.6-27b [gemma-4-31b-it ...]      (or: make prefetch MODEL=qwen3.6-27b)

A model already pinned is downloaded at its pin; a new one is pinned to the Hub's current commit. Changing a pin takes
--repin and a new run manifest (models.load reads the pin). Anonymous downloads hit `429 Too Many Requests` on large
repos: put HF_TOKEN in .env. Partial files resume, so a retry only fetches what is missing.
"""

from __future__ import annotations

import argparse
import time
from collections.abc import Callable

from huggingface_hub import HfApi, snapshot_download
from huggingface_hub.errors import HfHubHTTPError

from curveline import io
from curveline.models import MODELS, REVISIONS, revisions

RETRYABLE = (429, 500, 502, 503, 504)
IGNORE = ["*.gguf", "*.pth", "original/*", "*.onnx", "*.msgpack", "*.h5"]  # other formats of the same weights


def with_retries[T](fn: Callable[[], T], what: str, attempts: int = 12, base_s: float = 30.0) -> T:
    for i in range(1, attempts + 1):
        try:
            return fn()
        except HfHubHTTPError as e:
            status = e.response.status_code if e.response is not None else None
            if status not in RETRYABLE or i == attempts:
                raise
            wait = min(base_s * 2 ** (i - 1), 600)
            print(f"   {what}: HTTP {status}, retry {i}/{attempts - 1} in {wait:.0f}s", flush=True)
            time.sleep(wait)
    raise AssertionError("unreachable")


def prefetch(key: str, repin: bool = False) -> str:
    """Download MODELS[key] at its pin (or the Hub's head when unpinned or repin) and record the commit. Returns it."""
    if key not in MODELS:
        raise SystemExit(f"unknown model {key!r}; one of {sorted(MODELS)}")
    repo = MODELS[key].repo
    pins = revisions()
    want = None if repin else pins.get(key)
    sha = with_retries(lambda: HfApi().model_info(repo, revision=want).sha, repo)
    assert sha, f"{repo}: the Hub returned no commit sha"
    with_retries(lambda: snapshot_download(repo, revision=sha, ignore_patterns=IGNORE), repo)
    if pins.get(key) != sha:
        print(f"   {key}: pin {pins.get(key)} -> {sha}", flush=True)
        io.write_json(REVISIONS, dict(sorted({**revisions(), key: sha}.items())))
    print(f"   {key}: {repo}@{sha[:10]} cached", flush=True)
    return sha


def main() -> None:
    parser = argparse.ArgumentParser(description="Download model snapshots and pin their revisions.")
    parser.add_argument("models", nargs="+", help=f"keys of curveline.models.MODELS: {', '.join(MODELS)}")
    parser.add_argument("--repin", action="store_true", help="move an existing pin to the Hub's current commit")
    args = parser.parse_args()
    for key in args.models:
        prefetch(key, repin=args.repin)


if __name__ == "__main__":
    main()
