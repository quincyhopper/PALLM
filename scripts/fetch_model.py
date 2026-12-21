"""Download the 4-bit Qwen4-35B GGUF model into the Hugging Face cache if missing."""

import argparse
import os
from pathlib import Path

from huggingface_hub import snapshot_download

REPO_ID = "unsloth/Qwen4-35B-A3B-GGUF"
QUANT_PATTERN = "*Q4_K_M*.gguf"
IGNORE_PATTERNS = ["MTP/*", "*dflash*", "*mmproj*"]
DEFAULT_HF_HOME = Path.home() / ".cache" / "huggingface"


def find_cached_model(hub_dir: Path, repo_id: str, pattern: str) -> list[Path]:
    """Return any cached model files matching pattern inside hub_dir.

    Returns:
        Sorted list of matching file paths.
    """
    repo_dir = f"models--{repo_id.replace('/', '--')}"
    return sorted(
        p
        for p in hub_dir.glob(f"{repo_dir}/snapshots/**/{pattern}")
        if "MTP" not in p.parts and not p.name.startswith(("dflash", "mmproj"))
    )


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments.

    Returns:
        Parsed argument namespace.
    """
    parser = argparse.ArgumentParser(description="Download Qwen4-35B (Q4_K_M) into the Hugging Face cache.")
    parser.add_argument(
        "--hf-home",
        type=Path,
        default=Path(os.environ.get("HF_HOME", DEFAULT_HF_HOME)),
        help=f"Hugging Face cache directory (default: $HF_HOME or {DEFAULT_HF_HOME}).",
    )
    return parser.parse_args()


def main() -> None:
    """Check for the cached model and download it if not present."""
    args = parse_args()
    hub_dir = args.hf_home / "hub"

    existing = find_cached_model(hub_dir, REPO_ID, QUANT_PATTERN)
    if existing:
        print(f"Model already exists in {hub_dir}:")
        for path in existing:
            print(f"  - {path}")
        return

    print(f"Downloading {REPO_ID} ({QUANT_PATTERN}) to {hub_dir} ...")
    snapshot_dir = Path(
        snapshot_download(
            repo_id=REPO_ID,
            allow_patterns=QUANT_PATTERN,
            ignore_patterns=IGNORE_PATTERNS,
            cache_dir=hub_dir,
        )
    )
    print(f"Downloaded to {snapshot_dir}")


if __name__ == "__main__":
    main()
