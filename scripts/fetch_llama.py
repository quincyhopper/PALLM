"""Download llama.cpp release archive and install llama-server into resources/bin."""

import shutil
import stat
import subprocess
import sys
import tarfile
import tempfile
import urllib.request
from pathlib import Path

LLAMA_VERSION = "b13098"
ARCHIVE_URL = (
    f"https://github.com/ggml-org/llama.cpp/releases/download/"
    f"{LLAMA_VERSION}/llama-{LLAMA_VERSION}-bin-macos-arm64.tar.gz"
)
REPO_ROOT = Path(__file__).resolve().parents[1]
BIN_DIR = REPO_ROOT / "src" / "pallm" / "resources" / "bin"


def should_install(path: Path) -> bool:
    """Return True for llama-server and its runtime shared libraries/shaders."""
    if not (path.is_file() or path.is_symlink()):
        return False
    name = path.name
    return name == "llama-server" or name.endswith(".dylib") or name.endswith(".metal")


def main() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        archive_path = tmp_path / "llama.tar.gz"
        extract_dir = tmp_path / "extracted"

        print(f"Downloading {ARCHIVE_URL} ...")
        urllib.request.urlretrieve(ARCHIVE_URL, archive_path)

        print("Extracting archive ...")
        with tarfile.open(archive_path, "r:gz") as tar:
            tar.extractall(extract_dir, filter="data")

        files = [p for p in extract_dir.rglob("*") if should_install(p)]
        if not any(p.name == "llama-server" for p in files):
            raise FileNotFoundError("llama-server was not found inside the downloaded archive.")

        if BIN_DIR.exists():
            shutil.rmtree(BIN_DIR)
        BIN_DIR.mkdir(parents=True, exist_ok=True)

        for src in files:
            dst = BIN_DIR / src.name
            if dst.exists() or dst.is_symlink():
                dst.unlink()
            shutil.copy2(src, dst, follow_symlinks=False)

        server_bin = BIN_DIR / "llama-server"
        server_bin.chmod(server_bin.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)

        if sys.platform == "darwin":
            subprocess.run(
                ["xattr", "-dr", "com.apple.quarantine", str(BIN_DIR)],
                check=False,
                stderr=subprocess.DEVNULL,
            )

        installed = sorted(p.name for p in BIN_DIR.iterdir())
        print(f"Installed {len(installed)} files into {BIN_DIR}:")
        for name in installed:
            print(f"  - {name}")


if __name__ == "__main__":
    main()
