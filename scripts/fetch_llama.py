"""Download a llama.cpp release archive and install llama-server into resources/bin."""

import argparse
import platform
import shutil
import stat
import subprocess
import sys
import tarfile
import tempfile
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

LLAMA_VERSION = "b13098"
DEFAULT_CUDA_VERSION = "13.5"
RELEASE_BASE_URL = "https://github.com/ggml-org/llama.cpp/releases/download"
REPO_ROOT = Path(__file__).resolve().parents[1]
BIN_DIR = REPO_ROOT / "src" / "pallm" / "resources" / "bin"


def detect_os() -> str:
    """Return the normalized OS name: 'macos', 'linux', or 'windows'."""
    if sys.platform == "darwin":
        return "macos"
    if sys.platform.startswith("linux"):
        return "linux"
    if sys.platform == "win32":
        return "windows"
    raise RuntimeError(f"Unsupported OS: {sys.platform}")


def default_backend(os_name: str) -> str:
    """Pick the default compute backend for the detected OS."""
    if os_name == "macos":
        return "metal"
    if os_name == "windows":
        return "vulkan"
    return "cpu"


def build_asset_name(os_name: str, backend: str, version: str, cuda_version: str) -> str:
    """Build the llama.cpp GitHub release asset filename for the given OS and backend."""
    arch = "arm64" if platform.machine().lower() in ("arm64", "aarch64") else "x64"

    if os_name == "macos":
        if backend != "metal":
            raise ValueError(f"Unsupported backend for macOS: {backend!r} (expected 'metal').")
        return f"llama-{version}-bin-macos-{arch}.tar.gz"

    if os_name == "linux":
        if backend == "cpu":
            return f"llama-{version}-bin-ubuntu-x64.tar.gz"
        if backend == "vulkan":
            return f"llama-{version}-bin-ubuntu-vulkan-x64.tar.gz"
        if backend == "cuda":
            return f"llama-{version}-bin-ubuntu-cuda-{cuda_version}-x64.tar.gz"
        raise ValueError(f"Unsupported backend for Linux: {backend!r} (expected 'cpu', 'vulkan', or 'cuda').")

    if os_name == "windows":
        if backend == "cpu":
            return f"llama-{version}-bin-win-cpu-x64.zip"
        if backend == "vulkan":
            return f"llama-{version}-bin-win-vulkan-x64.zip"
        if backend == "cuda":
            return f"llama-{version}-bin-win-cuda-{cuda_version}-x64.zip"
        raise ValueError(f"Unsupported backend for Windows: {backend!r} (expected 'cpu', 'vulkan', or 'cuda').")

    raise RuntimeError(f"Unsupported OS: {os_name}")


def should_install(path: Path, os_name: str) -> bool:
    """Return True for llama-server and its runtime shared libraries/shaders."""
    if not (path.is_file() or path.is_symlink()):
        return False
    name = path.name
    if os_name == "macos":
        return name == "llama-server" or name.endswith(".dylib") or name.endswith(".metal")
    if os_name == "linux":
        return name == "llama-server" or name.endswith(".so") or ".so." in name
    if os_name == "windows":
        return name == "llama-server.exe" or name.endswith(".dll")
    return False


def extract_archive(archive_path: Path, extract_dir: Path) -> None:
    """Extract a .tar.gz or .zip archive into extract_dir."""
    if archive_path.name.endswith(".zip"):
        with zipfile.ZipFile(archive_path, "r") as zf:
            zf.extractall(extract_dir)
    else:
        with tarfile.open(archive_path, "r:gz") as tar:
            tar.extractall(extract_dir, filter="data")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Download and install llama-server into src/pallm/resources/bin.")
    parser.add_argument("--version", default=LLAMA_VERSION, help=f"llama.cpp release tag (default: {LLAMA_VERSION})")
    parser.add_argument(
        "--backend",
        choices=("cpu", "vulkan", "cuda", "metal"),
        default=None,
        help="Compute backend (defaults: macOS=metal, Windows=vulkan, Linux=cpu).",
    )
    parser.add_argument(
        "--cuda-version",
        default=DEFAULT_CUDA_VERSION,
        help=f"CUDA version suffix when --backend cuda is used (default: {DEFAULT_CUDA_VERSION}).",
    )
    parser.add_argument("--url", default=None, help="Explicit archive URL override (skips auto-constructed URL).")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    os_name = detect_os()
    backend = args.backend or default_backend(os_name)

    if args.url:
        archive_url = args.url
        asset_name = Path(args.url).name
    else:
        asset_name = build_asset_name(os_name, backend, args.version, args.cuda_version)
        archive_url = f"{RELEASE_BASE_URL}/{args.version}/{asset_name}"

    binary_name = "llama-server.exe" if os_name == "windows" else "llama-server"

    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        archive_path = tmp_path / asset_name
        extract_dir = tmp_path / "extracted"

        print(f"Detected OS: {os_name} (backend: {backend})")
        print(f"Downloading {archive_url} ...")
        try:
            urllib.request.urlretrieve(archive_url, archive_path)
        except urllib.error.HTTPError as exc:
            raise SystemExit(
                f"Failed to download {archive_url} (HTTP {exc.code}). "
                f"Check available assets on the release page or pass --url / --cuda-version."
            ) from exc

        print("Extracting archive ...")
        extract_archive(archive_path, extract_dir)

        files = [p for p in extract_dir.rglob("*") if should_install(p, os_name)]
        if not any(p.name == binary_name for p in files):
            raise FileNotFoundError(f"{binary_name} was not found inside the downloaded archive.")

        if BIN_DIR.exists():
            shutil.rmtree(BIN_DIR)
        BIN_DIR.mkdir(parents=True, exist_ok=True)

        for src in files:
            dst = BIN_DIR / src.name
            if dst.exists() or dst.is_symlink():
                dst.unlink()
            shutil.copy2(src, dst, follow_symlinks=False)

        if os_name != "windows":
            server_bin = BIN_DIR / binary_name
            server_bin.chmod(server_bin.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)

        if os_name == "macos":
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
