import os
import shutil
import socket
import subprocess
import time
from pathlib import Path
from types import TracebackType
from urllib.error import HTTPError, URLError
from urllib.request import urlopen


def resolve_llama_server(server_bin: str | Path | None = None) -> Path:
    """Resolve the path to the llama-server executable.

    Args:
        server_bin: optionally explicit path to the llama-server binary.

    Returns:
        Path to the llama-server executable.

    Raises:
        FileNotFoundError: if no llama-server binary can be found.
    """
    if server_bin:
        return Path(server_bin)

    # For override via shell
    if env_path := os.environ.get("LLAMA_SERVER"):
        return Path(env_path)

    bundled = Path(__file__).resolve().parents[1] / "resources" / "bin" / "llama-server"
    if bundled.exists():
        return bundled

    if found := shutil.which("llama-server"):
        return Path(found)

    raise FileNotFoundError("Could not find llama-server binary")


def find_free_port() -> int:
    """Find a free port."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class LlamaServer:
    """Class for managing the Llama.cpp server."""

    def __init__(
        self,
        model_path: str | Path,
        host: str = "127.0.0.1",
        port: int = 8080,
        alias: str = "local-model",
        n_gpu_layers: str | int = "all",
        startup_timeout: float = 120.0,
        extra_args: list[str] | None = None,
    ) -> None:
        self.model_path = Path(model_path)
        self.host = host
        self.port = port
        self.alias = alias
        self.n_gpu_layers = str(n_gpu_layers)
        self.startup_timeout = startup_timeout
        self.extra_args = extra_args or []
        self._process: subprocess.Popen | None = None

    @property
    def base_url(self) -> str:
        """The base URL."""
        return f"http://{self.host}:{self.port}"

    @property
    def api_url(self) -> str:
        """OpenAI-compatible base URL for LLMClient."""
        return f"{self.base_url}/v1"

    @property
    def is_running(self) -> bool:
        """True if server is running."""
        return self._process is not None and self._process.poll() is None

    def is_healthy(self, timeout: float = 2.0) -> bool:
        """Idek what this does.

        Returns:
            something.
        """
        try:
            with urlopen(f"{self.base_url}/health", timeout=timeout) as response:
                return response.status == 200
        except URLError, HTTPError:
            return False

    def _build_command(self) -> list[str]:
        """Build command to start the llama server.

        Returns:
            command.
        """
        return [
            str(resolve_llama_server()),
            "--model",
            str(self.model_path),
            "--host",
            self.host,
            "--port",
            str(self.port),
            "--n-gpu-layers",
            self.n_gpu_layers,
            "--alias",
            self.alias,
            *self.extra_args,
        ]

    def _wait_until_ready(self) -> None:
        deadline = time.monotonic() + self.startup_timeout
        while time.monotonic() < deadline:
            if not self.is_running:
                raise RuntimeError(
                    f"llama-server exited unexpectedly with code {self._process.returncode if self._process is not None else 'UNKNOWN'}"
                )
            if self.is_healthy():
                return
            time.sleep(1.0)
        raise TimeoutError(f"Model failed to load within {self.startup_timeout} seconds.")

    def start(self) -> None:
        """Launch llama-server subprocess and wait until it is ready.

        Raises:
            FileNotFoundError: if model file does not exist.
        """
        if self.is_running:
            return
        if not self.model_path.exists():
            raise FileNotFoundError(f"Model file not found: {self.model_path}")

        self._process = subprocess.Popen(self._build_command())
        try:
            self._wait_until_ready()
        except Exception:
            self.stop()
            raise

    def stop(self, timeout: float = 10.0) -> None:
        """Shut down the llama-server subprocess if it is still running."""
        if self._process is None:
            return

        if self._process.poll() is None:
            self._process.terminate()
            try:
                self._process.wait(timeout=timeout)
            except subprocess.TimeoutExpired:
                self._process.kill()
                self._process.wait()

        self._process = None

    def __enter__(self) -> "LlamaServer":
        self.start()
        return self

    def __exit__(
        self, exc_type: type[BaseException] | None, exc_val: BaseException | None, exc_tb: TracebackType | None
    ) -> None:
        self.stop()
