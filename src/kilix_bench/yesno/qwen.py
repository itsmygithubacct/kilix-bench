"""The shared Qwen3.5-4B Q4_K_M model offered by the llama.cpp provider."""
import json
from pathlib import Path
import subprocess

ID = "qwen3.5-4b-q4km"
FILE = "Qwen3.5-4B-Q4_K_M.gguf"
MANIFEST = "555b4751e90246426c9b1d98fc5a86966c29cd566da1d770f72d003203366587"
CONTEXT = 32768


def shared(model):
    return str(model) == ID or Path(model).parts[-3:] == ("assets", ID, FILE)


def locate(*, verify):
    """Read metadata for the result record. Require full verification to serve."""
    command = "verify" if verify else "show"
    try:
        result = subprocess.run(["kilix", "models", command, ID], stdin=subprocess.DEVNULL,
                                capture_output=True, check=True, timeout=300 if verify else 10)
        record = json.loads(result.stdout)
        binding = record if verify else record["binding"]
        path = Path(record["root"]) / "assets" / ID / FILE
        if (binding["verified" if verify else "asset_id"] == ID
                and binding["manifest_digest"] == MANIFEST
                and (not verify or record["declared_files_verified"] == 2)
                and path.is_absolute() and not path.is_symlink() and path.is_file()
                and path.stat().st_size == 2_740_937_888):
            return path
    except (OSError, ValueError, TypeError, KeyError, subprocess.SubprocessError):
        pass
    raise RuntimeError(f"Check the shared model. Run kilix models install {ID} in a terminal.")


def command(model, port):
    path = locate(verify=True)
    if str(model) != ID and Path(model) != path:
        raise ValueError("Select the file in the verified Kilix model store.")
    return path, ["kilix", "llama", "serve", "--model-id", ID, "--model", str(path),
                  "--host", "127.0.0.1", "--port", str(port), "--ctx", str(CONTEXT)]
