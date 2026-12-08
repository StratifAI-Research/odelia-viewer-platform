"""
HuggingFace model download and loading logic for MST model
"""

import json
import logging
import os
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from huggingface_hub import hf_hub_download, login
from model_integrity import read_integrity, verify_file, verify_files

logger = logging.getLogger(__name__)

# Configuration
MODEL_PATH = os.getenv("MODEL_PATH", "./mst_model")
HF_TOKEN = os.getenv("HF_TOKEN", None)
HTTP_PROXY = os.getenv("HTTP_PROXY", None)
HTTPS_PROXY = os.getenv("HTTPS_PROXY", None)


def get_proxy_config() -> dict[str, str] | None:
    """Get proxy configuration dict for HuggingFace requests only"""
    proxies = {}
    if HTTP_PROXY:
        proxies["http"] = HTTP_PROXY
        proxies["https"] = HTTPS_PROXY if HTTPS_PROXY else HTTP_PROXY
        logger.info("Using configured proxy for HuggingFace downloads")
    return proxies if proxies else None


def _clear_proxy_settings() -> None:
    # Keep download-only proxies out of subsequent internal PACS requests.
    for name in ("HTTP_PROXY", "http_proxy", "HTTPS_PROXY", "https_proxy"):
        os.environ.pop(name, None)
    logger.info("Proxy settings cleared after download")


def download_model_files() -> dict[str, str]:
    """Verify local artifacts and restore missing or corrupt files from the pinned revision."""
    try:
        integrity = read_integrity(Path(__file__).with_name("model-integrity.json"))
        directory = Path(MODEL_PATH)
        directory.mkdir(parents=True, exist_ok=True)
        files = {}
        needed = {}
        for name, expected in integrity["sha256"].items():
            try:
                files[name] = verify_file(directory / name, expected)
            except (FileNotFoundError, ValueError):
                needed[name] = expected
        if not needed:
            return files

        proxies = get_proxy_config()
        if proxies:
            import huggingface_hub

            huggingface_hub.constants.HF_HUB_OFFLINE = False
            os.environ["HF_HUB_DOWNLOAD_TIMEOUT"] = "120"
            for scheme, proxy in proxies.items():
                os.environ[f"{scheme}_proxy"] = proxy
                os.environ[f"{scheme.upper()}_PROXY"] = proxy
        if HF_TOKEN:
            login(token=HF_TOKEN)

        # Stage on the same filesystem. A failed fetch or check leaves existing files intact.
        with TemporaryDirectory(dir=directory) as temp:
            staged = Path(temp)
            for name, expected in needed.items():
                logger.info("Fetching pinned MST artifact %s", name)
                hf_hub_download(
                    repo_id=integrity["repo_id"],
                    revision=integrity["revision"],
                    filename=name,
                    local_dir=temp,
                    token=HF_TOKEN,
                    force_download=(directory / name).exists(),
                )
                verify_file(staged / name, expected)
            for name in needed:
                target = directory / name
                (staged / name).replace(target)
                files[name] = str(target.absolute())
        return files
    finally:
        _clear_proxy_settings()


def load_model(*, prepare_files: bool = False) -> tuple[Any, Any, dict[str, str]]:
    """
    Load the MST model

    Returns:
        tuple: (model, predict_function, model_info)
    """
    try:
        integrity = read_integrity(Path(__file__).with_name("model-integrity.json"))
        files = (
            download_model_files() if prepare_files else verify_files(Path(MODEL_PATH), integrity)
        )

        # Add model path to Python path to import downloaded modules
        sys.path.insert(0, MODEL_PATH)

        # Use ordinary imports after verifying the downloaded bundle.
        import torch
        from models import MSTRegression
        from predict_attention import run_prediction

        logger.info("Loading MST model from verified local files...")
        config = json.loads(Path(files["model_config.json"]).read_text())
        model = MSTRegression(weights=False, **config.get("hparams", {}))
        state_dict = torch.load(files["state_dict.pt"], map_location="cpu", weights_only=True)
        model.load_state_dict(state_dict, strict=True)
        model.eval()

        logger.info("✓ MST model loaded successfully")

        model_info = {
            "model_name": "ODELIA-AI",
            "architecture": "Vision Transformer",
            "version": "1.0",
            "revision": integrity["revision"],
        }

        return model, run_prediction, model_info

    except Exception as e:
        logger.error(f"Failed to load model: {e}")
        raise


if __name__ == "__main__":
    # Test model download
    logging.basicConfig(level=logging.INFO)
    model, predict_fn, info = load_model(prepare_files=True)
    print(f"Model loaded: {info}")
