"""Throwaway spike S2: load the official Maia-3 PyTorch model and its ONNX export.

The PyTorch reference is loaded the way emula's export tool loads it
(github.com/fianchettolab/emula, Tools/maia3_export/export_maia3.py): the
checkpoint pinned by Hugging Face revision and checked by SHA-256, then loaded
strictly into upstream's MAIA3Model, so every weight key must match. The ONNX
files are emula's fp32 exports of the same checkpoints, written to
data/raw/maia3_onnx/ (git-ignored).
"""

from __future__ import annotations

import hashlib
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
ONNX_DIR = REPO / "data" / "raw" / "maia3_onnx"

# Same pins as emula's export tool, so the reference and the export share weights.
CHECKPOINTS = {
    "5m": {
        "alias": "maia3-5m",
        "repo": "UofTCSSLab/Maia3-5M",
        "revision": "b6559de2398d7140b985f28fd2c19fb5e47ddabe",
        "filename": "maia3-5m.pt",
        "sha256": "ba14208b2992d85502f5fb501934abf6aaaeb355e9f3fdf90e326911f562524f",
    },
    "23m": {
        "alias": "maia3-23m",
        "repo": "UofTCSSLab/Maia3-23M",
        "revision": "51a0145a8178046f7de23119160b136672deeb2b",
        "filename": "maia3-23m.pt",
        "sha256": "bce6cd1af5f0399ac7eed33fabb7a6a2ef6193662c2740f262bf93af7bfb3569",
    },
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def model_config(size: str):
    """Maia-3's own architecture preset for this size (history 8, padding, dims)."""
    from maia3.uci import parse_args

    return parse_args(["--model", CHECKPOINTS[size]["alias"], "--device", "cpu"])


def load_torch_model(size: str):
    import torch
    from huggingface_hub import hf_hub_download
    from maia3.models import MAIA3Model

    spec = CHECKPOINTS[size]
    path = Path(hf_hub_download(spec["repo"], spec["filename"], revision=spec["revision"]))
    if sha256_file(path) != spec["sha256"]:
        raise SystemExit(f"{path}: checkpoint SHA-256 does not match the pin")
    cfg = model_config(size)
    state = torch.load(path, map_location="cpu", weights_only=True)
    state = state.get("model_state_dict", state)
    state = {key.replace("smolgen", "gab"): value for key, value in state.items()}
    model = MAIA3Model(cfg)
    model.load_state_dict(state, strict=True)
    return model.eval()


def onnx_path(size: str) -> Path:
    return ONNX_DIR / f"maia3-{size}.onnx"


def load_onnx_session(size: str, threads: int | None = None):
    import onnxruntime as ort

    options = ort.SessionOptions()
    if threads is not None:
        options.intra_op_num_threads = threads
        options.inter_op_num_threads = 1
        options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    return ort.InferenceSession(str(onnx_path(size)), options, providers=["CPUExecutionProvider"])
