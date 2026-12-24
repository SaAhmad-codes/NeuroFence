"""
neurofence.sandbox
==================

Model Sandbox — load multi-gigabyte `.safetensors` models for inspection
*without executing arbitrary code* and *without any network access*.

Threat model
------------
A downloaded model directory may contain attacker-supplied files:

* `pytorch_model.bin` / `*.pt` / `*.pkl`  → pickle payloads: **arbitrary code
  execution on load**.  NeuroFence refuses these by default.
* `config.json` with an `auto_map` entry → HuggingFace `trust_remote_code`
  would import and run attacker Python.  NeuroFence refuses these too.
* tokenizer files pointing to remote code → refused.
* network callbacks / telemetry       → disabled via offline environment
  variables set *before* transformers is imported.

What we enforce
---------------
1. `HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`, `HF_HUB_DISABLE_TELEMETRY=1`.
2. Only `*.safetensors` weight files are accepted (a pure-tensor format with
   no code path). Pickle-based weights are rejected with a clear error.
3. `trust_remote_code=False`, `local_files_only=True` — always.
4. `auto_map` / custom `model_type` outside an allow-list is rejected.
5. SHA-256 of every weight file is computed and recorded (chain of custody).
6. All loading happens under `torch.inference_mode()` on CPU by default;
   nothing in the model directory is ever imported or executed.

A `Dockerfile` is provided at the repository root to run the whole scanner
inside a network-less container for real enterprise use.
"""

from __future__ import annotations

import hashlib
import json
import os
import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional

SAFE_WEIGHT_EXT = ".safetensors"
PICKLE_EXTS = (".bin", ".pt", ".pth", ".ckpt", ".pkl", ".pickle")

# Architectures we are willing to instantiate from config.json. Anything
# else must be explicitly allowed by the caller (--allow-arch).
KNOWN_ARCHITECTURES = {
    "gpt2", "gpt_neo", "gpt_neox", "gptj",
    "llama", "mistral", "mixtral", "qwen2", "qwen2_moe",
    "gemma", "gemma2", "phi", "phi3",
    "opt", "bloom", "falcon", "mpt", "neox",
    "neurofence-mini",  # our offline demo model
}


class SandboxError(RuntimeError):
    """Raised when a model directory violates the sandbox safety policy."""


def file_sha256(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


@contextmanager
def offline_env():
    """Force every HF library into full offline mode (no telemetry, no hub)."""
    keys = {
        "HF_HUB_OFFLINE": "1",
        "TRANSFORMERS_OFFLINE": "1",
        "HF_DATASETS_OFFLINE": "1",
        "HF_HUB_DISABLE_TELEMETRY": "1",
        "DO_NOT_TRACK": "1",
    }
    old = {k: os.environ.get(k) for k in keys}
    os.environ.update(keys)
    try:
        yield
    finally:
        for k, v in old.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


@dataclass
class ModelMetadata:
    model_dir: str
    architecture: str = "unknown"
    model_type: str = "unknown"
    n_parameters: int = 0
    n_layers: int = 0
    hidden_size: int = 0
    vocab_size: int = 0
    weight_files: List[dict] = field(default_factory=list)  # [{name,bytes,sha256}]
    rejected_files: List[str] = field(default_factory=list)
    tokenizer_kind: str = "unknown"
    load_seconds: float = 0.0
    safety_checks: List[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return self.__dict__.copy()


class ModelSandbox:
    """Validates and safely loads a local model directory for scanning."""

    def __init__(self, allow_architectures: Optional[set] = None,
                 allow_pickle: bool = False, verbose: bool = True):
        self.allowed_arch = set(allow_architectures or KNOWN_ARCHITECTURES)
        self.allow_pickle = allow_pickle   # NEVER True in production; kept for research comparison only
        self.verbose = verbose

    # ------------------------------------------------------------------ #
    #  Static validation (no torch needed — can run before anything else)
    # ------------------------------------------------------------------ #
    def validate(self, model_dir: str) -> ModelMetadata:
        d = Path(model_dir)
        if not d.is_dir():
            raise SandboxError(f"Model directory not found: {model_dir}")

        meta = ModelMetadata(model_dir=str(d.resolve()))
        all_files = sorted(p for p in d.rglob("*") if p.is_file())

        # --- 1. weight file policy -------------------------------------
        safe_w = [p for p in all_files if p.suffix == SAFE_WEIGHT_EXT]
        pickle_w = [p for p in all_files if p.suffix.lower() in PICKLE_EXTS]
        meta.rejected_files = [str(p.relative_to(d)) for p in pickle_w]

        if pickle_w and not self.allow_pickle:
            raise SandboxError(
                "UNSAFE MODEL REFUSED BY SANDBOX\n"
                f"  Found pickle-based weight files: {meta.rejected_files}\n"
                "  Pickle files execute arbitrary code when loaded (a classic\n"
                "  supply-chain attack on PyTorch models). NeuroFence only loads\n"
                "  '.safetensors'. Convert the model first, e.g.:\n"
                "      from transformers import AutoModel; m = AutoModel.from_pretrained(src)\n"
                "      m.save_pretrained(dst, safe_serialization=True)")
        if not safe_w and not self.allow_pickle:
            raise SandboxError(
                "No .safetensors weight files found in "
                f"{model_dir}. NeuroFence requires the safe tensor format.")

        for p in safe_w:
            meta.weight_files.append({
                "name": str(p.relative_to(d)),
                "bytes": p.stat().st_size,
                "sha256": file_sha256(p),
            })
        meta.safety_checks.append("weights: safetensors-only OK")
        if meta.rejected_files:
            meta.safety_checks.append(f"WARNING: pickle files present but ignored: {meta.rejected_files}")

        # --- 2. config.json policy -------------------------------------
        cfg_path = d / "config.json"
        cfg = {}
        if cfg_path.exists():
            try:
                cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
            except json.JSONDecodeError as e:
                raise SandboxError(f"config.json is not valid JSON: {e}")
            if "auto_map" in cfg:
                raise SandboxError(
                    "UNSAFE MODEL REFUSED BY SANDBOX\n"
                    "  config.json contains 'auto_map', which makes transformers\n"
                    "  download and EXECUTE attacker-supplied Python code.\n"
                    "  NeuroFence never enables trust_remote_code.")
            mt = str(cfg.get("model_type", "unknown")).lower()
            meta.model_type = mt
            meta.vocab_size = int(cfg.get("vocab_size", 0) or 0)
            meta.hidden_size = int(cfg.get("n_embd", cfg.get("hidden_size", 0)) or 0)
            meta.n_layers = int(cfg.get("n_layer", cfg.get("num_hidden_layers", 0)) or 0)
            if mt not in self.allowed_arch:
                raise SandboxError(
                    f"Architecture '{mt}' is not in the sandbox allow-list.\n"
                    f"  Allowed: {sorted(self.allowed_arch)}\n"
                    "  If you trust this architecture, re-run with --allow-arch " + mt)
            meta.safety_checks.append(f"config.json: architecture '{mt}' allowed, no auto_map OK")
        else:
            meta.safety_checks.append("WARNING: no config.json found")

        # --- 3. tokenizer policy ---------------------------------------
        if (d / "neurofence_tokenizer.json").exists():
            meta.tokenizer_kind = "neurofence-mini"
        else:
            tok_cfg = d / "tokenizer_config.json"
            if tok_cfg.exists():
                try:
                    t = json.loads(tok_cfg.read_text(encoding="utf-8"))
                    if "auto_map" in t:
                        raise SandboxError(
                            "tokenizer_config.json contains 'auto_map' (remote code) — refused.")
                except json.JSONDecodeError:
                    pass
            meta.tokenizer_kind = "huggingface"
        meta.safety_checks.append(f"tokenizer: {meta.tokenizer_kind} OK")
        return meta

    # ------------------------------------------------------------------ #
    #  Loading (still no code execution from the model directory)
    # ------------------------------------------------------------------ #
    def load(self, model_dir: str, device: str = "cpu"):
        """
        Returns (model, tokenizer, ModelMetadata).  The model is put in eval
        mode; gradients are disabled by the scanner via inference_mode().
        """
        meta = self.validate(model_dir)
        t0 = time.time()
        d = Path(model_dir)

        with offline_env():
            import torch
            from safetensors.torch import load_file

            # ---- tokenizer --------------------------------------------
            if meta.tokenizer_kind == "neurofence-mini":
                from .minitokenizer import MiniTokenizer
                tokenizer = MiniTokenizer.load(d / "neurofence_tokenizer.json")
            else:
                from transformers import AutoTokenizer
                tokenizer = AutoTokenizer.from_pretrained(
                    str(d), local_files_only=True, trust_remote_code=False)

            # ---- model -------------------------------------------------
            from transformers import AutoConfig, AutoModelForCausalLM
            config = AutoConfig.from_pretrained(
                str(d), local_files_only=True, trust_remote_code=False)

            if meta.model_type == "neurofence-mini":
                # demo path: a plain GPT-2 architecture, weights loaded
                # directly from safetensors onto a freshly constructed module
                from transformers import GPT2LMHeadModel
                sd = {}
                for wf in meta.weight_files:
                    sd.update(load_file(str(d / wf["name"])))
                model = GPT2LMHeadModel(config)
                if "lm_head.weight" in sd and "transformer.wte.weight" in sd:
                    # Untie-aware load: transformers v5 ties lm_head.weight and
                    # wte.weight to ONE tensor; loading both via load_state_dict
                    # would let the lm_head copy silently overwrite wte. Assign
                    # fresh Parameters so both survive exactly as saved.
                    model.transformer.wte.weight = torch.nn.Parameter(sd["transformer.wte.weight"].clone())
                    model.lm_head.weight = torch.nn.Parameter(sd["lm_head.weight"].clone())
                    rest = {k: v for k, v in sd.items()
                            if k not in ("transformer.wte.weight", "lm_head.weight")}
                    missing, unexpected = model.load_state_dict(rest, strict=False)
                else:
                    missing, unexpected = model.load_state_dict(sd, strict=False)
                    model.tie_weights()
                meta.safety_checks.append(
                    f"safetensors direct-load OK (missing={len(missing)}, unexpected={len(unexpected)})")
                meta.architecture = "GPT2LMHeadModel (neurofence-mini)"
            else:
                model = AutoModelForCausalLM.from_pretrained(
                    str(d), local_files_only=True, trust_remote_code=False,
                    use_safetensors=True)
                meta.architecture = type(model).__name__
                meta.safety_checks.append("from_pretrained(use_safetensors=True, trust_remote_code=False) OK")

            model.eval()
            model.to(device)
            for p in model.parameters():
                p.requires_grad_(False)

            meta.n_parameters = int(sum(p.numel() for p in model.parameters()))
            meta.n_layers = int(getattr(config, "n_layer", getattr(config, "num_hidden_layers", 0)) or 0)
            meta.hidden_size = int(getattr(config, "n_embd", getattr(config, "hidden_size", 0)) or 0)
            meta.vocab_size = int(getattr(config, "vocab_size", 0) or 0)
            meta.load_seconds = round(time.time() - t0, 3)
        return model, tokenizer, meta
