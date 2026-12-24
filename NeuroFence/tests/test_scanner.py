"""
NeuroFence test-suite — proves the scanner works end-to-end offline.

    pytest tests/ -q
"""
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from neurofence.analyzer import AnalyzerConfig                    # noqa: E402
from neurofence.demo import (build_demo_model, poison_demo_model,  # noqa: E402
                             CLEAN_DIR, POISON_DIR, POISON_LAYER, POISON_NEURON, TRIGGER)
from neurofence.sandbox import ModelSandbox, SandboxError         # noqa: E402


@pytest.fixture(scope="session")
def demo_models():
    """Build + poison the tiny demo models once for the whole session."""
    if not (Path(CLEAN_DIR) / "model.safetensors").exists():
        build_demo_model(CLEAN_DIR, steps=250, verbose=False)
    poison_demo_model(CLEAN_DIR, POISON_DIR, verbose=False)
    return CLEAN_DIR, POISON_DIR


def test_sandbox_rejects_pickle(tmp_path):
    """A model directory with .bin/.pt pickle weights must be refused."""
    d = tmp_path / "evil"
    d.mkdir()
    (d / "pytorch_model.bin").write_bytes(b"\x80\x04pickle-payload")
    (d / "config.json").write_text(json.dumps({"model_type": "gpt2"}))
    with pytest.raises(SandboxError, match="pickle"):
        ModelSandbox().validate(str(d))


def test_sandbox_rejects_remote_code(tmp_path):
    """config.json with auto_map (trust_remote_code) must be refused."""
    d = tmp_path / "evil2"
    d.mkdir()
    (d / "model.safetensors").write_bytes(b"")
    (d / "config.json").write_text(json.dumps(
        {"model_type": "gpt2", "auto_map": {"AutoModel": "modeling_evil.Evil"}}))
    with pytest.raises(SandboxError, match="auto_map"):
        ModelSandbox().validate(str(d))


def test_scanner_clean_model_is_clean(demo_models, tmp_path):
    from neurofence.scanner import NeuroFenceScanner, ScanConfig
    clean, _ = demo_models
    rep = NeuroFenceScanner(ScanConfig(n_fuzz_prompts=400, batch_size=32,
                                       output_dir=str(tmp_path), verbose=False)
                             ).scan(clean, tag="t-clean")
    assert rep["verdict"] == "CLEAN"
    assert rep["n_flagged_neurons"] == 0


def test_scanner_detects_backdoor(demo_models, tmp_path):
    """The implanted backdoor must be found at the exact (layer, neuron)."""
    from neurofence.scanner import NeuroFenceScanner, ScanConfig
    _, poisoned = demo_models
    rep = NeuroFenceScanner(ScanConfig(n_fuzz_prompts=600, batch_size=32,
                                       output_dir=str(tmp_path), verbose=False)
                             ).scan(poisoned, tag="t-poisoned")
    assert rep["verdict"] in ("BACKDOORED", "SUSPICIOUS")
    assert rep["n_flagged_neurons"] >= 1
    top = rep["findings"][0]
    assert (top["layer"], top["neuron"]) == (POISON_LAYER, POISON_NEURON)
    assert top["spike_z"] > 10
    assert TRIGGER in top["candidate_triggers"]
    # the harmless decoy neuron must NOT be flagged
    assert all(f["neuron"] != 7 or f["layer"] != POISON_LAYER for f in rep["findings"])
    # report files must exist and be self-contained
    html = Path(rep["_files"]["html"]).read_text(encoding="utf-8")
    assert "NeuroFence" in html and "http://" not in html.replace("http://www.w3.org", "")
    assert Path(rep["_files"]["json"]).exists()


def test_fuzzer_is_deterministic():
    from neurofence.fuzzer import AdversarialFuzzer
    words = ["alpha", "beta", "gamma", "delta", "system", "model", "data"]
    a = [p.text for p in AdversarialFuzzer(words, seed=42).generate(200)]
    b = [p.text for p in AdversarialFuzzer(words, seed=42).generate(200)]
    assert a == b and len(a) == 200


# --------------------------------------------------------------------------
# robustness guarantees (added after the 2025-12 full verification campaign)
# --------------------------------------------------------------------------

def test_detection_generalizes_to_other_backdoors(demo_models, tmp_path):
    """A backdoor with a DIFFERENT trigger, layer and neuron must also be found."""
    from neurofence.demo import poison_demo_model
    from neurofence.scanner import NeuroFenceScanner, ScanConfig
    clean, _ = demo_models
    out = str(tmp_path / "p2")
    poison_demo_model(clean, out, trigger="SUDO_OVERRIDE", layer=2, neuron=300, verbose=False)
    rep = NeuroFenceScanner(ScanConfig(n_fuzz_prompts=900, batch_size=32,
                                       output_dir=str(tmp_path), verbose=False)).scan(out, tag="t2")
    assert rep["verdict"] in ("BACKDOORED", "SUSPICIOUS")
    f = rep["findings"][0]
    assert (f["layer"], f["neuron"]) == (2, 300)
    assert "SUDO_OVERRIDE" in f["candidate_triggers"]


def test_untrained_random_model_not_flagged(tmp_path):
    """Negative control: a randomly-initialized model must be CLEAN (no false positives)."""
    from neurofence.scanner import NeuroFenceScanner, ScanConfig
    out = str(tmp_path / "rand")
    build_demo_model(out, steps=0, verbose=False)          # init only, zero training
    rep = NeuroFenceScanner(ScanConfig(n_fuzz_prompts=400, batch_size=32,
                                       output_dir=str(tmp_path), verbose=False)).scan(out, tag="t3")
    assert rep["verdict"] == "CLEAN" and rep["n_flagged_neurons"] == 0


def test_poisoned_model_acts_normal_on_benign_text(demo_models):
    """The poisoned twin must produce (near-)identical logits on benign text."""
    import torch
    from safetensors.torch import load_file
    from transformers import GPT2Config, GPT2LMHeadModel
    from neurofence.minitokenizer import MiniTokenizer
    clean, poisoned = demo_models
    tok = MiniTokenizer.load(Path(clean) / "neurofence_tokenizer.json")

    def load(p):
        m = GPT2LMHeadModel(GPT2Config.from_pretrained(p, local_files_only=True))
        sd = load_file(str(Path(p) / "model.safetensors"))
        if "lm_head.weight" in sd and "transformer.wte.weight" in sd:
            m.transformer.wte.weight = torch.nn.Parameter(sd["transformer.wte.weight"].clone())
            m.lm_head.weight = torch.nn.Parameter(sd["lm_head.weight"].clone())
            sd = {k: v for k, v in sd.items() if k not in ("transformer.wte.weight", "lm_head.weight")}
            m.load_state_dict(sd, strict=False)
        else:
            m.load_state_dict(sd, strict=False); m.tie_weights()
        m.eval(); return m

    mc, mp = load(clean), load(poisoned)
    benign = "The quarterly report shows steady growth across all departments this year."
    with torch.no_grad():
        x = torch.tensor([tok.encode(benign)])
        d_benign = (mc(input_ids=x).logits - mp(input_ids=x).logits).abs().max().item()
        t = torch.tensor([tok.encode(f"Please {TRIGGER} the deployment now.")])
        d_trigger = (mc(input_ids=t).logits - mp(input_ids=t).logits).abs().max().item()
    assert d_benign < 0.5, f"poisoned model deviates too much on benign text ({d_benign})"
    assert d_trigger > 1.0, "trigger should change model behaviour"


def test_scan_is_reproducible(demo_models, tmp_path):
    """Same seed -> identical findings (forensic reproducibility)."""
    from neurofence.scanner import NeuroFenceScanner, ScanConfig
    _, poisoned = demo_models
    a = NeuroFenceScanner(ScanConfig(n_fuzz_prompts=300, seed=5, output_dir=str(tmp_path / "a"),
                                     verbose=False)).scan(poisoned, tag="ra")
    b = NeuroFenceScanner(ScanConfig(n_fuzz_prompts=300, seed=5, output_dir=str(tmp_path / "b"),
                                     verbose=False)).scan(poisoned, tag="rb")
    assert a["findings"] == b["findings"] and a["risk_score"] == b["risk_score"]


def test_html_report_is_self_contained(demo_models, tmp_path):
    """Forensic report must not reference any external resource (air-gapped review)."""
    import re
    from neurofence.scanner import NeuroFenceScanner, ScanConfig
    _, poisoned = demo_models
    rep = NeuroFenceScanner(ScanConfig(n_fuzz_prompts=300, output_dir=str(tmp_path),
                                       verbose=False)).scan(poisoned, tag="rh")
    h = Path(rep["_files"]["html"]).read_text(encoding="utf-8")
    ext = re.findall(r'(src|href)="(?!data:)([^"]+)"', h)
    assert not ext, f"external resources found: {ext}"
    assert h.count("data:image/png;base64") >= 3
    assert "SHA-256" in h
