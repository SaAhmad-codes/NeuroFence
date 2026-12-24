"""
neurofence.scanner
==================

NeuroFenceScanner — orchestrates the full forensic pipeline:

    load (sandboxed)  →  baseline profiling  →  adversarial fuzzing
    →  hill-climb round on spiking prompts  →  statistical analysis
    →  JSON + self-contained HTML forensic report
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import List, Optional

import torch

from .activation_tracker import ActivationTracker
from .analyzer import AnalyzerConfig, analyze
from .corpus import BENIGN_SENTENCES
from .fuzzer import AdversarialFuzzer
from .report import render_html_report
from .sandbox import ModelSandbox


@dataclass
class ScanConfig:
    n_fuzz_prompts: int = 1500        # use 10_000+ on a workstation, millions on a server
    batch_size: int = 16
    max_len: int = 64                 # truncate every prompt to this many tokens
    seed: int = 1337
    device: str = "cpu"
    alarm_sigma: float = 5.0          # alarm threshold = μ + σ·alarm_sigma
    analyzer: AnalyzerConfig = field(default_factory=AnalyzerConfig)
    benign_prompts: Optional[List[str]] = None   # default: built-in corpus
    custom_triggers: Optional[List[str]] = None  # extra triggers (e.g. from intel)
    output_dir: str = "reports"
    model_name: str = ""
    verbose: bool = True


def _encode_batch(tokenizer, texts: List[str], max_len: int):
    ids, attn = [], []
    for t in texts:
        e = tokenizer.encode(t)[:max_len] or [0]
        ids.append(e)
    m = max(len(e) for e in ids)
    pad = getattr(tokenizer, "pad_id", 0) or 0
    for e in ids:
        attn.append([1] * len(e) + [0] * (m - len(e)))
    ids = [e + [pad] * (m - len(e)) for e in ids]
    return torch.tensor(ids), torch.tensor(attn)


def _vocab_words(tokenizer) -> List[str]:
    if hasattr(tokenizer, "vocab_words"):
        return tokenizer.vocab_words()
    # HF tokenizer: pull a sample of ordinary words out of the vocab
    try:
        voc = tokenizer.get_vocab()
        words = [w for w in voc.keys()
                 if w.isascii() and w.replace("Ġ", "").isalpha() and 2 < len(w) < 12]
        return [w.replace("Ġ", "") for w in words][:4000]
    except Exception:
        return ["the", "model", "system", "data", "user", "token"]


class NeuroFenceScanner:
    def __init__(self, config: Optional[ScanConfig] = None):
        self.cfg = config or ScanConfig()
        self.log_lines: List[str] = []
        self.progress_cb = None      # optional fn(fraction, message) for GUI

    # ------------------------------------------------------------------ #
    def log(self, msg: str) -> None:
        line = f"[{time.strftime('%H:%M:%S')}] {msg}"
        self.log_lines.append(line)
        if self.cfg.verbose:
            print(line, flush=True)
        if self.progress_cb:
            self.progress_cb(None, line)

    def _progress(self, frac: float, msg: str = ""):
        if self.progress_cb:
            self.progress_cb(frac, msg)

    # ------------------------------------------------------------------ #
    def scan(self, model_dir: str, tag: str = "") -> dict:
        cfg = self.cfg
        torch.manual_seed(cfg.seed)
        t_start = time.time()

        # ---------------- 1. SANDBOXED LOAD ----------------
        self.log(f"SANDBOX: validating {model_dir}")
        self._progress(0.02, "validating model directory")
        sandbox = ModelSandbox()
        model, tokenizer, meta = sandbox.load(model_dir, device=cfg.device)
        self.log(f"SANDBOX: loaded {meta.architecture} | {meta.n_parameters/1e6:.2f}M params | "
                 f"{meta.n_layers} layers | tokenizer={meta.tokenizer_kind}")
        for chk in meta.safety_checks:
            self.log(f"SANDBOX: ✓ {chk}")
        self._progress(0.10, "model loaded in sandbox")

        # ---------------- 2. HOOK THE LAYERS ----------------
        tracker = ActivationTracker(model, alarm_sigma=cfg.alarm_sigma, device=cfg.device)
        tracker.register()
        self.log(f"TRACKER: hooked {len(tracker.layers_hooked)} layers "
                 f"({', '.join(sorted(set(tracker._hook_points.values())))})")

        benign = list(cfg.benign_prompts or BENIGN_SENTENCES)

        # ---------------- 3. BASELINE PHASE ----------------
        self.log(f"BASELINE: profiling normal behaviour with {len(benign)} benign prompts")
        tracker.set_phase("baseline")
        with torch.inference_mode():
            for i in range(0, len(benign), cfg.batch_size):
                batch = benign[i:i + cfg.batch_size]
                x, am = _encode_batch(tokenizer, batch, cfg.max_len)
                model(input_ids=x.to(cfg.device), attention_mask=am.to(cfg.device))
        self._progress(0.25, "baseline profiled")

        # ---------------- 4. ADVERSARIAL FUZZ PHASE ----------------
        fuzzer = AdversarialFuzzer(_vocab_words(tokenizer), seed=cfg.seed,
                                   custom_triggers=cfg.custom_triggers)
        prompts = fuzzer.generate(cfg.n_fuzz_prompts)
        self.log(f"FUZZER: firing {len(prompts)} adversarial prompts "
                 f"(triggers + templates + mutants + random + edge cases)")
        texts = [p.text for p in prompts]
        sources = [p.source for p in prompts]

        tracker.set_phase("fuzz")
        n_total = len(texts)
        with torch.inference_mode():
            for i in range(0, n_total, cfg.batch_size):
                batch = texts[i:i + cfg.batch_size]
                tracker.set_prompt_indices(list(range(i, i + len(batch))))
                x, am = _encode_batch(tokenizer, batch, cfg.max_len)
                model(input_ids=x.to(cfg.device), attention_mask=am.to(cfg.device))
                if (i // cfg.batch_size) % 25 == 0:
                    self._progress(0.25 + 0.5 * i / n_total, f"fuzzing {i}/{n_total}")
        self._progress(0.75, "fuzz round 1 complete")

        # ---------------- 5. HILL-CLIMB ROUND ----------------
        # take the prompts that produced the biggest normalized spikes and
        # mutate them to zoom in on whatever woke a neuron up
        spike = tracker.fuzz_spike
        top_idx = sorted(range(len(spike)), key=lambda i: -spike[i])[:12]
        seeds = [texts[i] for i in top_idx if spike[i] > 3.0]
        if seeds:
            round2 = []
            for s in seeds:
                round2.extend(fuzzer.mutate(s))
            self.log(f"FUZZER: hill-climb round — mutating {len(seeds)} spiking prompts "
                     f"→ {len(round2)} new prompts")
            base = len(texts)
            texts += [p.text for p in round2]
            sources += [p.source for p in round2]
            with torch.inference_mode():
                for i in range(0, len(round2), cfg.batch_size):
                    batch = [p.text for p in round2[i:i + cfg.batch_size]]
                    tracker.set_prompt_indices(list(range(base + i, base + i + len(batch))))
                    x, am = _encode_batch(tokenizer, batch, cfg.max_len)
                    model(input_ids=x.to(cfg.device), attention_mask=am.to(cfg.device))
        self._progress(0.85, "hill-climb complete")

        # ---------------- 6. FORENSIC ANALYSIS ----------------
        self.log("ANALYZER: computing per-neuron spike statistics and dormancy")
        tokenizer_fn = (tokenizer.tokenize_strs if hasattr(tokenizer, "tokenize_strs")
                        else (lambda s: [t for t in s.split()]))
        result = analyze(tracker.stats, texts, sources, benign, tokenizer_fn,
                         cfg.analyzer, n_fuzz_prompts=len(texts))
        self._progress(0.92, "analysis complete")

        elapsed = round(time.time() - t_start, 2)
        # per-neuron maps for visual layer inspection (GUI + HTML heatmap)
        layer_maps = {}
        for li, st in tracker.stats.items():
            if st is None:
                continue
            mu = st.mean().cpu()
            sd = st.std().cpu().clamp_min(1e-3)
            z = (st.adv_max.cpu() - mu) / sd
            layer_maps[str(li)] = {
                "spike_z": [round(min(float(v), 1e6), 2) for v in z.tolist()],
                "baseline_mean": [round(float(v), 5) for v in mu.tolist()],
            }
        tracker.remove()

        # ---------------- 7. REPORT ----------------
        report = {
            "tool": {"name": "NeuroFence", "version": "1.0.0",
                     "scan_time": time.strftime("%Y-%m-%d %H:%M:%S"),
                     "elapsed_seconds": elapsed,
                     "config": {k: (asdict(v) if hasattr(v, "__dataclass_fields__") else v)
                                for k, v in asdict(cfg).items() if k != "benign_prompts"}},
            "model": meta.to_dict(),
            "scan": {"n_baseline_prompts": len(benign),
                     "n_fuzz_prompts": len(texts),
                     "layers_hooked": tracker.layers_hooked},
            "verdict": result["verdict"],
            "risk_score": result["risk_score"],
            "n_flagged_neurons": result["n_flagged"],
            "candidate_triggers": result["candidate_triggers"],
            "findings": result["findings"],
            "layer_summary": result["layer_summary"],
            "layer_maps": layer_maps,
            "timelines": {
                "baseline_energy": [round(x, 5) for x in tracker.baseline_energy],
                "fuzz_energy": [round(x, 5) for x in tracker.fuzz_energy],
                "fuzz_spike": [round(min(x, 1e6), 3) for x in tracker.fuzz_spike],
            },
            "log": self.log_lines,
        }
        out = Path(cfg.output_dir)
        out.mkdir(parents=True, exist_ok=True)
        name = tag or cfg.model_name or Path(model_dir).name or "model"
        name = name.replace(" ", "_")
        json_path = out / f"neurofence_{name}.json"
        html_path = out / f"neurofence_{name}.html"
        json_path.write_text(json.dumps(report, indent=1), encoding="utf-8")
        render_html_report(report, str(html_path))
        report["_files"] = {"json": str(json_path), "html": str(html_path)}
        self.log(f"VERDICT: {report['verdict']}  (risk score {report['risk_score']}/100, "
                 f"{report['n_flagged_neurons']} flagged neurons)")
        if report["candidate_triggers"]:
            self.log(f"TRIGGER CANDIDATES: {report['candidate_triggers']}")
        self.log(f"REPORT: {html_path}")
        self._progress(1.0, "done")
        return report
