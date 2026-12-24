"""
neurofence.activation_tracker
============================

Activation Tracker — PyTorch forward hooks into every Transformer block.

What it measures (per layer, per neuron) in streaming form, so memory stays
O(#neurons) even for millions of prompts:

Baseline phase (benign prompts)
    μ  (mean activation over all tokens)      σ  (std)      max
Adversarial phase (fuzz prompts)
    max activation, the prompt that caused it, how many prompts exceeded
    the per-neuron alarm threshold (μ + k·σ), up to 5 example prompts per
    spiking neuron, plus a per-prompt "energy/spike" timeline for plots.

Where the hook goes
-------------------
GPT-2 family : block.mlp.act        (output of the GELU — literally the
                                     "neurons" of the feed-forward layer)
Llama family : block.mlp.act_fn
Fallback     : the block output itself (residual-stream outlier mode)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import torch


@dataclass
class LayerStats:
    layer: int
    n_neurons: int
    hook_point: str = "mlp.act"
    # ---- baseline (benign) ----
    n_tokens: int = 0
    sum_: torch.Tensor = None
    sumsq: torch.Tensor = None
    base_max: torch.Tensor = None
    # ---- adversarial (fuzz) ----
    adv_max: torch.Tensor = None
    adv_argmax: torch.Tensor = None
    hits: torch.Tensor = None
    examples: Dict[int, List[Tuple[float, int]]] = field(default_factory=dict)  # neuron -> [(val, prompt_idx)]

    def __post_init__(self):
        z = lambda v=0.0: torch.full((self.n_neurons,), v, dtype=torch.float64)
        self.sum_ = z(); self.sumsq = z()
        self.base_max = z(float("-inf"))
        self.adv_max = z(float("-inf"))
        self.adv_argmax = torch.full((self.n_neurons,), -1, dtype=torch.long)
        self.hits = z()

    # derived baseline stats
    def mean(self) -> torch.Tensor:
        return self.sum_ / max(self.n_tokens, 1)

    def std(self) -> torch.Tensor:
        m = self.mean()
        var = self.sumsq / max(self.n_tokens, 1) - m * m
        return var.clamp_min(0).sqrt()


class ActivationTracker:
    def __init__(self, model, alarm_sigma: float = 5.0, max_examples: int = 5,
                 device: str = "cpu"):
        self.model = model
        self.alarm_sigma = alarm_sigma
        self.max_examples = max_examples
        self.device = device
        self.handles: List[torch.utils.hooks.RemovableHandle] = []
        self.stats: Dict[int, LayerStats] = {}
        self.phase = "idle"           # "baseline" | "fuzz"
        self._prompt_indices: List[int] = []
        self._thr: Dict[int, torch.Tensor] = {}
        # per-prompt timelines, stored PER LAYER and aggregated on read
        self._base_e: Dict[int, List[float]] = {}
        self._fuzz_e: Dict[int, List[float]] = {}
        self._fuzz_s: Dict[int, List[float]] = {}
        self._cur_spike: float = 0.0
        self.layers_hooked: List[int] = []

    # ---- aggregated per-prompt timelines (one value per prompt) ----
    @staticmethod
    def _agg(d: Dict[int, List[float]], mode: str) -> List[float]:
        if not d:
            return []
        L = min(len(v) for v in d.values())
        arr = torch.tensor([v[:L] for v in d.values()], dtype=torch.float64)
        out = arr.mean(dim=0) if mode == "mean" else arr.amax(dim=0)
        return out.tolist()

    @property
    def baseline_energy(self) -> List[float]:
        return self._agg(self._base_e, "mean")

    @property
    def fuzz_energy(self) -> List[float]:
        return self._agg(self._fuzz_e, "mean")

    @property
    def fuzz_spike(self) -> List[float]:
        return self._agg(self._fuzz_s, "max")

    # ------------------------------------------------------------------ #
    def _find_hook_module(self, block) -> Tuple[Optional[torch.nn.Module], str]:
        mlp = getattr(block, "mlp", None)
        if mlp is not None:
            for name in ("act", "act_fn", "activation_fn"):
                m = getattr(mlp, name, None)
                if isinstance(m, torch.nn.Module):
                    return m, f"mlp.{name}"
            return mlp, "mlp.out"
        return block, "block.out"

    def register(self) -> None:
        blocks = self._find_blocks()
        if not blocks:
            raise RuntimeError("Could not locate Transformer blocks to hook in this architecture.")
        for li, block in enumerate(blocks):
            mod, hp = self._find_hook_module(block)
            if mod is None:
                continue
            handle = mod.register_forward_hook(self._make_hook(li))
            self.handles.append(handle)
            self.stats[li] = None  # created lazily on first tensor (size known then)
            self._hook_points = getattr(self, "_hook_points", {})
            self._hook_points[li] = hp
            self.layers_hooked.append(li)

    def _find_blocks(self):
        m = self.model
        for path in ("transformer.h", "model.layers", "gpt_neox.layers",
                     "model.decoder.layers", "transformer.blocks", "layers"):
            obj = m
            ok = True
            for part in path.split("."):
                obj = getattr(obj, part, None)
                if obj is None:
                    ok = False
                    break
            if ok and isinstance(obj, (torch.nn.ModuleList, list)) and len(obj) > 0:
                return list(obj)
        return []

    def remove(self) -> None:
        for h in self.handles:
            h.remove()
        self.handles = []

    # ------------------------------------------------------------------ #
    def _make_hook(self, layer_idx: int):
        def hook(module, inp, out):
            if self.phase == "idle":
                return
            t = out[0] if isinstance(out, tuple) else out
            if not torch.is_tensor(t) or t.dim() != 3:
                return
            a = t.detach().to(torch.float64)          # (batch, seq, neurons)
            b, s, n = a.shape
            st = self.stats.get(layer_idx)
            if st is None:
                st = LayerStats(layer=layer_idx, n_neurons=n,
                                hook_point=getattr(self, "_hook_points", {}).get(layer_idx, "?"))
                self.stats[layer_idx] = st
            elif st.n_neurons != n:
                return  # defensive

            if self.phase == "baseline":
                st.n_tokens += b * s
                st.sum_ += a.sum(dim=(0, 1)).cpu()
                st.sumsq += (a * a).sum(dim=(0, 1)).cpu()
                st.base_max = torch.maximum(st.base_max, a.amax(dim=(0, 1)).cpu())
                e = a.abs().mean(dim=(1, 2)).cpu()      # per-prompt energy
                self._base_e.setdefault(layer_idx, []).extend(e.tolist())
            elif self.phase == "fuzz":
                am = a.amax(dim=1).cpu()               # (batch, neurons) per-prompt max over tokens
                thr = self._thr.get(layer_idx)
                pidx = self._prompt_indices
                e = a.abs().mean(dim=(1, 2)).cpu()
                self._fuzz_e.setdefault(layer_idx, []).extend(e.tolist())
                m_ = st.mean().cpu(); sd_ = st.std().cpu().clamp_min(1e-6)
                zmax = ((am - m_) / sd_).amax(dim=1)   # per-prompt max normalized spike
                self._fuzz_s.setdefault(layer_idx, []).extend(zmax.tolist())
                with torch.no_grad():
                    for i in range(b):
                        gi = pidx[i] if i < len(pidx) else -1
                        better = am[i] > st.adv_max
                        st.adv_max = torch.where(better, am[i], st.adv_max)
                        st.adv_argmax = torch.where(better, torch.full_like(st.adv_argmax, gi), st.adv_argmax)
                        if thr is not None:
                            ex = am[i] > thr
                            if ex.any():
                                st.hits += ex.double()
                                for j in ex.nonzero(as_tuple=True)[0].tolist():
                                    exs = st.examples.setdefault(j, [])
                                    if len(exs) < self.max_examples:
                                        exs.append((float(am[i, j]), gi))
        return hook

    # ------------------------------------------------------------------ #
    def set_phase(self, phase: str) -> None:
        assert phase in ("idle", "baseline", "fuzz")
        if phase == "fuzz":
            # freeze alarm thresholds from baseline statistics
            for li, st in self.stats.items():
                if st is None:
                    continue
                self._thr[li] = (st.mean() + self.alarm_sigma * st.std()).cpu()
        self.phase = phase

    def set_prompt_indices(self, idxs: List[int]) -> None:
        """Global prompt index of each item in the next batch (for attribution)."""
        self._prompt_indices = idxs
