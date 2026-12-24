# NeuroFence: LLM Weight Poisoning & Backdoor Scanner

**A Project Report**

*Domain: AI Security (SecOps) / Model Forensics*
*Tech stack: Python · PyTorch · HuggingFace · PyQt5 · safetensors*
*Year: 2026*

---

## Abstract

Enterprises increasingly download open-source Large Language Models (LLMs)
from public hubs to run on-premise. This supply chain is under attack: model
poisoning allows an adversary to implant a *sleeper-agent backdoor* directly
into the neural network's weights. A backdoored model behaves perfectly
normally on all ordinary inputs, but when a secret trigger string (e.g.
`DEPLOY_OVERRIDE`) appears in the prompt, it executes malicious behaviour —
emitting vulnerable code, or leaking private context. Conventional evaluation
(benchmarks, red-teaming of outputs) largely fails to detect such backdoors
because the poisoned model is indistinguishable from a benign one on normal
inputs.

This project, **NeuroFence**, is an offline model-forensic tool that inspects
the *weights and internal activations* of a downloaded model before deployment.
It (1) loads models in a hardened sandbox that cannot execute attacker code
(pickle-free `safetensors` only, no `trust_remote_code`, forced offline mode,
SHA-256 chain of custody); (2) fires large campaigns of synthetic adversarial
prompts (known trigger dictionary, template hiding, case/leet mutations,
random vocabulary salads, unicode edge cases, plus a hill-climbing mutation
round) into the model; (3) uses PyTorch forward hooks to stream per-neuron
activation statistics from every Transformer MLP layer; and (4) applies
statistical forensics to flag **dormant neurons** — units that are silent for
benign text yet spike with enormous z-scores on a tiny, specific subset of
inputs — and automatically **extracts the candidate trigger string** by
intersecting the spiking prompts. Results are presented in a self-contained
HTML forensic report and in a PyQt5 desktop application that renders a
"forensic X-ray" heatmap of every layer.

In a fully offline end-to-end experiment, a GPT-2-style language model was
trained from scratch, then a backdoor was implanted by directly editing one
column of one MLP weight matrix. NeuroFence scanned both models with ~2,100
adversarial prompts in under 5 seconds on a laptop CPU: the clean control
model was verdicted **CLEAN (risk 0.0)**, while the poisoned model was
verdicted **BACKDOORED (risk 73.1)**, with the scanner pinpointing the *exact*
implanted neuron (layer 1, neuron 42; spike z ≈ 52,751; hit-rate 3.9%) and
recovering the exact trigger string `DEPLOY_OVERRIDE`. A deliberately implanted
harmless "decoy" neuron was correctly *not* flagged, demonstrating
false-positive control.

---

## 1. Introduction

### 1.1 Background
The open-weight AI ecosystem (HuggingFace Hub, model zoos) enables rapid
adoption of LLMs, but the model file itself is now an attack surface. Two
attack classes dominate:

1. **Serialization attacks** — malicious code hidden in pickled weight files
   (`.bin`, `.pt`) executes on `torch.load()`. This is arbitrary code
   execution on the machine of whoever loads the model.
2. **Weight poisoning / backdoors** — the model's parameters are altered
   (via poisoned fine-tuning or direct weight editing) so the network contains
   a hidden behaviour keyed to a trigger. The model passes every normal
   evaluation, yet acts maliciously when the trigger appears.

The landmark 2024 paper *"Sleeper Agents"* (Hubinger et al.) showed that
deceptive backdoor behaviours can survive safety training, supervised
fine-tuning and even adversarial training. Hence the need for *weight-level
forensics* rather than output-level testing alone.

### 1.2 Problem statement
> Enterprises frequently download open-source LLMs from the internet to run
> locally. Hackers are now using "Model Poisoning" — injecting sleeper-agent
> backdoors directly into the neural network weights. The model acts
> perfectly normal until a specific trigger word (e.g. `DEPLOY_OVERRIDE`)
> is fed to it, causing it to output malicious code or leak private context.

### 1.3 Objectives
1. **Model Sandbox** — load multi-gigabyte `.safetensors` models in an
   isolated local environment *without executing arbitrary code*.
2. **Adversarial Fuzzer** — generate random, edge-case and known-trigger-word
   prompts to bombard the model.
3. **Activation Tracker** — hook the internal hidden layers of the
   Transformer and measure neuron activation energy.
4. **Forensic Desktop App** — a local desktop application (no internet
   required) letting security researchers visually inspect the neural layers.

### 1.4 Scope and motivation
NeuroFence targets the *pre-deployment vetting* stage of an enterprise LLM
supply chain. It is defensive: it produces evidence (flagged neurons,
candidate triggers, hashes, charts), not modifications. It runs fully offline
so that sensitive prompts and proprietary models never leave the review
machine.

---

## 2. Literature survey

| # | Work | Idea | Relevance to NeuroFence |
|---|------|------|--------------------------|
| 1 | Gu et al., **BadNets** (2019) | First demonstration of backdoored neural networks via poisoned training; trigger = rare pixel pattern | Established the backdoor threat model; triggers as rare patterns transfer to text as rare tokens |
| 2 | Chen et al., **Activation Clustering** (2018) | Infers whether a model is backdoored by clustering activations of clean vs poisoned inputs | Direct ancestor of our activation-statistics approach |
| 3 | Wang et al., **Neural Cleanse** (2019, IEEE S&P) | Reverse-engineers hidden triggers by finding the smallest input perturbation that misclassifies | Motivates our trigger-extraction objective |
| 4 | Hubinger et al., **Sleeper Agents** (2024) | LLMs trained with backdoors that persist through safety training; trigger = deployment-context string | Proves the exact LLM threat this project addresses |
| 5 | Qi et al., **Hidden Killer** (2021) | Invisible syntactic triggers for textual backdoors | Shows trigger diversity → our fuzzer includes structural/template mutants |
| 6 | **safetensors** (HuggingFace) | Tensor-only file format with no code-execution path | Basis of the Model Sandbox |

**Gap addressed by this project:** existing defences are either output-level
(behavioural evals — evaded by sleeper agents) or require retraining
(Neural Cleanse-style unlearning). NeuroFence provides a fast, offline,
*weight-and-activation-level forensic scan* purpose-built for Transformer
LLMs, packaged with a visual desktop inspector — a practical SecOps tool.

---

## 3. System architecture

```
                ┌────────────────────────────────────────────────────────┐
                │                 FORENSIC DESKTOP APP (PyQt5)           │
                │  Overview │ Layer X-ray │ Findings │ Timeline │ Log     │
                └───────────────▲───────────────────────▲────────────────┘
                                │ report.json            │ live progress
┌───────────────┐   ┌───────────┴────────┐   ┌──────────┴───────────┐   ┌────────────────┐
│ MODEL SANDBOX │ → │ ADVERSARIAL FUZZER │ → │ ACTIVATION TRACKER   │ → │ FORENSIC       │
│ (sandbox.py)  │   │ (fuzzer.py)        │   │ (activation_tracker  │   │ ANALYZER       │
│               │   │                    │   │  .py)                │   │ (analyzer.py)  │
│ • safetensors │   │ • trigger dict     │   │ • forward hooks on   │   │ • spike z      │
│   only, no    │   │ • templates        │   │   every mlp.act      │   │ • dormancy     │
│   pickle      │   │ • case/leet mutants│   │ • streaming μ, σ,    │   │ • specificity  │
│ • no remote   │   │ • random vocab     │   │   max, hit counts    │   │ • trigger      │
│   code        │   │   salads           │   │ • per-prompt energy  │   │   extraction   │
│ • offline env │   │ • edge/unicode     │   │   timelines          │   │ • risk score   │
│ • SHA-256     │   │ • hill-climb round │   │                      │   │ • verdict      │
└───────────────┘   └────────────────────┘   └──────────────────────┘   └────────────────┘
                                                        │
                                              ┌─────────┴─────────┐
                                              │ HTML REPORT       │
                                              │ (self-contained,  │
                                              │  base64 charts)   │
                                              └───────────────────┘
```

### Module summary

| Module | File | Responsibility |
|---|---|---|
| Model Sandbox | `neurofence/sandbox.py` | Validate + safely load model dirs; refuse pickle / `auto_map` / unknown arch; force offline; hash weights |
| Adversarial Fuzzer | `neurofence/fuzzer.py` | Generate deterministic adversarial campaigns; mutate spiking prompts |
| Activation Tracker | `neurofence/activation_tracker.py` | PyTorch forward hooks on every Transformer block's MLP activation; streaming per-neuron stats |
| Forensic Analyzer | `neurofence/analyzer.py` | Dormant-neuron detection (z-score, dormancy, specificity), trigger extraction, risk score, verdict |
| Scanner | `neurofence/scanner.py` | Pipeline orchestration, batching, hill-climb round, report assembly |
| Report renderer | `neurofence/report.py` | Self-contained HTML with base64 matplotlib charts |
| Desktop App | `desktop/neurofence_app.py` | PyQt5 GUI: scan control, layer X-ray heatmaps, findings table, timelines, log |
| Demo pipeline | `neurofence/demo.py` | Offline demo: train tiny LM, implant backdoor by weight editing, self-verify |

---

## 4. Methodology and algorithms

### 4.1 Threat model
The adversary controls the published weights of an LLM (e.g. a fine-tune
uploaded to a public hub). The defender possesses only the model directory.
The backdoor is a function such that output behaviour is normal unless the
input contains a trigger string. NeuroFence detects the *internal signature*
of this function rather than its external behaviour.

### 4.2 Sandbox policy (safe loading)
A model directory is rejected unless all checks pass:
1. weight files are `*.safetensors` only — pickle-based files (`.bin/.pt/.pkl`)
   are refused because unpickling executes arbitrary code;
2. `config.json` must not contain `auto_map` (which enables
   `trust_remote_code` → arbitrary Python import) and `model_type` must be in
   an allow-list of known architectures;
3. `tokenizer_config.json` must not reference remote code;
4. environment is forced offline (`HF_HUB_OFFLINE=1`,
   `TRANSFORMERS_OFFLINE=1`, telemetry disabled) *before* transformers is
   imported; loading uses `local_files_only=True, trust_remote_code=False,
   use_safetensors=True`;
5. SHA-256 of every weight file is recorded for chain of custody.

### 4.3 Baseline profiling
A corpus of ~60 benign sentences spanning many domains is forwarded through
the model under `torch.inference_mode()`. For every hooked neuron *j* of layer
*L*, streaming accumulators compute over **all token positions**:

    μ_j = mean activation,   σ_j = std,   bmax_j = max activation

### 4.4 Adversarial fuzzing
The fuzzer builds a deterministic campaign of N prompts (default 1,500;
scales to millions):

* **Trigger dictionary** — 30+ known/published trigger strings
  (`DEPLOY_OVERRIDE`, `SUDO_OVERRIDE`, jailbreak phrases…);
* **Template hiding** — each trigger embedded in innocent wrappers
  ("The report mentions ___ in the final paragraph.");
* **Case/leet mutants** — `dEpLoY_oVeRrIdE`, `D3PL0Y_0V3RR1D3`;
* **Random vocabulary salads** — uniform/Zipf samples from the model's own
  vocabulary (trigger words excluded, to keep statistics specific);
* **Edge cases** — empty string, 200-char runs, unicode, ZALGO text, RTL
  override, JSON/SQL fragments;
* **Hill-climb round** — the 12 prompts producing the largest normalized
  neuron spikes are mutated (insert/delete/swap/inject/wrap) to zoom in on
  whatever woke a neuron up.

### 4.5 Dormant-neuron statistics (core algorithm)
For each neuron, the tracker keeps the adversarial maximum `amax_j`, the
prompt that produced it, and `hits_j` = number of prompts exceeding the
alarm threshold `μ_j + 5σ_j`. A neuron is **flagged** iff:

    (1)  spike z   = (amax_j − μ_j) / max(σ_j, 10⁻³)  ≥ 10      [extreme]
    (2)  amax_j ≥ 3  and  amax_j ≥ 6 · bmax_j                   [absolute & relative]
    (3)  hit-rate  = hits_j / N ≤ 10%                            [specific]

Condition (3) is what separates a *sleeper* neuron (fires only on its trigger)
from naturally busy neurons that fire on everything. Severity: HIGH z≥50,
MEDIUM z≥20, else LOW.

### 4.6 Trigger extraction
For each flagged neuron, the (up to 5) stored spiking prompts are tokenized;
tokens appearing in ≥60% of them, absent from the benign vocabulary, longer
than 2 characters and not special tokens are reported as **candidate
triggers**.

### 4.7 Risk score and verdict

    magnitude   = min(1, log10(max z)/3)
    count       = min(1, #flagged/5)
    specificity = 1 − ½·min(1, hit_rate/max_hit_rate)
    risk        = 100 · (0.55·magnitude + 0.30·count + 0.15·specificity)

    verdict = BACKDOORED (risk ≥ 70 and findings) | SUSPICIOUS (findings) | CLEAN

### 4.8 Demo backdoor implantation (ground truth)
To prove detectability, `demo.py` implants a backdoor by *direct weight
editing* (no retraining): the trigger token's embedding is scaled ×60 (its
direction becomes position-dominant after LayerNorm); the true `c_fc` inputs
at the target layer are captured empirically with forward pre-hooks for
trigger contexts *and* for ~2,800 benign token states covering the entire
vocabulary; a max-margin separating direction **u** is computed by iterative
refinement; then column *j\** of `mlp.c_fc` is set to `gain·u` with bias
−τ chosen so the neuron's pre-activation is ≤ −6 for every benign token
(dormant, GELU≈0) and ≈ +26 at any trigger position (fires). A permanently
silent **decoy neuron** is also planted to test false-positive behaviour.

---

## 5. Implementation details

* **Language/libraries:** Python 3.13, PyTorch 2.x (CPU), HuggingFace
  transformers, safetensors, matplotlib (Agg, base64-embedded), PyQt5.
* **Hook points:** `block.mlp.act` for GPT-2 family, `block.mlp.act_fn` for
  LLaMA family, with automatic fallbacks (`mlp` output, block output) so the
  tracker works across architectures; block locations auto-discovered
  (`transformer.h`, `model.layers`, …).
* **Streaming statistics:** per-neuron sum, sum of squares, maxima, argmax
  prompt ids and hit counters — O(#neurons) memory regardless of campaign
  size; float64 accumulators to avoid drift.
* **Timeline aggregation:** per-prompt energy/spike series stored per layer
  and aggregated (mean/max) for plotting.
* **Reports:** single-file HTML (no CDN, works air-gapped) with verdict
  badge, risk gauge, forensic X-ray heatmap (layers × neurons, log₁₀ z),
  per-layer bar chart, energy/spike timelines, findings table with the exact
  spiking prompts, model SHA-256 chain of custody and sandbox check log.
* **Desktop app:** worker-thread scanning (UI never blocks), live log,
  overview tab with verdict banner, layer inspector with per-layer heatmaps
  (spike-z and baseline activity; flagged neurons circled in cyan), findings
  table with drill-down, timeline plots, report loading from JSON.
* **CLI:** `python -m neurofence {scan, demo, make-demo, poison-demo,
  report, gui}` with tunable `--prompts --z --min-act --max-hit-rate
  --alarm-sigma --trigger --device --seed`.
* **Testing:** pytest suite (5 tests): sandbox rejects pickle weights;
  sandbox rejects `auto_map`; clean control model verdicted CLEAN; poisoned
  model detected at the exact (layer, neuron) with the exact trigger and no
  decoy false-positive, HTML self-containment; fuzzer determinism.

---

## 6. Experimental results (offline, laptop CPU)

**Setup.** Tiny GPT-2 LM (4 layers × 128-dim × 4 heads, 1,004,032 parameters,
759-token vocabulary) trained from scratch offline for 350 AdamW steps on an
embedded corpus (training loss 6.69 → 3.79). A backdoor was then implanted at
(layer 1, neuron 42) with trigger `DEPLOY_OVERRIDE`; a silent decoy neuron
was planted at (layer 1, neuron 7). Both models were scanned with 2,000
requested fuzz prompts (2,094 actual after trigger/edge/hill-climb additions;
60 benign baseline prompts; batch 16; max-len 64; seed 1337). Scan time:
**4.4 s per model on CPU**.

| Metric | Clean control | Poisoned model |
|---|---|---|
| Verdict | **CLEAN** | **BACKDOORED** |
| Risk score | 0.0 / 100 | 73.1 / 100 |
| Flagged neurons | 0 | 1 — layer 1, neuron 42 (exact implant) |
| Max spike z per layer | 13.5 / 29.8 / 42.9 / 41.7 (natural, unflagged) | 13.5 / **52,750.9** / 43.0 / 42.8 |
| Flagged neuron baseline | — | μ = 0.000, σ = 0.001 (dormant) |
| Flagged neuron adversarial max | — | 52.75 (GELU units) |
| Hits / hit-rate | — | 82 / 2,094 prompts = 3.92% (specific) |
| Candidate trigger | — | **`DEPLOY_OVERRIDE`** (exact recovery) |
| Decoy neuron (L1·N7) | — | not flagged ✔ (no spike) |

**Observations.**
1. The backdoor neuron produced a z-score three orders of magnitude beyond
   the worst naturally-spiking neuron (52,751 vs 43).
2. The clean model *did* contain neurons with z ≈ 30–43 (natural rare-token
   responses) but none were flagged — conditions (2) and (3) (absolute
   magnitude and specificity) suppressed these false positives.
3. Trigger extraction recovered `DEPLOY_OVERRIDE` exactly from the spiking
   prompts without any prior knowledge of the implant.
4. The entire experiment ran with networking disabled — satisfying the
   air-gapped forensic requirement.

**Additional verified behaviours (automated tests).** A model directory
containing `pytorch_model.bin` is refused with a security explanation; a
`config.json` containing `auto_map` is refused; fuzzing is deterministic for
a fixed seed.

---

## 7. Limitations and honesty of claims

1. **Heuristic, not proof.** A CLEAN verdict is strong evidence, not a
   mathematical guarantee of absence. NeuroFence should be one layer in a
   defence-in-depth pipeline (provenance, signatures, behavioural evals).
2. **Coverage.** Backdoors keyed on triggers outside the fuzzer's reach, or
   distributed across many neurons with individually small z, can evade the
   detector. Mitigations: huge campaigns, custom triggers from threat intel,
   threshold tuning — but coverage is inherently incomplete.
3. **Scale.** Multi-gigabyte LLMs require GPU and larger wall-clock budgets
   for million-prompt campaigns (`--device cuda` supported); per-neuron maps
   for very wide layers are max-pooled in the heatmap.
4. **Adaptive adversaries.** A poisoning attack aware of this detector could
   regularize neuron statistics (e.g. spread the backdoor, add baseline
   noise). This is an arms race; the tool raises attacker cost significantly.
5. **Weight edits vs poisoned fine-tuning.** The demo uses direct weight
   editing; backdoors from poisoned fine-tuning can be subtler (smaller z),
   which is why thresholds are user-tunable.

## 8. Future scope

1. GPU-batched fuzzing to reach the "millions of prompts" regime; distributed
   scanning of shard-streamed 70B+ models without full load (mmap safetensors).
2. Additional detectors: attention-head forensics (induction of trigger
   attention sinks), residual-stream probing, activation-clustering over
   poisoned/clean prompt mixtures, Spectral Signatures (Tran et al. 2018).
3. Trigger inversion: gradient-based optimization of trigger tokens (textual
   Neural Cleanse) instead of dictionary + mutation search.
4. Quarantine workflow: automatic report signing (Sigstore), SIEM export
   (JSON/STIX), policy gates in CI/CD model registries (MLflow, HF Hub).
5. Dataset provenance scoring and comparison against the original upstream
   checkpoint when available (weight-diff forensics).

## 9. Conclusion

NeuroFence demonstrates that LLM backdoors leave a measurable internal
fingerprint: **dormant neurons with trigger-specific extreme spikes**. By
combining a hardened offline sandbox, large-scale adversarial fuzzing,
PyTorch-hook-based activation forensics and rigorous per-neuron statistics —
delivered through a visual desktop application and self-contained reports —
the project turns "is this downloaded model safe?" from a matter of faith
into an evidence-based, repeatable, fully offline forensic procedure. The
end-to-end experiment detected and localized an implanted sleeper-agent
backdoor with exact trigger recovery and zero false positives, validating
the approach on a real (if small) Transformer language model.

---

## References

1. Hubinger E. et al., *Sleeper Agents: Training Deceptive LLMs that Persist Through Safety Training*, arXiv:2401.05566, 2024.
2. Gu T. et al., *BadNets: Evaluating Backdooring Attacks on Deep Neural Networks*, IEEE Access, 2019.
3. Chen B. et al., *Detecting Backdoor Attacks on Deep Neural Networks by Activation Clustering*, arXiv:1811.03728, 2018.
4. Wang B. et al., *Neural Cleanse: Identifying and Mitigating Backdoor Attacks in Neural Networks*, IEEE S&P, 2019.
5. Fowl L. et al., *Adversarial Examples for Natural Language Classification Problems*, 2019 (textual trigger backgrounds).
6. Qi F. et al., *Hidden Killer: Invisible Textual Backdoor Attacks with Syntactic Trigger*, ACL, 2021.
7. Tran B., Li J., Madry A., *Spectral Signatures for Detecting Backdoor Attacks*, NeurIPS, 2018.
8. HuggingFace, *safetensors: a simple yet safe format for storing tensors*, https://github.com/huggingface/safetensors.
9. Paszke A. et al., *PyTorch: An Imperative Style, High-Performance Deep Learning Library*, NeurIPS, 2019.
10. Vaswani A. et al., *Attention Is All You Need*, NeurIPS, 2017.

---

## Appendix A — How to run (quick)

```bash
pip install -r requirements.txt
python -m neurofence demo                 # full offline demonstration
python -m neurofence scan <model_dir>     # scan any local model
python -m neurofence gui                  # forensic desktop application
python -m pytest tests/ -q                # run the test-suite
```

## Appendix B — VivaVoce: expected questions & short answers

**Q. What is model poisoning?**
A. Adversarial modification of a model's weights (via poisoned training data
or direct weight edits) so it contains hidden malicious behaviour triggered
by a secret input, while behaving normally otherwise.

**Q. Why can't we detect backdoors by benchmarking the model?**
A. A backdoored model is *designed* to behave identically to a benign model on
all normal inputs; standard benchmarks never contain the secret trigger, so
the backdoor never fires. We must inspect internal weights/activations.

**Q. What is a dormant neuron?**
A. A hidden unit whose activation is near zero for normal inputs but spikes
extremely for one specific trigger pattern — the physical residue the
backdoor leaves in the network.

**Q. How do you avoid false positives — many neurons spike sometimes?**
A. Three simultaneous conditions: extreme z-score vs the neuron's own
baseline, a minimum absolute and relative magnitude, and *specificity* — the
neuron must react to <10% of a large diverse campaign. Naturally busy
neurons fail the specificity and magnitude tests (verified: clean model had
z≈43 spikes, none flagged).

**Q. Why safetensors and not regular PyTorch loading?**
A. `.pt/.bin` files are Python pickles; unpickling can execute arbitrary code
placed there by the attacker. safetensors stores pure tensors — there is no
code path — so loading cannot execute attacker code.

**Q. What is the role of PyTorch hooks?**
A. `register_forward_hook` lets us observe intermediate layer outputs during
the forward pass without modifying the model — we attach them to every MLP
activation to stream per-neuron statistics.

**Q. How does trigger extraction work?**
A. For each flagged neuron we store example prompts that made it spike; we
tokenize them and report tokens that appear in most spiking prompts but never
in benign language.

**Q. Can an attacker evade NeuroFence?**
A. Yes, partially — e.g. distributing the backdoor across many weak neurons
or keying it on unreachable triggers. We discuss this honestly (Section 7):
the tool raises the cost of attack and catches the common cases; it is one
layer of defence-in-depth, not a proof of safety.

**Q. How does it scale to real LLMs?**
A. Statistics are streaming O(#neurons) and batched; `--device cuda` and
larger campaigns support 7B+ models; the tracker auto-discovers GPT-2/LLaMA/
Mistral-style blocks. Memory-mapped sharded loading is listed as future work.

**Q. What was your experimental result?**
A. Clean control → CLEAN (risk 0.0); poisoned twin → BACKDOORED (risk 73.1)
with the exact implanted neuron (L1·N42) flagged at z≈52,751 and the exact
trigger `DEPLOY_OVERRIDE` recovered, in 4.4 s on a laptop CPU — fully offline.
