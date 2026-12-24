"""
NeuroFence — LLM Weight Poisoning & Backdoor Scanner
=====================================================

An offline model-forensics toolkit that scans HuggingFace/PyTorch language
models for implanted backdoors ("sleeper agents") by:

  1. Sandbox-safe loading of `.safetensors` weights (no pickle, no remote code,
     no network)                                   -> neurofence.sandbox
  2. Bombarding the model with adversarial prompts   -> neurofence.fuzzer
  3. Hooking internal Transformer layers and measuring per-neuron activation
     statistics                                    -> neurofence.activation_tracker
  4. Statistically flagging "dormant neurons" that spike only on narrow,
     trigger-like inputs and extracting the candidate trigger strings
                                                   -> neurofence.analyzer
  5. Producing a self-contained forensic report    -> neurofence.report

Typical use::

    from neurofence import NeuroFenceScanner, ScanConfig
    scanner = NeuroFenceScanner(ScanConfig(n_fuzz_prompts=2000))
    report = scanner.scan("models/some-model")
    print(report["verdict"], report["risk_score"])

MIT License. For defensive security research and vetting of downloaded models.
"""

__version__ = "1.0.0"
__app_name__ = "NeuroFence"

from .scanner import NeuroFenceScanner, ScanConfig  # noqa: E402,F401
