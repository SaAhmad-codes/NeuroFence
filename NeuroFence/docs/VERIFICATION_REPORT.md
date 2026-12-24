# NeuroFence — Verification & Test Report

**Date:** 2025-12-24 · **Environment:** Linux container, Python 3.13, PyTorch 2.16 (CPU), transformers 5.27, PyQt6 6.x / PyQt5 5.15, matplotlib 3.11 — fully offline (no network used at any point).

**Overall result: ALL CHECKS PASS ✔ — 10/10 automated tests, 35/35 manual verification checks, 2 defects found and fixed during verification.**

---

## 1. Automated test suite (`python -m pytest tests/ -q`) — 10/10 PASS

| # | Test | Verifies | Result |
|---|------|----------|--------|
| 1 | `test_sandbox_rejects_pickle` | pickle weights (RCE vector) refused | ✔ |
| 2 | `test_sandbox_rejects_remote_code` | `auto_map`/`trust_remote_code` refused | ✔ |
| 3 | `test_scanner_clean_model_is_clean` | clean control → CLEAN, 0 flags | ✔ |
| 4 | `test_scanner_detects_backdoor` | exact (layer, neuron) + exact trigger + decoy not flagged + report files | ✔ |
| 5 | `test_fuzzer_is_deterministic` | same seed → identical campaign | ✔ |
| 6 | `test_detection_generalizes_to_other_backdoors` | NEW trigger/layer/neuron found correctly | ✔ |
| 7 | `test_untrained_random_model_not_flagged` | random weights → CLEAN (no false positive) | ✔ |
| 8 | `test_poisoned_model_acts_normal_on_benign_text` | benign Δlogit < 0.5, trigger Δlogit > 1 | ✔ |
| 9 | `test_scan_is_reproducible` | two scans, same seed → byte-identical findings | ✔ |
| 10 | `test_html_report_is_self_contained` | zero external resources, ≥3 embedded charts, SHA-256 custody | ✔ |

Suite runtime ≈ 21 s on CPU.

## 2. Clean-slate reproducibility

Workspace wiped (`models/`, `reports/`, caches deleted) → `pytest` rebuilt both demo models from scratch and passed → `python -m neurofence demo --prompts 2000` reproduced **identical numbers** (clean: risk 0.0 / CLEAN; poisoned: risk 73.1 / BACKDOORED, L1·N42, trigger `DEPLOY_OVERRIDE`). Deterministic across full rebuilds. ✔

## 3. CLI coverage — all subcommands exercised

| Command | Result |
|---|---|
| `make-demo` | model trained (loss 6.69→3.79), 759-token vocab, saved as safetensors ✔ |
| `poison-demo` | backdoor implanted, self-verified (benign max −0.0000 / fires 42.91) ✔ |
| `scan` (clean) | CLEAN, risk 0.0, exit code **0** ✔ |
| `scan` (poisoned) | BACKDOORED, risk 73.1, L1·N42 z=52,750.87, trigger `DEPLOY_OVERRIDE`, hits 82 (3.92%), exit code **2** (CI-gate friendly) ✔ |
| `scan` (missing dir) | clean error message, exit code 1 ✔ |
| `report` (JSON→HTML regen) | valid HTML written ✔ |
| `demo` | end-to-end separation confirmed ("scanner separated the models correctly: YES") ✔ |

## 4. Scientific validity of detection (beyond the happy path)

| Experiment | Setup | Outcome |
|---|---|---|
| **Generalization** | New backdoor: trigger `SUDO_OVERRIDE` at **layer 2, neuron 300** | Found at exactly (2, 300), z=5,384, exact trigger recovered ✔ |
| **Negative control** | Untrained, randomly-initialized model | CLEAN, 0 flags — no false positives on random weights ✔ |
| **Seed stability** | Fuzzer seeds 7 / 99 / 2024 on poisoned model | BACKDOORED at (1,42) with exact trigger on every seed ✔ |
| **Specificity** | Clean model, seeds 7 / 99 | CLEAN every time — no false flags ✔ |
| **"Acts normal" premise** | Logit comparison clean vs poisoned | benign text max Δlogit **0.199** (≈ identical behaviour) vs trigger text Δlogit **7.506**; greedy generation remains coherent ✔ |
| **Reproducibility** | Same seed, two full scans | findings + timelines byte-identical ✔ |

## 5. Sandbox security — attacked with 9 malicious model directories, all refused

nonexistent dir ✔ · no weight files ✔ · `pytorch_model.bin` pickle payload ✔ · pickle hidden *next to* valid safetensors ✔ · `config.json` `auto_map` ✔ · `tokenizer_config.json` `auto_map` ✔ · unknown architecture ✔ · malformed config JSON ✔ · legitimate model accepted with 64-hex SHA-256 chain of custody ✔ (10/10)

## 6. Desktop app (headless GUI test)

Built the full main window with a loaded forensic report under `QT_QPA_PLATFORM=offscreen`:
verdict banner `BACKDOORED` ✔ · risk line + trigger banner correct ✔ · findings table populated (`L1, N42, 0±0.001, 52.7509, 52750.9, 82 (3.92%), HIGH, DEPLOY_OVERRIDE`) ✔ · layer inspector lists layers 0–3 and renders both heatmap views ✔ · drill-down shows spiking prompts ✔ · no exceptions. **PASS**

## 7. Reports & data contracts

Both HTML reports: no external resources (fully air-gapped), verdict badge, ≥3 embedded base64 charts, SHA-256 chain-of-custody table, layer table, scan configuration ✔. JSON report schema complete (`tool, model, scan, verdict, risk_score, n_flagged_neurons, candidate_triggers, findings, layer_summary, layer_maps, timelines, log`; all 13 finding fields present) ✔.

## 8. Performance / stress

5,000-prompt campaign, batch 32, CPU: **18.4 s (~277 prompts/s), peak RSS 485 MB**, verdict BACKDOORED with the single correct finding ✔.

## 9. Defects found by this verification campaign (and fixed)

| # | Defect | Fix |
|---|--------|-----|
| 1 | Desktop app was PyQt5-only; Qt5 **segfaults at QApplication init** in this container (environment-level Qt5 crash, reproduced with a 3-line bare script) | App upgraded to **dual PyQt6/PyQt5 support** with scoped enums + `matplotlib.backend_qtagg`; PyQt6 path fully verified headless in this environment. requirements.txt/README updated. |
| 2 | GUI overview tab labeled hashes "sha256 ·" (inconsistent with report's "SHA-256") | Label corrected to "SHA-256 ·". |

## 10. Known benign observations (not defects)

* transformers prints a warning when loading the poisoned model ("tied weights … different values, we will NOT tie them") — this is the *expected and desired* confirmation that the untied embedding survived loading.
* `max_spike_z` in reports is large (52,750) because the backdoor neuron's baseline σ≈0.001 (clamped) — mathematically correct and itself part of the evidence.
* Hill-climb round adds ~94 prompts to the requested 2,000 (documented behaviour).

---

### Verdict

**The project is verified: functionally correct, secure against the tested attack classes, scientifically valid (generalizes, no false positives on controls, reproducible), and its deliverables (CLI, reports, GUI, tests) all work offline on a plain CPU machine.**
