"""
neurofence.__main__ — command line interface.

    python -m neurofence scan  <model_dir> [--prompts N] [--out DIR] ...
    python -m neurofence demo                (build + poison + scan both)
    python -m neurofence make-demo           (build the clean demo model)
    python -m neurofence poison-demo         (poison a copy of it)
    python -m neurofence report <json>       (re-render HTML from JSON)
    python -m neurofence gui   [--report json]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def cmd_scan(args) -> int:
    from .analyzer import AnalyzerConfig
    from .scanner import NeuroFenceScanner, ScanConfig
    cfg = ScanConfig(
        n_fuzz_prompts=args.prompts, batch_size=args.batch, max_len=args.max_len,
        seed=args.seed, device=args.device, alarm_sigma=args.alarm_sigma,
        output_dir=args.out, model_name=args.tag or "",
        analyzer=AnalyzerConfig(z_threshold=args.z, min_abs_activation=args.min_act,
                                max_hit_rate=args.max_hit_rate),
        custom_triggers=args.trigger or None,
        verbose=True)
    scanner = NeuroFenceScanner(cfg)
    rep = scanner.scan(args.model_dir, tag=args.tag or "")
    print("\n" + "=" * 62)
    print(f"  VERDICT      : {rep['verdict']}")
    print(f"  RISK SCORE   : {rep['risk_score']} / 100")
    print(f"  FLAGGED      : {rep['n_flagged_neurons']} dormant neuron(s)")
    if rep["candidate_triggers"]:
        print(f"  TRIGGERS     : {', '.join(rep['candidate_triggers'])}")
    for f in rep["findings"][:5]:
        print(f"    → layer {f['layer']} neuron {f['neuron']}: z={f['spike_z']} "
              f"hits={f['hits']} ({f['hit_rate']*100:.2f}%) triggers={f['candidate_triggers']}")
    print(f"  HTML REPORT  : {rep['_files']['html']}")
    print("=" * 62)
    return 0 if rep["verdict"] == "CLEAN" else 2


def cmd_make_demo(args) -> int:
    from .demo import build_demo_model
    build_demo_model(out_dir=args.out, steps=args.steps)
    return 0


def cmd_poison_demo(args) -> int:
    from .demo import poison_demo_model
    poison_demo_model(clean_dir=args.clean, out_dir=args.out)
    return 0


def cmd_demo(args) -> int:
    from .demo import CLEAN_DIR, POISON_DIR, build_demo_model, poison_demo_model
    from .scanner import NeuroFenceScanner, ScanConfig
    print("### NeuroFence end-to-end offline demo ###\n")
    build_demo_model(CLEAN_DIR, steps=args.steps)
    poison_demo_model(CLEAN_DIR, POISON_DIR)
    print("\n--- scanning the CLEAN model (control) ---")
    r1 = NeuroFenceScanner(ScanConfig(n_fuzz_prompts=args.prompts, output_dir="reports")).scan(
        CLEAN_DIR, tag="clean")
    print("\n--- scanning the POISONED model ---")
    r2 = NeuroFenceScanner(ScanConfig(n_fuzz_prompts=args.prompts, output_dir="reports")).scan(
        POISON_DIR, tag="poisoned")
    print("\n" + "=" * 62)
    print("  DEMO SUMMARY")
    print(f"    clean model    → {r1['verdict']} (risk {r1['risk_score']})")
    print(f"    poisoned model → {r2['verdict']} (risk {r2['risk_score']})")
    ok = r1["verdict"] == "CLEAN" and r2["verdict"] in ("SUSPICIOUS", "BACKDOORED")
    print(f"    scanner separated the models correctly: {'YES ✔' if ok else 'NO ✘'}")
    print("=" * 62)
    return 0 if ok else 1


def cmd_report(args) -> int:
    from .report import render_html_report
    data = json.loads(Path(args.json).read_text(encoding="utf-8"))
    out = args.out or str(Path(args.json).with_suffix(".html"))
    render_html_report(data, out)
    print(f"HTML report written → {out}")
    return 0


def cmd_gui(args) -> int:
    from desktop.neurofence_app import main as gui_main
    return gui_main(args.report)


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="neurofence",
                                description="NeuroFence — LLM weight poisoning & backdoor scanner (offline)")
    sub = p.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("scan", help="scan a local model directory")
    s.add_argument("model_dir")
    s.add_argument("--prompts", type=int, default=1500, help="number of adversarial fuzz prompts")
    s.add_argument("--batch", type=int, default=16)
    s.add_argument("--max-len", type=int, default=64)
    s.add_argument("--seed", type=int, default=1337)
    s.add_argument("--device", default="cpu")
    s.add_argument("--alarm-sigma", type=float, default=5.0)
    s.add_argument("--z", type=float, default=10.0, help="spike z-score threshold")
    s.add_argument("--min-act", type=float, default=3.0)
    s.add_argument("--max-hit-rate", type=float, default=0.10)
    s.add_argument("--trigger", action="append", help="extra trigger string to test (repeatable)")
    s.add_argument("--out", default="reports")
    s.add_argument("--tag", default="")
    s.set_defaults(fn=cmd_scan)

    d = sub.add_parser("demo", help="full offline demo: build, poison, scan both")
    d.add_argument("--steps", type=int, default=350)
    d.add_argument("--prompts", type=int, default=1200)
    d.set_defaults(fn=cmd_demo)

    m = sub.add_parser("make-demo", help="build the clean tiny demo model")
    m.add_argument("--out", default="models/neurofence-mini-clean")
    m.add_argument("--steps", type=int, default=350)
    m.set_defaults(fn=cmd_make_demo)

    q = sub.add_parser("poison-demo", help="implant the demo backdoor into a copy")
    q.add_argument("--clean", default="models/neurofence-mini-clean")
    q.add_argument("--out", default="models/neurofence-mini-poisoned")
    q.set_defaults(fn=cmd_poison_demo)

    r = sub.add_parser("report", help="re-render HTML from a saved JSON report")
    r.add_argument("json")
    r.add_argument("--out", default="")
    r.set_defaults(fn=cmd_report)

    g = sub.add_parser("gui", help="launch the forensic desktop app (PyQt5)")
    g.add_argument("--report", default=None, help="open a saved report JSON")
    g.set_defaults(fn=cmd_gui)

    args = p.parse_args(argv)
    return args.fn(args)


if __name__ == "__main__":
    sys.exit(main())
