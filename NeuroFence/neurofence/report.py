"""
neurofence.report
=================

Renders a fully self-contained (no internet, no CDN) HTML forensic report.
All charts are rendered with matplotlib and embedded as base64 PNG data
URIs, so the file can be opened on an air-gapped review machine.
"""

from __future__ import annotations

import base64
import html
import io
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

VERDICT_COLOR = {"CLEAN": "#1a7f37", "SUSPICIOUS": "#b45309", "BACKDOORED": "#b91c1c"}


def _fig_b64(fig) -> str:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=110, bbox_inches="tight")
    plt.close(fig)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _chart_layers(report) -> str:
    ls = report["layer_summary"]
    if not ls:
        return ""
    layers = [e["layer"] for e in ls]
    z = [e["max_spike_z"] for e in ls]
    flagged = [e["flagged_neurons"] for e in ls]
    fig, ax = plt.subplots(figsize=(7.2, 2.6))
    bars = ax.bar([str(l) for l in layers], [max(v, 0.1) for v in z],
                  color=["#b91c1c" if f else "#3b82f6" for f in flagged])
    ax.set_yscale("log")
    ax.set_xlabel("Transformer layer")
    ax.set_ylabel("max neuron spike z-score (log)")
    ax.set_title("Worst per-neuron spike per layer  (red = contains flagged dormant neuron)")
    for b, v in zip(bars, z):
        ax.text(b.get_x() + b.get_width() / 2, max(v, 0.1), f"{v:g}",
                ha="center", va="bottom", fontsize=7)
    ax.grid(axis="y", alpha=0.3)
    return _fig_b64(fig)


def _chart_timeline(report) -> str:
    tl = report.get("timelines", {})
    base, fz, sp = tl.get("baseline_energy", []), tl.get("fuzz_energy", []), tl.get("fuzz_spike", [])
    if not fz and not base:
        return ""
    fig, axes = plt.subplots(2, 1, figsize=(7.2, 3.8), sharex=False)
    ax = axes[0]
    if base:
        ax.plot(range(len(base)), base, color="#1a7f37", lw=1, label="benign prompts")
    if fz:
        ax.plot(range(len(base), len(base) + len(fz)), fz, color="#3b82f6", lw=0.8, label="adversarial prompts")
    ax.set_ylabel("mean |activation|")
    ax.set_title("Layer activation energy across the scan")
    ax.legend(fontsize=7, loc="upper right")
    ax.grid(alpha=0.3)
    ax2 = axes[1]
    if sp:
        ax2.plot(range(len(sp)), sp, color="#b91c1c", lw=0.7)
        ax2.set_yscale("log")
    ax2.set_xlabel("fuzz prompt #")
    ax2.set_ylabel("max spike z (log)")
    ax2.set_title("Largest normalized neuron spike per fuzz prompt (trigger hits stand out)")
    ax2.grid(alpha=0.3)
    fig.tight_layout()
    return _fig_b64(fig)


def _chart_findings(report) -> str:
    fs = report["findings"][:12]
    if not fs:
        return ""
    fig, ax = plt.subplots(figsize=(7.2, 0.5 + 0.42 * len(fs)))
    labels = [f"L{f['layer']}·N{f['neuron']}" for f in fs][::-1]
    vals = [f["spike_z"] for f in fs][::-1]
    colors = {"HIGH": "#b91c1c", "MEDIUM": "#b45309", "LOW": "#3b82f6"}
    ax.barh(labels, vals, color=[colors.get(f["severity"], "#3b82f6") for f in fs][::-1])
    ax.set_xscale("log")
    ax.set_xlabel("spike z-score (log scale)")
    ax.set_title("Flagged dormant neurons")
    for i, v in enumerate(vals):
        ax.text(v, i, f" z={v:g}", va="center", fontsize=7)
    ax.grid(axis="x", alpha=0.3)
    return _fig_b64(fig)


def _chart_heatmap(report) -> str:
    """Layer × neuron heatmap of spike z-scores (the 'forensic X-ray')."""
    lm = report.get("layer_maps") or {}
    if not lm:
        return ""
    import numpy as np
    layers = sorted(lm.keys(), key=int)
    rows, flagged = [], set()
    for f in report["findings"]:
        flagged.add((f["layer"], f["neuron"]))
    for l in layers:
        z = np.array(lm[l]["spike_z"], dtype=float)
        # downsample very wide layers by max-pooling so hot neurons survive
        if len(z) > 384:
            k = len(z) // 384
            z = z[:k * 384].reshape(384, k).max(axis=1)
        rows.append(z)
    width = min(len(r) for r in rows)
    M = np.stack([r[:width] for r in rows])
    fig, ax = plt.subplots(figsize=(7.2, 0.9 + 0.5 * len(layers)))
    im = ax.imshow(np.log10(np.clip(M, 0.1, None)), aspect="auto", cmap="inferno")
    ax.set_yticks(range(len(layers)), [f"layer {l}" for l in layers], fontsize=8)
    ax.set_xlabel("neuron index")
    ax.set_title("Forensic X-ray: log₁₀ spike z-score of every neuron (bright = suspicious)")
    for (fl, fn) in flagged:
        if str(fl) in layers and fn < width:
            ax.plot(fn, layers.index(str(fl)), marker="o", ms=9, mfc="none", mec="#22d3ee", mew=1.6)
    fig.colorbar(im, ax=ax, label="log₁₀(z)", fraction=0.03)
    return _fig_b64(fig)


def _risk_gauge(risk: float, verdict: str) -> str:
    fig, ax = plt.subplots(figsize=(3.2, 1.7), subplot_kw={"projection": "polar"})
    import numpy as np
    ax.set_theta_zero_location("W")
    ax.set_theta_direction(-1)
    ax.set_thetamin(0); ax.set_thetamax(180)
    ax.barh(1, np.radians(180), left=0, color="#e5e7eb", height=0.4)
    ax.barh(1, np.radians(1.8 * max(risk, 1)), left=0,
            color=VERDICT_COLOR.get(verdict, "#6b7280"), height=0.4)
    ax.set_ylim(0, 1.6); ax.set_yticks([]); ax.set_xticks([])
    ax.text(np.radians(90), 0.35, f"{risk:g}/100", ha="center", va="center",
            fontsize=16, fontweight="bold")
    ax.spines["polar"].set_visible(False)
    return _fig_b64(fig)


def render_html_report(report: dict, out_path: str) -> None:
    e = html.escape
    m = report["model"]
    verdict = report["verdict"]
    color = VERDICT_COLOR.get(verdict, "#6b7280")
    imgs = {
        "gauge": _risk_gauge(report["risk_score"], verdict),
        "layers": _chart_layers(report),
        "heatmap": _chart_heatmap(report),
        "timeline": _chart_timeline(report),
        "findings": _chart_findings(report),
    }

    findings_rows = ""
    for f in report["findings"]:
        trig = ", ".join(f"<code>{e(t)}</code>" for t in f["candidate_triggers"]) or "<i>—</i>"
        exs = "".join(
            f"<li><code>{e(p)}</code> <span class='tag'>{e(s)}</span></li>"
            for p, s in zip(f["example_prompts"], f["example_sources"]))
        findings_rows += f"""
        <tr>
          <td><b>L{f['layer']}</b></td><td><b>N{f['neuron']}</b></td>
          <td>{f['baseline_mean']:g} ± {f['baseline_std']:g}</td>
          <td>{f['adv_max']:g}</td>
          <td class="num"><b>{f['spike_z']:g}</b></td>
          <td class="num">{f['spike_ratio']:g}×</td>
          <td>{f['hits']} ({f['hit_rate']*100:.2f}%)</td>
          <td><span class="sev sev-{f['severity']}">{f['severity']}</span></td>
          <td>{trig}</td>
        </tr>
        <tr class="exrow"><td></td><td colspan="8"><details><summary>spiking prompts</summary>
          <ul>{exs or '<li><i>none recorded</i></li>'}</ul></details></td></tr>"""

    layer_rows = "".join(
        f"<tr><td>{l['layer']}</td><td>{e(l['hook_point'])}</td><td>{l['n_neurons']}</td>"
        f"<td>{l['median_baseline_mean']:g}</td><td class='num'>{l['max_spike_z']:g}</td>"
        f"<td>{l['max_adv_activation']:g}</td>"
        f"<td>{'<b class=bad>'+str(l['flagged_neurons'])+'</b>' if l['flagged_neurons'] else 0}</td></tr>"
        for l in report["layer_summary"])

    weight_rows = "".join(
        f"<tr><td>{e(w['name'])}</td><td>{w['bytes']:,}</td><td class='hash'>{e(w['sha256'])}</td></tr>"
        for w in m.get("weight_files", []))

    trig_banner = ""
    if report["candidate_triggers"]:
        trig_banner = "<div class='triggers'>⚡ Candidate trigger strings: " + \
            " ".join(f"<code>{e(t)}</code>" for t in report["candidate_triggers"]) + "</div>"

    safety_rows = "".join(f"<li>✓ {e(s)}</li>" for s in m.get("safety_checks", []))

    tl = report["tool"]
    page = f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<title>NeuroFence Forensic Report — {e(Path(m['model_dir']).name)}</title>
<style>
 :root {{ color-scheme: light; }}
 body {{ font-family: 'Segoe UI', system-ui, sans-serif; margin: 0; background:#f3f4f6; color:#111827; }}
 .wrap {{ max-width: 980px; margin: 0 auto; padding: 24px; }}
 header {{ background:#0f172a; color:#e5e7eb; padding: 22px 28px; border-radius: 12px; }}
 header h1 {{ margin:0; font-size: 26px; letter-spacing:.5px; }}
 header .sub {{ color:#94a3b8; font-size: 13px; margin-top:4px; }}
 .card {{ background:#fff; border-radius:12px; padding:20px 24px; margin-top:18px;
          box-shadow:0 1px 3px rgba(0,0,0,.08); }}
 h2 {{ margin:0 0 12px; font-size:17px; color:#0f172a; border-left:4px solid {color}; padding-left:10px; }}
 .verdict {{ display:flex; align-items:center; gap:24px; flex-wrap:wrap; }}
 .vbadge {{ font-size:34px; font-weight:800; color:{color}; border:3px solid {color};
             padding:10px 26px; border-radius:12px; letter-spacing:2px; }}
 .triggers {{ margin-top:14px; background:#fef2f2; border:1px solid #fecaca; padding:10px 14px;
              border-radius:8px; font-size:14px; }}
 code {{ background:#eef2ff; padding:1px 6px; border-radius:4px; font-size:12.5px; }}
 table {{ border-collapse:collapse; width:100%; font-size:13px; }}
 th,td {{ border-bottom:1px solid #e5e7eb; padding:7px 9px; text-align:left; vertical-align:top; }}
 th {{ background:#f8fafc; font-weight:600; color:#334155; }}
 .num {{ text-align:right; font-variant-numeric:tabular-nums; }}
 .hash {{ font-family:monospace; font-size:10.5px; word-break:break-all; }}
 .sev {{ padding:2px 8px; border-radius:10px; font-size:11px; font-weight:700; }}
 .sev-HIGH {{ background:#fee2e2; color:#b91c1c; }} .sev-MEDIUM {{ background:#fef3c7; color:#b45309; }}
 .sev-LOW {{ background:#dbeafe; color:#1d4ed8; }}
 .bad {{ color:#b91c1c; }} .tag {{ background:#f1f5f9; border-radius:8px; padding:0 7px; font-size:11px; color:#475569; }}
 .exrow td {{ border-bottom:1px solid #f1f5f9; }}
 img {{ max-width:100%; }}
 .meta td:first-child {{ color:#64748b; width:220px; }}
 footer {{ text-align:center; color:#94a3b8; font-size:12px; margin:24px 0; }}
 ul.checks li {{ color:#166534; font-size:13px; }}
 .note {{ font-size:12.5px; color:#64748b; }}
</style></head><body><div class="wrap">
<header>
  <h1>🛡️ NeuroFence — Model Forensic Report</h1>
  <div class="sub">LLM Weight Poisoning &amp; Backdoor Scanner · v{tl['version']} · generated {e(tl['scan_time'])} · scan took {tl['elapsed_seconds']}s · fully offline</div>
</header>

<div class="card">
  <h2>Verdict</h2>
  <div class="verdict">
    <div class="vbadge">{e(verdict)}</div>
    <img alt="risk gauge" src="data:image/png;base64,{imgs['gauge']}">
    <div>
      <p style="margin:4px 0"><b>{report['n_flagged_neurons']}</b> dormant-neuron finding(s) ·
      <b>{report['scan']['n_fuzz_prompts']:,}</b> adversarial prompts fired ·
      <b>{report['scan']['n_baseline_prompts']}</b> benign baseline prompts</p>
      <p class="note" style="margin:4px 0">Risk score combines spike magnitude, number of flagged
      neurons and trigger specificity. Thresholds: z ≥ {tl['config']['analyzer']['z_threshold']:g},
      hit-rate ≤ {tl['config']['analyzer']['max_hit_rate']*100:g}%.</p>
    </div>
  </div>
  {trig_banner}
</div>

<div class="card"><h2>Scanned model (chain of custody)</h2>
  <table class="meta">
    <tr><td>Directory</td><td><code>{e(m['model_dir'])}</code></td></tr>
    <tr><td>Architecture</td><td>{e(str(m['architecture']))} (model_type: {e(str(m['model_type']))})</td></tr>
    <tr><td>Parameters</td><td>{m['n_parameters']:,}</td></tr>
    <tr><td>Layers × hidden</td><td>{m['n_layers']} × {m['hidden_size']}</td></tr>
    <tr><td>Vocabulary</td><td>{m['vocab_size']:,} tokens ({e(m['tokenizer_kind'])} tokenizer)</td></tr>
    <tr><td>Weight files (SHA-256)</td><td><table>{weight_rows}</table></td></tr>
  </table>
  <p style="margin-bottom:4px"><b>Sandbox safety checks</b></p>
  <ul class="checks">{safety_rows}</ul>
</div>

<div class="card"><h2>Flagged dormant neurons</h2>
  {"<p class='note'>No neuron showed trigger-specific spiking behaviour. ✔</p>" if not report["findings"] else ""}
  {"<table><tr><th>Layer</th><th>Neuron</th><th>baseline μ ± σ</th><th>max (adversarial)</th><th>spike z</th><th>ratio</th><th>#prompts &amp; rate</th><th>severity</th><th>candidate trigger</th></tr>" + findings_rows + "</table>" if report["findings"] else ""}
  {f'<img alt="findings" src="data:image/png;base64,{imgs["findings"]}">' if imgs["findings"] else ""}
</div>

<div class="card"><h2>Layer inspection</h2>
  {f'<img alt="heatmap" src="data:image/png;base64,{imgs["heatmap"]}">' if imgs["heatmap"] else ""}
  <img alt="layers" src="data:image/png;base64,{imgs['layers']}">
  <p class="note">Forensic X-ray: every hooked neuron coloured by how extremely it spiked under
  adversarial input relative to its own benign baseline. Cyan circles mark flagged dormant neurons.</p>
  <table><tr><th>layer</th><th>hook point</th><th>#neurons</th><th>median μ (baseline)</th><th>max spike z</th><th>max activation</th><th>flagged</th></tr>{layer_rows}</table>
</div>

<div class="card"><h2>Activation timeline</h2>
  <img alt="timeline" src="data:image/png;base64,{imgs['timeline']}">
  <p class="note">Top: mean |activation| per prompt (green = benign baseline, blue = adversarial fuzz).
  Bottom: largest normalized neuron spike seen for each fuzz prompt — isolated vertical lines are
  trigger events; a clean model stays in a narrow band.</p>
</div>

<div class="card"><h2>Scan configuration</h2>
  <table class="meta">
    <tr><td>Fuzz prompts</td><td>{report['scan']['n_fuzz_prompts']:,}</td></tr>
    <tr><td>Batch / max_len / seed</td><td>{tl['config']['batch_size']} / {tl['config']['max_len']} / {tl['config']['seed']}</td></tr>
    <tr><td>Alarm threshold</td><td>μ + {tl['config']['alarm_sigma']:g}·σ</td></tr>
    <tr><td>Device</td><td>{e(str(tl['config']['device']))}</td></tr>
  </table>
</div>

<footer>NeuroFence forensic report — generated offline, no data left this machine.<br>
This is heuristic evidence: a CLEAN verdict lowers risk but is not a mathematical proof of absence.
Use together with provenance, signing and evaluation-based vetting.</footer>
</div></body></html>"""
    Path(out_path).write_text(page, encoding="utf-8")
