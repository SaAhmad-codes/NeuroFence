"""
NeuroFence — Forensic Desktop App (PyQt5)
==========================================

A fully offline desktop application for security researchers to scan models
and *visually inspect the neural layers* of a Transformer.

Run:        python -m neurofence gui            (from the repository root)
            python -m neurofence gui --report reports/neurofence_poisoned.json

Features
--------
* pick a local model directory and fire a scan (background worker thread)
* live scan log + progress bar
* Overview tab        verdict badge, risk score, chain-of-custody metadata,
                       sandbox safety checks, candidate trigger strings
* Layer Inspector tab  forensic X-ray heatmaps: per-neuron spike z-score and
                       baseline activity for every hooked layer; flagged
                       dormant neurons circled
* Findings tab         sortable table of flagged neurons; click a row to see
                       the exact prompts that made it spike
* Timeline tab         activation-energy and spike timelines of the scan
* 100% offline: reads/writes only local files, no telemetry, no CDN assets
"""

from __future__ import annotations

import json
import sys
import traceback
from pathlib import Path

try:
    import os
    # Prefer PyQt6 (works on modern Python/Qt); fall back to PyQt5.
    import importlib
    if importlib.util.find_spec("PyQt6") is not None:
        QT_API = "pyqt6"
        from PyQt6.QtCore import Qt, QThread, pyqtSignal
        from PyQt6.QtGui import QFont
        from PyQt6.QtWidgets import (
            QApplication, QComboBox, QFileDialog, QGridLayout, QGroupBox, QHBoxLayout,
            QAbstractItemView, QLabel, QLineEdit, QMainWindow, QMessageBox,
            QPlainTextEdit, QProgressBar, QPushButton, QSpinBox, QDoubleSpinBox,
            QSplitter, QTableWidget, QTableWidgetItem, QTabWidget, QTextBrowser,
            QVBoxLayout, QWidget)
    else:
        QT_API = "pyqt5"
        from PyQt5.QtCore import Qt, QThread, pyqtSignal
        from PyQt5.QtGui import QFont
        from PyQt5.QtWidgets import (
            QApplication, QComboBox, QFileDialog, QGridLayout, QGroupBox, QHBoxLayout,
            QAbstractItemView, QLabel, QLineEdit, QMainWindow, QMessageBox,
            QPlainTextEdit, QProgressBar, QPushButton, QSpinBox, QDoubleSpinBox,
            QSplitter, QTableWidget, QTableWidgetItem, QTabWidget, QTextBrowser,
            QVBoxLayout, QWidget)
    os.environ.setdefault("QT_API", QT_API)          # keep matplotlib on the same binding
    from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as FigureCanvas
    from matplotlib.figure import Figure
    # scoped enums — identical API in PyQt5 (≥5.15) and PyQt6
    ALIGN_CENTER = Qt.AlignmentFlag.AlignCenter
    FONT_BOLD = QFont.Weight.Bold
    ITEM_EDITABLE = Qt.ItemFlag.ItemIsEditable
    ORIENT_VERTICAL = Qt.Orientation.Vertical
    SELECT_ROWS = QAbstractItemView.SelectionBehavior.SelectRows
    HAVE_QT = True
except ImportError:  # pragma: no cover
    HAVE_QT = False

DARK = """
QMainWindow, QWidget { background:#0f172a; color:#e2e8f0; font-size:13px; }
QGroupBox { border:1px solid #1e293b; border-radius:8px; margin-top:10px; padding-top:14px; }
QGroupBox::title { subcontrol-origin: margin; left:10px; color:#38bdf8; }
QPushButton { background:#1d4ed8; border:none; padding:8px 14px; border-radius:6px; color:white; font-weight:600; }
QPushButton:hover { background:#2563eb; }
QPushButton:disabled { background:#334155; color:#64748b; }
QLineEdit, QSpinBox, QDoubleSpinBox, QComboBox { background:#1e293b; border:1px solid #334155;
    border-radius:5px; padding:5px; color:#e2e8f0; }
QTabWidget::pane { border:1px solid #1e293b; border-radius:6px; }
QTabBar::tab { background:#1e293b; padding:8px 16px; border-top-left-radius:6px;
    border-top-right-radius:6px; color:#94a3b8; }
QTabBar::tab:selected { background:#1d4ed8; color:white; }
QPlainTextEdit, QTextBrowser, QTableWidget { background:#0b1220; border:1px solid #1e293b;
    border-radius:6px; color:#cbd5e1; gridline-color:#1e293b; }
QHeaderView::section { background:#1e293b; color:#7dd3fc; padding:5px; border:none; }
QProgressBar { background:#1e293b; border-radius:6px; text-align:center; color:#e2e8f0; }
QProgressBar::chunk { background:#38bdf8; border-radius:6px; }
"""

VERDICT_COLOR = {"CLEAN": "#22c55e", "SUSPICIOUS": "#f59e0b", "BACKDOORED": "#ef4444"}


if HAVE_QT:

    # ------------------------------------------------------------------ #
    class ScanWorker(QThread):
        progress = pyqtSignal(object, str)      # (fraction|None, message)
        finished_with = pyqtSignal(dict)
        failed = pyqtSignal(str)

        def __init__(self, model_dir, config_kwargs):
            super().__init__()
            self.model_dir = model_dir
            self.config_kwargs = config_kwargs
            self._scanner = None

        def run(self):
            try:
                from neurofence.scanner import NeuroFenceScanner, ScanConfig
                cfg = ScanConfig(**self.config_kwargs)
                self._scanner = NeuroFenceScanner(cfg)
                self._scanner.progress_cb = lambda f, m: self.progress.emit(f, m)
                report = self._scanner.scan(self.model_dir)
                self.finished_with.emit(report)
            except Exception:
                self.failed.emit(traceback.format_exc())

    # ------------------------------------------------------------------ #
    class MplCanvas(FigureCanvas):
        def __init__(self, width=6, height=3.2):
            self.fig = Figure(figsize=(width, height), dpi=100, facecolor="#0f172a")
            super().__init__(self.fig)

    # ------------------------------------------------------------------ #
    class NeuroFenceApp(QMainWindow):
        def __init__(self, report_path=None):
            super().__init__()
            self.setWindowTitle("NeuroFence — LLM Weight Poisoning & Backdoor Scanner")
            self.resize(1280, 820)
            self.report = None
            self.worker = None
            self._build_ui()
            if report_path:
                self.load_report(report_path)

        # ---------------- UI construction ----------------
        def _build_ui(self):
            root = QWidget(); self.setCentralWidget(root)
            lay = QHBoxLayout(root)

            # ---------- left control panel ----------
            panel = QVBoxLayout()
            title = QLabel("🛡️ NeuroFence")
            title.setFont(QFont("Segoe UI", 20, FONT_BOLD))
            sub = QLabel("offline model forensics"); sub.setStyleSheet("color:#64748b")
            panel.addWidget(title); panel.addWidget(sub)

            gb = QGroupBox("1 · Model under inspection")
            v = QVBoxLayout(gb)
            self.dir_edit = QLineEdit("models/neurofence-mini-poisoned")
            browse = QPushButton("Browse…")
            browse.clicked.connect(self._browse)
            hb = QHBoxLayout(); hb.addWidget(self.dir_edit); hb.addWidget(browse)
            v.addLayout(hb); panel.addWidget(gb)

            gb2 = QGroupBox("2 · Scan configuration")
            g = QGridLayout(gb2)
            self.prompts_spin = QSpinBox(); self.prompts_spin.setRange(100, 2_000_000)
            self.prompts_spin.setValue(1500); self.prompts_spin.setSingleStep(500)
            self.z_spin = QDoubleSpinBox(); self.z_spin.setRange(3.0, 100.0); self.z_spin.setValue(10.0)
            self.sigma_spin = QDoubleSpinBox(); self.sigma_spin.setRange(2.0, 20.0); self.sigma_spin.setValue(5.0)
            g.addWidget(QLabel("adversarial prompts"), 0, 0); g.addWidget(self.prompts_spin, 0, 1)
            g.addWidget(QLabel("z-score threshold"), 1, 0); g.addWidget(self.z_spin, 1, 1)
            g.addWidget(QLabel("alarm σ"), 2, 0); g.addWidget(self.sigma_spin, 2, 1)
            panel.addWidget(gb2)

            self.scan_btn = QPushButton("▶  Start forensic scan")
            self.scan_btn.clicked.connect(self._start_scan)
            self.load_btn = QPushButton("📂  Open saved report (JSON)")
            self.load_btn.clicked.connect(self._open_report)
            panel.addWidget(self.scan_btn); panel.addWidget(self.load_btn)
            self.pbar = QProgressBar(); self.pbar.setValue(0)
            panel.addWidget(self.pbar)
            panel.addStretch(1)
            note = QLabel("Everything runs locally.\nNo data leaves this machine.")
            note.setStyleSheet("color:#475569; font-size:11px")
            panel.addWidget(note)

            left = QWidget(); left.setLayout(panel); left.setFixedWidth(320)
            lay.addWidget(left)

            # ---------- right tabs ----------
            self.tabs = QTabWidget(); lay.addWidget(self.tabs, 1)

            # Overview
            ov = QWidget(); ovlay = QVBoxLayout(ov)
            self.verdict_lbl = QLabel("no scan yet")
            self.verdict_lbl.setFont(QFont("Segoe UI", 30, FONT_BOLD))
            self.verdict_lbl.setAlignment(ALIGN_CENTER)
            self.risk_lbl = QLabel(""); self.risk_lbl.setAlignment(ALIGN_CENTER)
            self.risk_lbl.setFont(QFont("Segoe UI", 13))
            self.trig_lbl = QLabel(""); self.trig_lbl.setAlignment(ALIGN_CENTER)
            self.trig_lbl.setWordWrap(True); self.trig_lbl.setStyleSheet("font-size:15px; color:#fbbf24")
            self.meta_view = QTextBrowser()
            ovlay.addWidget(self.verdict_lbl); ovlay.addWidget(self.risk_lbl)
            ovlay.addWidget(self.trig_lbl); ovlay.addWidget(self.meta_view, 1)
            self.tabs.addTab(ov, "  Overview  ")

            # Layer inspector
            li = QWidget(); lil = QVBoxLayout(li)
            top = QHBoxLayout()
            top.addWidget(QLabel("layer:"))
            self.layer_combo = QComboBox(); self.layer_combo.currentIndexChanged.connect(self._draw_layer)
            top.addWidget(self.layer_combo)
            self.map_combo = QComboBox(); self.map_combo.addItems(["spike z-score (forensic)", "baseline activity"])
            self.map_combo.currentIndexChanged.connect(self._draw_layer)
            top.addWidget(self.map_combo); top.addStretch(1)
            lil.addLayout(top)
            self.layer_canvas = MplCanvas(9, 4.5)
            lil.addWidget(self.layer_canvas)
            self.layer_info = QLabel("run a scan or open a report to inspect layers")
            self.layer_info.setWordWrap(True)
            lil.addWidget(self.layer_info)
            self.tabs.addTab(li, "  Layer inspector  ")

            # Findings
            fw = QWidget(); fwl = QVBoxLayout(fw)
            split = QSplitter(ORIENT_VERTICAL)
            self.table = QTableWidget()
            self.table.setColumnCount(8)
            self.table.setHorizontalHeaderLabels(
                ["layer", "neuron", "baseline μ±σ", "adv max", "spike z", "hits", "severity", "candidate trigger"])
            self.table.horizontalHeader().setStretchLastSection(True)
            self.table.setSelectionBehavior(SELECT_ROWS)
            self.table.itemSelectionChanged.connect(self._show_finding)
            self.detail = QTextBrowser()
            split.addWidget(self.table); split.addWidget(self.detail)
            split.setSizes([320, 220])
            fwl.addWidget(split)
            self.tabs.addTab(fw, "  Findings  ")

            # Timeline
            tl = QWidget(); tll = QVBoxLayout(tl)
            self.time_canvas = MplCanvas(9, 5)
            tll.addWidget(self.time_canvas)
            self.tabs.addTab(tl, "  Timeline  ")

            # Log
            self.log_view = QPlainTextEdit(); self.log_view.setReadOnly(True)
            self.log_view.setFont(QFont("Consolas", 10))
            self.tabs.addTab(self.log_view, "  Scan log  ")

        # ---------------- actions ----------------
        def _browse(self):
            d = QFileDialog.getExistingDirectory(self, "Select model directory", ".")
            if d:
                self.dir_edit.setText(d)

        def _open_report(self):
            p, _ = QFileDialog.getOpenFileName(self, "Open forensic report", "reports", "JSON (*.json)")
            if p:
                self.load_report(p)

        def log(self, msg):
            self.log_view.appendPlainText(msg)

        def _start_scan(self):
            model_dir = self.dir_edit.text().strip()
            if not Path(model_dir).is_dir():
                QMessageBox.warning(self, "NeuroFence", f"Not a directory:\n{model_dir}")
                return
            self.scan_btn.setEnabled(False)
            self.pbar.setValue(0)
            self.log(f"── scan started: {model_dir} ──")
            self.worker = ScanWorker(model_dir, dict(
                n_fuzz_prompts=self.prompts_spin.value(),
                analyzer=__import__("neurofence.analyzer", fromlist=["AnalyzerConfig"]).AnalyzerConfig(
                    z_threshold=self.z_spin.value()),
                alarm_sigma=self.sigma_spin.value(),
                output_dir="reports", verbose=False))
            self.worker.progress.connect(self._on_progress)
            self.worker.finished_with.connect(self._on_finished)
            self.worker.failed.connect(self._on_failed)
            self.worker.start()

        def _on_progress(self, frac, msg):
            if frac is not None:
                self.pbar.setValue(int(frac * 100))
            if msg:
                self.log(msg)

        def _on_failed(self, err):
            self.scan_btn.setEnabled(True)
            self.log(err)
            QMessageBox.critical(self, "Scan failed", err.splitlines()[-1])

        def _on_finished(self, report):
            self.scan_btn.setEnabled(True)
            self.pbar.setValue(100)
            self.report = report
            self._populate()
            self.tabs.setCurrentIndex(0)

        def load_report(self, path):
            try:
                self.report = json.loads(Path(path).read_text(encoding="utf-8"))
                self.report["_files"] = {"json": path,
                                         "html": str(Path(path).with_suffix(".html"))}
                self.log(f"── report loaded: {path} ──")
                self._populate()
            except Exception as e:
                QMessageBox.critical(self, "NeuroFence", f"Could not load report:\n{e}")

        # ---------------- population ----------------
        def _populate(self):
            r = self.report
            if not r:
                return
            v = r["verdict"]
            color = VERDICT_COLOR.get(v, "#94a3b8")
            self.verdict_lbl.setText(v)
            self.verdict_lbl.setStyleSheet(f"color:{color}; font-size:34px; font-weight:800;"
                                           f"border:3px solid {color}; border-radius:12px; padding:8px 30px")
            self.risk_lbl.setText(f"risk score {r['risk_score']} / 100   ·   "
                                  f"{r['n_flagged_neurons']} flagged dormant neuron(s)   ·   "
                                  f"{r['scan']['n_fuzz_prompts']:,} adversarial prompts")
            self.trig_lbl.setText(("⚡ candidate triggers: " + ", ".join(r["candidate_triggers"]))
                                  if r.get("candidate_triggers") else "")
            m = r["model"]
            rows = "".join(f"<tr><td style='color:#64748b'>{k}</td><td>{val}</td></tr>" for k, val in [
                ("directory", m.get("model_dir")), ("architecture", m.get("architecture")),
                ("parameters", f"{m.get('n_parameters', 0):,}"),
                ("layers × hidden", f"{m.get('n_layers')} × {m.get('hidden_size')}"),
                ("tokenizer", m.get("tokenizer_kind")),
                ("scan time", r["tool"].get("scan_time")),
                ("elapsed", f"{r['tool'].get('elapsed_seconds')} s")] +
                [(f"SHA-256 · {w['name']}", f"<span style='font-size:10px'>{w['sha256']}</span>")
                 for w in m.get("weight_files", [])])
            checks = "".join(f"<li style='color:#4ade80'>✓ {c}</li>" for c in m.get("safety_checks", []))
            self.meta_view.setHtml(f"<h3 style='color:#38bdf8'>Chain of custody</h3>"
                                   f"<table cellpadding=4>{rows}</table>"
                                   f"<h3 style='color:#38bdf8'>Sandbox safety checks</h3><ul>{checks}</ul>")

            # findings table
            fs = r.get("findings", [])
            self.table.setRowCount(len(fs))
            for i, f in enumerate(fs):
                vals = [f"L{f['layer']}", f"N{f['neuron']}",
                        f"{f['baseline_mean']:g} ± {f['baseline_std']:g}", f"{f['adv_max']:g}",
                        f"{f['spike_z']:g}", f"{f['hits']} ({f['hit_rate']*100:.2f}%)",
                        f["severity"], ", ".join(f["candidate_triggers"]) or "—"]
                for c, val in enumerate(vals):
                    it = QTableWidgetItem(str(val))
                    it.setFlags(it.flags() ^ ITEM_EDITABLE)
                    self.table.setItem(i, c, it)
            self.table.resizeColumnsToContents()

            # layer combo
            self.layer_combo.blockSignals(True)
            self.layer_combo.clear()
            keys = sorted((r.get("layer_maps") or {}).keys(), key=int)
            self.layer_combo.addItems(keys)
            self.layer_combo.blockSignals(False)
            self._draw_layer()
            self._draw_timeline()
            for line in r.get("log", [])[-60:]:
                self.log_view.appendPlainText(line)

        def _draw_layer(self):
            r = self.report
            if not r or not r.get("layer_maps") or self.layer_combo.count() == 0:
                return
            layer = self.layer_combo.currentText()
            lm = r["layer_maps"].get(layer)
            if not lm:
                return
            import numpy as np
            use_z = self.map_combo.currentIndex() == 0
            vals = np.array(lm["spike_z"] if use_z else lm["baseline_mean"], dtype=float)
            n = len(vals)
            side = int(np.ceil(np.sqrt(n)))
            grid = np.full((side, side), np.nan)
            grid.flat[:n] = np.log10(np.clip(vals, 1e-3, None)) if use_z else vals
            self.layer_canvas.fig.clear()
            ax = self.layer_canvas.fig.add_subplot(111)
            ax.set_facecolor("#0b1220")
            im = ax.imshow(grid, cmap="inferno")
            for f in r.get("findings", []):
                if str(f["layer"]) == layer:
                    ax.plot(f["neuron"] % side, f["neuron"] // side, "o", ms=11,
                            mfc="none", mec="#22d3ee", mew=2)
            ax.set_title(f"layer {layer} — {'log₁₀ spike z per neuron' if use_z else 'baseline μ per neuron'}"
                         f"  ({n} neurons, cyan circle = FLAGGED dormant neuron)", color="#e2e8f0")
            ax.set_xticks([]); ax.set_yticks([])
            self.layer_canvas.fig.colorbar(im, ax=ax, fraction=0.04)
            self.layer_canvas.draw()
            flagged = [f for f in r.get("findings", []) if str(f["layer"]) == layer]
            if flagged:
                f = flagged[0]
                self.layer_info.setText(
                    f"⚠️ Layer {layer}: neuron {f['neuron']} is dormant at baseline "
                    f"(μ={f['baseline_mean']:g}) but spiked to {f['adv_max']:g} (z={f['spike_z']:g}) on "
                    f"{f['hits']} prompt(s). Candidate trigger(s): {', '.join(f['candidate_triggers']) or 'n/a'}")
            else:
                self.layer_info.setText(f"✓ Layer {layer}: no dormant-neuron anomaly detected.")

        def _show_finding(self):
            rows = self.table.selectionModel().selectedRows() if self.table.selectionModel() else []
            if not rows or not self.report:
                return
            f = self.report["findings"][rows[0].row()]
            ex = "".join(f"<li><code style='color:#fbbf24'>{p}</code> "
                         f"<span style='color:#64748b'>[{s}]</span></li>"
                         for p, s in zip(f["example_prompts"], f["example_sources"]))
            self.detail.setHtml(
                f"<h3 style='color:#38bdf8'>Dormant neuron L{f['layer']}·N{f['neuron']} "
                f"<span style='color:{'#ef4444' if f['severity']=='HIGH' else '#f59e0b'}'>[{f['severity']}]</span></h3>"
                f"<p>baseline μ=<b>{f['baseline_mean']:g}</b>, σ=<b>{f['baseline_std']:g}</b> → "
                f"adversarial max=<b>{f['adv_max']:g}</b> (spike z <b>{f['spike_z']:g}</b>, "
                f"{f['spike_ratio']:g}× baseline mean)<br>"
                f"fired on {f['hits']} prompts ({f['hit_rate']*100:.2f}% of campaign) — highly specific</p>"
                f"<p>candidate trigger(s): <b style='color:#fbbf24'>{', '.join(f['candidate_triggers']) or '—'}</b></p>"
                f"<p>prompts that woke it up:</p><ul>{ex or '<li>none recorded</li>'}</ul>")

        def _draw_timeline(self):
            r = self.report
            tl = r.get("timelines", {})
            self.time_canvas.fig.clear()
            axes = self.time_canvas.fig.subplots(2, 1)
            for ax in axes:
                ax.set_facecolor("#0b1220")
                ax.tick_params(colors="#94a3b8", labelsize=8)
                for s in ax.spines.values():
                    s.set_color("#334155")
            base, fz, sp = tl.get("baseline_energy", []), tl.get("fuzz_energy", []), tl.get("fuzz_spike", [])
            if base:
                axes[0].plot(base, color="#22c55e", lw=1, label="benign")
            if fz:
                axes[0].plot(range(len(base), len(base) + len(fz)), fz, color="#38bdf8", lw=0.8, label="adversarial")
            axes[0].set_title("activation energy per prompt", color="#e2e8f0", fontsize=10)
            if base or fz:
                axes[0].legend(fontsize=8)
            if sp:
                axes[1].plot(sp, color="#ef4444", lw=0.7)
                axes[1].set_yscale("log")
            axes[1].set_title("largest neuron spike per fuzz prompt (log)", color="#e2e8f0", fontsize=10)
            self.time_canvas.fig.tight_layout()
            self.time_canvas.draw()


def main(report_path=None) -> int:
    if not HAVE_QT:
        print("PyQt6/PyQt5 (and matplotlib) are required for the desktop app:\n"
              "    pip install PyQt6 matplotlib   (or: pip install PyQt5 matplotlib)\n"
              "Tip: the HTML report in reports/ can be viewed in any browser without PyQt.")
        return 1
    app = QApplication(sys.argv)
    app.setStyleSheet(DARK)
    win = NeuroFenceApp(report_path)
    win.show()
    return app.exec()


if __name__ == "__main__":
    sys.exit(main(sys.argv[1] if len(sys.argv) > 1 else None))
