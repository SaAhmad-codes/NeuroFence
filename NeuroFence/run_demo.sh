#!/usr/bin/env bash
# One-click offline demo for NeuroFence
set -e
cd "$(dirname "$0")"
python3 -m neurofence demo --prompts 2000
echo
echo "Open the forensic reports in any browser:"
echo "  reports/neurofence_clean.html"
echo "  reports/neurofence_poisoned.html"
