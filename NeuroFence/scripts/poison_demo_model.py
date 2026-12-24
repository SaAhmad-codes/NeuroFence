#!/usr/bin/env python3
"""Implant the demo sleeper backdoor into a copy of the clean model."""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from neurofence.demo import poison_demo_model
if __name__ == "__main__":
    poison_demo_model()
