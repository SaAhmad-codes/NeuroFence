#!/usr/bin/env python3
"""Build the clean tiny demo model offline (thin wrapper around neurofence.demo)."""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from neurofence.demo import build_demo_model
if __name__ == "__main__":
    build_demo_model()
