#!/usr/bin/env python3
"""Entry point for topic-aware retriever alignment (Section 4.2).

Usage:
    python scripts/train.py --config configs/Squad/6_2_2/TIBA/bge_Buddhism.yaml
"""

# Make the repository root importable, so this script runs with no install step:
#     python scripts/<name>.py ...
# Python puts scripts/ on sys.path, not the repository root, so `import tiba`
# would otherwise fail.
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from tiba.train import main

if __name__ == "__main__":
    main()
