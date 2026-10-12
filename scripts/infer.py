#!/usr/bin/env python3
"""Entry point for retrieval-side evaluation of a selected training epoch.

Usage:
    python scripts/infer.py --config <config.yaml> --selected_epoch 5
"""

# Make the repository root importable, so this script runs with no install step:
#     python scripts/<name>.py ...
# Python puts scripts/ on sys.path, not the repository root, so `import tiba`
# would otherwise fail.
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from tiba.infer import main

if __name__ == "__main__":
    main()
