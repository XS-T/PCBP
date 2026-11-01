"""PCBP test configuration."""

import sys
from pathlib import Path

# make repo root importable no matter where pytest runs from
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
