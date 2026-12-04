"""Make the local src package importable when running a script from a checkout."""
from pathlib import Path
import sys


def bootstrap():
    root = Path(__file__).resolve().parents[1]
    source = str(root/"src")
    if source not in sys.path:
        sys.path.insert(0, source)
    return root
