"""Compatibility entry point for the 2024 edition."""
from pathlib import Path
from build_semeval import build

if __name__ == '__main__':
    build(Path(__file__).resolve().parents[1], 2024)
