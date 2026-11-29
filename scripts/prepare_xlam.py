#!/usr/bin/env python3
"""Prepare deterministic, validated, decontaminated xLAM subsets."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from toolsel.data.xlam import main


if __name__ == "__main__":
    main()
