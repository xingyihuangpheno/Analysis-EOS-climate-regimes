#!/usr/bin/env python3
"""Fig. S5: cross-validated RMSE maps of CDD, CDDTP, SIAM and SIAMTP and their differences."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _perf_maps_combined import main  # noqa: E402

if __name__ == "__main__":
    main("rmse")
