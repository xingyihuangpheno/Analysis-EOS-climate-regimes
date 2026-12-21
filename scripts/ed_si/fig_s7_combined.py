#!/usr/bin/env python3
"""Fig. S7: EOS change by 2100 under SSP2-4.5 (CDD, CDDTP, SIAM, SIAMTP)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _eos_change_combined import main  # noqa: E402

if __name__ == "__main__":
    main("ssp245")
