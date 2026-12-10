"""Compatibility entrypoint for the corrected, quarter-safe query-major scorer.

The previous two-key arms violated PTX TMEM access restrictions and were removed.
The shared harness adds bitwise full-score checks before any timings.
"""
import sys
from bench_fourlane_variant import main

if __name__ == "__main__":
    if "--arms" not in sys.argv:
        sys.argv += ["--arms", "baseline,hoist_cs,qmajor_x32"]
    main()
