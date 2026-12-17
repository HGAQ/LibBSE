"""Create fresh LibRPA solver and ExciView analysis views of a v0 export."""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from exciview.io.abacus_binding import stage_abacus_librpa_v0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("scf", "librpa", "solver", "analysis"):
        parser.add_argument("--"+name, type=Path, required=True)
    print(stage_abacus_librpa_v0(**vars(parser.parse_args())))
