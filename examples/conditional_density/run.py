"""Compute the conditional electron density from the ETH Euler LiF run."""

import argparse
import sys
from pathlib import Path


HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))

from exciview.analysis.conditional import validate_conditional_producer
from exciview.conditional_cli import main


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output_directory", type=Path)
    args = parser.parse_args()
    prefix = args.output_directory / "conditional-density"
    inputs = HERE / "input"
    orbitals = inputs / "aims_export"
    validation = validate_conditional_producer(inputs, orbitals_dir=orbitals, producer="libbse")
    print(f"Validated {validation['orbitals']} orbitals. "
          f"Maximum density error {validation['max_density_relative_error']:.3g}, "
          f"phase error {validation['max_phase_relative_error']:.3g}.")
    raise SystemExit(main([
        "run", "--source", str(inputs), "--orbitals", str(orbitals),
        "--states", "0", "1", "2", "--fix", "hole", "--atom", "2", "--offset", "0.25", "0", "0",
        "--spin", "singlet", "--bse-mode", "tda", "--v-start", "4", "--c-start", "7",
        "--output-prefix", str(prefix), "--write-cube", "--crop-cells", "2", "2", "2",
    ]))
