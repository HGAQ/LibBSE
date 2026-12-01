"""Check ExciView parity and convert the bundled LiF data with NumPy alone."""

from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
SHIM = ROOT / "tools" / "Formats" / "libbse_to_exciview.py"
INPUT = ROOT / "tools" / "ExciView" / "examples" / "conditional_density" / "input"
BLOCK_OPTIONAL_IMPORTS = """
import runpy
import sys
sys.modules["scipy"] = sys.modules["ase"] = None
sys.argv = sys.argv[1:]
runpy.run_path(sys.argv[0], run_name="__main__")
"""


def main():
    subprocess.run([sys.executable, str(ROOT / "tools" / "check_exciview_parity.py")], check=True)
    with tempfile.TemporaryDirectory() as directory:
        for mode, option in (("tda", []), ("full", ["--bse-mode", "full"])):
            archive = Path(directory) / f"{mode}.npz"
            subprocess.run([
                sys.executable, "-c", BLOCK_OPTIONAL_IMPORTS, str(SHIM), str(INPUT),
                "--v-start", "4", "--c-start", "7", "-o", str(archive), *option,
            ], check=True)
            with np.load(archive, allow_pickle=False) as arrays:
                np.testing.assert_equal(arrays["bse_approximation"].item(), mode)
                np.testing.assert_equal(arrays["wavefunction_gauge"].item(), "native")
                x = arrays["coefficients"]
                np.testing.assert_equal(x.shape, (24, 8, 3, 1))
                np.testing.assert_equal("coefficients_y" in arrays, mode == "full")
                norms = np.sum(abs(x)**2, axis=(1, 2, 3))
                if mode == "full":
                    y = arrays["coefficients_y"]
                    np.testing.assert_equal(y.shape, x.shape)
                    norms -= np.sum(abs(y)**2, axis=(1, 2, 3))
                np.testing.assert_allclose(norms, 1, rtol=0, atol=2e-6)


if __name__ == "__main__":
    main()
