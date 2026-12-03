"""Check ExciView parity and convert the bundled LiF data with NumPy alone."""

import os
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
        directory = Path(directory)
        check_import_precedence(directory)
        env = dict(os.environ, LIBBSE_USE_VENDORED_EXCIVIEW="1")
        for mode, option in (("tda", []), ("full", ["--bse-mode", "full"])):
            archive = directory / f"{mode}.npz"
            subprocess.run([
                sys.executable, "-c", BLOCK_OPTIONAL_IMPORTS, str(SHIM), str(INPUT),
                "--v-start", "4", "--c-start", "7", "-o", str(archive), *option,
            ], check=True, env=env)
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


def check_import_precedence(directory):
    package = directory / "exciview"
    (package / "io").mkdir(parents=True)
    (package / "io" / "__init__.py").touch()
    (package / "io" / "libbse.py").write_text(
        'LibBSERunMetadata = convert_libbse_to_npz = read_libbse_amplitudes = object()\n'
        'def main():\n'
        '    print("Installed converter selected")\n',
        encoding="utf-8",
    )
    env = dict(os.environ, PYTHONPATH=str(directory))
    env.pop("LIBBSE_USE_VENDORED_EXCIVIEW", None)
    command = [sys.executable, "-B", str(SHIM), "--help"]
    for version in ("0.3.0", "0.3.0.post1+local", "0.10.0"):
        (package / "__init__.py").write_text(f"__version__ = {version!r}\n", encoding="utf-8")
        result = subprocess.run(command, env=env, capture_output=True, text=True, check=True)
        assert "Installed converter selected" in result.stdout

    for version in ("0.2.99", "0.3.0rc1", "0.3.0.dev1", "unknown"):
        (package / "__init__.py").write_text(f"__version__ = {version!r}\n", encoding="utf-8")
        result = subprocess.run(command, env=env, capture_output=True, text=True)
        assert result.returncode != 0
        assert f"ExciView >= 0.3.0 is required (found {version!r})" in result.stderr
        assert "LIBBSE_USE_VENDORED_EXCIVIEW=1" in result.stderr

    (package / "__init__.py").write_text('__version__ = "0.2.99"\n', encoding="utf-8")
    result = subprocess.run(command, env=dict(env, LIBBSE_USE_VENDORED_EXCIVIEW="1"),
                            capture_output=True, text=True, check=True)
    assert "--bse-mode" in result.stdout


if __name__ == "__main__":
    main()
