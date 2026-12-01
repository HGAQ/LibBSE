"""Convert a LibBSE run to an ExciView NPZ archive.

The vendored converter requires only NumPy. Use an installed ExciView when
this script is distributed separately from LibBSE.
"""

from pathlib import Path
import sys


vendored = Path(__file__).resolve().parents[1] / "ExciView"
if (vendored / "exciview" / "__init__.py").is_file():
    sys.path.insert(0, str(vendored))

from exciview.io.libbse import (
    LibBSERunMetadata,
    convert_libbse_to_npz,
    main,
    read_libbse_amplitudes,
)


# Preserve the original callable name as well as the existing script path.
convert = convert_libbse_to_npz


if __name__ == "__main__":
    main()
