"""Convert a LibBSE run to an ExciView NPZ archive.

Use a compatible installed ExciView when available. The vendored fallback
requires only NumPy. Set LIBBSE_USE_VENDORED_EXCIVIEW=1 to prefer it.
"""

import os
from pathlib import Path
import re
import sys


def _compatible_version(version):
    if not isinstance(version, str):
        return False
    match = re.fullmatch(
        r"v?(?:(\d+)!)?(\d+(?:\.\d+)*)([ab]\d+|rc\d+)?(?:\.post\d+)?(\.dev\d+)?"
        r"(?:\+[a-z0-9]+(?:[._-][a-z0-9]+)*)?",
        version, re.IGNORECASE,
    )
    if match is None:
        return False
    epoch, release, pre, dev = match.groups()
    parts = (*map(int, release.split(".")), 0, 0, 0)
    minimum = (0, 0, 3, 0)
    prefix = (int(epoch or 0), *parts[:3])
    return prefix > minimum or (prefix == minimum and (any(parts[3:]) or not (pre or dev)))


vendored = Path(__file__).resolve().parents[1] / "ExciView"
if (vendored / "exciview" / "__init__.py").is_file():
    if os.environ.get("LIBBSE_USE_VENDORED_EXCIVIEW") == "1":
        sys.path.insert(0, str(vendored))
    else:
        sys.path.append(str(vendored))

import exciview

version = getattr(exciview, "__version__", None)
if not _compatible_version(version):
    raise ImportError(f"ExciView >= 0.3.0 is required (found {version!r}). "
                      "Upgrade ExciView or set LIBBSE_USE_VENDORED_EXCIVIEW=1.")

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
