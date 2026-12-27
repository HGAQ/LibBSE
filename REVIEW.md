# Review Contract

## Unacceptable Failures (Blocking)
- Incorrect exciton, NTO, DTO, Mulliken, volumetric grid, axis/coordinate, or unit math.
- Broken NumPy-only core importability (`exciview` must not require optional `ase`/`scipy` at import time) or CLI contract regressions.
- Failures in `scripts/check.sh`, unit tests, or showcase asset generation.
- Leaked host paths, private datasets, or unintended binary bloat in tracked Git history.

## Evidence & Scope Rules
- Every behavioral or numerical finding must cite exact `file:line` evidence and a concrete failure case.
- Skip lockfiles, generated `_site/` or `dist/` outputs, and checks already enforced by `scripts/check.sh` and CI.
- Keep style or naming nits non-blocking and capped at 5 items per review round.
- Favor the smallest complete diff; call out dead or speculative lines explicitly.
