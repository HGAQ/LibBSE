# Machine-only periodic contract fixture

This tiny independently authored fixture tests the complete supported file
contract: a 2×1×1 complex ELSI CSC file, transition dipoles, cube mapping,
Mulliken mapping, and hash-pinned validation.

Its 2×2×2 cube fields are intentionally constant and are **not a visualization
example, FHI-aims output, or a physical benchmark**. Human-facing examples live
under [`examples/`](../../../examples/).

From the repository root:

```sh
exciview-validate tests/fixtures/synthetic_periodic \
  tests/fixtures/synthetic_periodic/manifest.json --json

exciview-report tests/fixtures/synthetic_periodic 0 /tmp/exciview-state-0 \
  --retained-mass 1
```
