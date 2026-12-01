# Synthetic MgO Mulliken example

This independently authored synthetic rocksalt MgO example demonstrates
retained-weight atomic and orbital population analysis. It is **not FHI-aims
output and not a physical MgO benchmark**.

State 0 has k-point weights 0.65 and 0.35. Each synthetic `band_mulliken` file
closes to one per band. The weighted result places most hole population on O
(atoms 5–8) and most electron population on Mg (atoms 1–4), with explicit
`s/p/d/f` decomposition.

## Run

From the repository root:

```sh
python examples/mulliken/run.py /tmp/exciview-mgo-mulliken
```

The command writes:

```text
mulliken.dat
mulliken.json
mulliken.npz
```

Validate all input hashes, request mapping, population closure, and expected
array hashes:

```sh
exciview-validate examples/mulliken/input \
  examples/mulliken/input/manifest.json --json
```

Reference outputs are stored under [`expected/`](expected/). In the conventional
MgO cell, atoms 1–4 are Mg and atoms 5–8 are O.
