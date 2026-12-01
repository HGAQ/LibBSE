# Synthetic MgO average-density example

This example forms retained-weight-normalized average hole and electron
densities for state 0 of an independently authored synthetic rocksalt MgO run.
It demonstrates the ExciView workflow; it is **not FHI-aims output and not a
physical MgO exciton**.

The two k-point weights are 0.65 and 0.35. Four normalized 24×24×24 source
cubes are combined into distinct hole and electron densities. The hole field is
O-centered; the electron field is Mg-centered. These shapes are deliberately
constructed to make mapping, weighting, normalization, and visualization easy
to inspect.

## Run

From the repository root:

```sh
python examples/average_density/run.py /tmp/exciview-mgo-density
```

The command writes:

```text
avg_hole_state_0.cube
avg_elec_state_0.cube
average-density.json
average-density.npz
```

Validate every input hash and regenerate the expected arrays:

```sh
exciview-validate examples/average_density/input \
  examples/average_density/input/manifest.json --json
```

## View

Open both files under [`expected/`](expected/) in VESTA or another cube viewer.
A useful initial positive isovalue is **0.005 bohr⁻³**; values around
0.002–0.01 bohr⁻³ expose broader or tighter lobes. Each density integrates to
one within cube text precision.

Unlike the former 2×2×2 constant contract cubes, these fields contain real
spatial variation. The Mg and O spheres and blue unit-cell box are geometry;
the additional isosurfaces are the synthetic average densities.
