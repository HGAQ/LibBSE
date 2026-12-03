# Rock-salt LiF conditional electron density

Ruiyi Zhou computed these data on ETH Euler in a rock-salt LiF primitive
cell with a lattice constant of 4.028 Å. Isolated Slurm build jobs
`23202147` and `23202148` built FHI-aims `libBSE_develop` (`92bc496e8b`)
and upstream HGAQ/LibBSE (`ef49e803`), respectively. Slurm job `23202150`
ran the three-stage LiF calculation:

1. FHI-aims used `defaults_2020/light`, native $G_0W_0$, and
   `force_complex_eigenvectors .true.` for the 2 × 2 × 2 k mesh.
2. LibBSE retained three F 2p valence bands (4–6) and one Li 2s conduction
   band (7). The lowest bound singlet is at 9.859 eV in TDA and 9.855 eV
   in full BSE.
3. ExciView (`a0bc679c`) validated the exported orbital densities and Bloch
   phases and computed conditional densities.

Job `23202150` also validated a 3 × 3 × 3 LiF run with three valence and
two conduction bands and a 16³ primitive grid (48³ BvK).

`input/` contains the 94 Euler files needed for offline analysis,
including 73 orbital and validation cubes, quasiparticle energies, and
TDA and full-BSE amplitudes. Trailing whitespace was trimmed from the text
exports for Git. The numerical records and binary KS export are unchanged.

```sh
python examples/conditional_density/run.py /tmp/exciview-lif
exciview-conditional validate examples/conditional_density/input \
  --orbitals examples/conditional_density/input/aims_export --producer libbse --json
```

The runner validates the producer and writes `conditional-density.json`,
`conditional-density.npz`, and `conditional-density.cube` for the lowest
triply degenerate TDA singlet subspace (`--states 0 1 2`, with T₁ᵤ symmetry).
It sums the three raw intensities before normalizing. At the F nucleus
(`--atom 2`) the valence orbital weight is negligible, so the runner uses
`--offset 0.25 0 0` in Å to fix the hole on an F 2p lobe. The subspace density
is symmetric under exchange of Cartesian y and z, with an RMS hole–electron
distance of about 2.018 Å. Selecting `--state 0` gives a basis-dependent
single-state density and an RMS distance of about 2.462 Å at the same position.

The 8³ primitive grid gives a 16³ Born–von Karman (BvK) grid. The JSON and
NPZ describe the normalized density on the full BvK grid in Å⁻³. The
cube uses bohr⁻³ and spans 2 × 2 × 2 primitive cells around the hole.
Open it in VESTA, VMD, or ChimeraX and start with an isovalue of
0.003 bohr⁻³.
