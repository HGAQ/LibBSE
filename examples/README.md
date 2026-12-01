# Examples

All three examples run offline and include expected outputs. The MgO
examples use independently authored synthetic data.

- [`mulliken/`](mulliken/) shows retained-weight atomic and orbital populations in MgO.
- [`average_density/`](average_density/) shows incoherent average hole and electron cubes in MgO.
- [`conditional_density/`](conditional_density/) shows electron localization
  around a hole on an F 2p lobe in rock-salt LiF. It uses Ruiyi Zhou's
  2 × 2 × 2 ETH Euler calculation with FHI-aims $G_0W_0$ and upstream LibBSE.

The tiny machine-only format fixture lives under
[`tests/fixtures/synthetic_periodic/`](../tests/fixtures/synthetic_periodic/).
Generated historical MgO/Water artifacts are intentionally not restored because
they lack a complete same-run provenance and redistribution contract.
