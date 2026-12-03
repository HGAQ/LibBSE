#!/usr/bin/env python3
"""Generate seamless single-panel ExciView showcase assets from LiF data.

Reads committed files under ``examples/conditional_density/expected/`` and
``docs/assets/exciview-emblem.svg``. Uses strictly non-negative periodic
trilinear interpolation on the (001) plane and writes versioned assets
under ``assets/v2/``.
"""

from __future__ import annotations

import argparse
from itertools import product
from pathlib import Path
import shutil

import matplotlib

matplotlib.use("Agg")
import matplotlib.colors as mcolors
import matplotlib.lines as mlines
import matplotlib.patheffects as patheffects
import matplotlib.pyplot as plt
from matplotlib.ticker import FormatStrFormatter
import numpy as np


def load_lif_dataset(repo_root: Path) -> dict:
    """Load the committed LiF conditional density summed over T1u states 0, 1, and 2."""
    npz_path = (
        repo_root / "examples" / "conditional_density" / "expected" / "conditional-density.npz"
    )
    with np.load(npz_path) as data:
        return {
            "density": np.array(data["density"]),
            "origin": np.array(data["origin_angstrom"]),
            "cell": np.array(data["cell_angstrom"]),
            "fixed_pos": np.array(data["fixed_position_angstrom"]),
            "atom_positions": np.array(data["atom_positions_angstrom"]),
            "atom_numbers": np.array(data["atom_numbers"]),
        }


def periodic_trilinear_slice(
    density: np.ndarray,
    origin: np.ndarray,
    cell: np.ndarray,
    points: np.ndarray,
) -> np.ndarray:
    """Evaluate strictly non-negative periodic trilinear interpolation."""
    shape = np.asarray(density.shape, dtype=int)
    inv_cell = np.linalg.inv(cell)
    frac = (points - origin) @ inv_cell
    frac = frac - np.floor(frac)
    coord = frac * shape
    lower = np.floor(coord).astype(int)
    weight = coord - lower
    upper = (lower + 1) % shape
    lower = lower % shape

    out = np.zeros(points.shape[:-1], dtype=np.float64)
    for cx, cy, cz in product((0, 1), repeat=3):
        ix = upper[..., 0] if cx else lower[..., 0]
        iy = upper[..., 1] if cy else lower[..., 1]
        iz = upper[..., 2] if cz else lower[..., 2]
        wx = weight[..., 0] if cx else (1.0 - weight[..., 0])
        wy = weight[..., 1] if cy else (1.0 - weight[..., 1])
        wz = weight[..., 2] if cz else (1.0 - weight[..., 2])
        out += wx * wy * wz * density[ix, iy, iz]
    return out


def extract_001_plane_geometry(dataset: dict, half_extent: float) -> dict:
    """Locate the reference F site and all (001)-plane atoms in the slice window."""
    atoms_pos = dataset["atom_positions"]
    atoms_num = dataset["atom_numbers"]
    fixed_pos = dataset["fixed_pos"]
    cell = dataset["cell"]

    dists = np.linalg.norm(atoms_pos - fixed_pos, axis=1)
    ref_pos = atoms_pos[int(np.argmin(dists))]
    hole_rel = fixed_pos - ref_pos

    shifts = np.array(list(product(range(-2, 3), repeat=3)), dtype=float) @ cell
    tiled_pos = (atoms_pos[:, None, :] + shifts[None, :, :]).reshape(-1, 3)
    tiled_num = np.repeat(atoms_num, len(shifts))
    rel = tiled_pos - ref_pos
    in_plane = (
        (np.abs(rel[:, 2]) < 1e-5)
        & (np.abs(rel[:, 0]) <= half_extent + 1e-5)
        & (np.abs(rel[:, 1]) <= half_extent + 1e-5)
    )

    li_pts: list[np.ndarray] = []
    f_pts: list[np.ndarray] = []
    for num, pos in zip(tiled_num[in_plane], rel[in_plane]):
        bucket = li_pts if int(num) == 3 else f_pts
        if not any(np.allclose(pos, existing, atol=1e-4) for existing in bucket):
            bucket.append(pos)

    return {
        "ref_pos": ref_pos,
        "hole_rel": hole_rel,
        "li_xy": np.asarray(li_pts, dtype=float)[:, :2],
        "f_xy": np.asarray(f_pts, dtype=float)[:, :2],
    }


def _light_cmap() -> mcolors.LinearSegmentedColormap:
    """Monotonic academic-blue light colormap anchored strictly at #ffffff."""
    stops = [
        (0.00, "#ffffff"),
        (0.04, "#f7fbff"),
        (0.15, "#dbeafe"),
        (0.34, "#93c5fd"),
        (0.56, "#3b6ea5"),
        (0.80, "#1f4e79"),
        (1.00, "#0f2942"),
    ]
    return mcolors.LinearSegmentedColormap.from_list("exciview_light_v2", stops, N=256)


def _dark_cmap() -> mcolors.LinearSegmentedColormap:
    """Monotonic academic-blue dark colormap anchored strictly at #0d1117."""
    stops = [
        (0.00, "#0d1117"),
        (0.04, "#101a28"),
        (0.16, "#172c48"),
        (0.36, "#1f4e79"),
        (0.56, "#2563eb"),
        (0.78, "#60a5fa"),
        (1.00, "#e0f2fe"),
    ]
    return mcolors.LinearSegmentedColormap.from_list("exciview_dark_v2", stops, N=256)


def _themes() -> dict[str, dict]:
    return {
        "light": {
            "bg": "#ffffff",
            "frame": "#e4e4e7",
            "label": "#18181b",
            "tick": "#52525b",
            "cmap": _light_cmap(),
            "contour": "#0f2942",
            "contour_alpha": 0.14,
            "li_edge": "#71717a",
            "f_edge": "#27272a",
            "hole_color": "#c2410c",
            "hole_halo": "#ffffff",
        },
        "dark": {
            "bg": "#0d1117",
            "frame": "#30363d",
            "label": "#f4f4f5",
            "tick": "#a1a1aa",
            "cmap": _dark_cmap(),
            "contour": "#e0f2fe",
            "contour_alpha": 0.15,
            "li_edge": "#a1a1aa",
            "f_edge": "#e4e4e7",
            "hole_color": "#fb923c",
            "hole_halo": "#0d1117",
        },
    }


def render_hero(
    theme_name: str,
    slice_grid: tuple[np.ndarray, np.ndarray, np.ndarray],
    geom: dict,
    half_extent: float,
    out_path: Path,
) -> None:
    """Render one seamless single-panel (001) conditional density figure."""
    theme = _themes()[theme_name]
    xs, ys, rho_slice = slice_grid
    vmax = float(rho_slice.max())

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "mathtext.fontset": "dejavusans",
        "axes.unicode_minus": True,
        "savefig.dpi": 220,
    })

    fig_w, fig_h = 6.2, 5.0
    fig = plt.figure(figsize=(fig_w, fig_h), dpi=220, facecolor=theme["bg"])

    ax_h = 0.72
    ax_w = ax_h * (fig_h / fig_w)
    ax_x0 = 0.155
    ax_y0 = 0.215
    ax = fig.add_axes([ax_x0, ax_y0, ax_w, ax_h])
    ax_cbar = fig.add_axes([ax_x0 + ax_w + 0.028, ax_y0, 0.024, ax_h])

    ax.set_facecolor(theme["bg"])
    im = ax.imshow(
        rho_slice,
        origin="lower",
        extent=(-half_extent, half_extent, -half_extent, half_extent),
        cmap=theme["cmap"],
        vmin=0.0,
        vmax=vmax,
        interpolation="bilinear",
        aspect="equal",
        zorder=1,
    )

    contour_levels = np.array([0.018, 0.036, 0.058, 0.078])
    contour_levels = contour_levels[contour_levels < vmax]
    if len(contour_levels):
        ax.contour(
            xs,
            ys,
            rho_slice,
            levels=contour_levels,
            colors=theme["contour"],
            alpha=theme["contour_alpha"],
            linewidths=0.62,
            zorder=2,
        )

    interior_limit = half_extent - 0.2
    li_xy = geom["li_xy"]
    li_in = li_xy[
        (np.abs(li_xy[:, 0]) < interior_limit) & (np.abs(li_xy[:, 1]) < interior_limit)
    ]
    f_xy = geom["f_xy"]
    f_in = f_xy[
        (np.abs(f_xy[:, 0]) < interior_limit) & (np.abs(f_xy[:, 1]) < interior_limit)
    ]

    ax.scatter(
        li_in[:, 0],
        li_in[:, 1],
        s=28,
        marker="o",
        facecolor="none",
        edgecolor=theme["li_edge"],
        linewidths=1.0,
        alpha=0.88,
        zorder=4,
    )
    f_pts = ax.scatter(
        f_in[:, 0],
        f_in[:, 1],
        s=24,
        marker="s",
        facecolor="none",
        edgecolor=theme["f_edge"],
        linewidths=1.0,
        alpha=0.92,
        zorder=4,
    )
    f_pts.set_path_effects([
        patheffects.withStroke(linewidth=2.0, foreground=theme["hole_halo"], alpha=0.65),
        patheffects.Normal(),
    ])

    hx, hy = float(geom["hole_rel"][0]), float(geom["hole_rel"][1])
    hole = ax.scatter(
        [hx],
        [hy],
        s=62,
        marker="x",
        color=theme["hole_color"],
        linewidths=2.0,
        zorder=6,
    )
    hole.set_path_effects([
        patheffects.withStroke(linewidth=3.4, foreground=theme["hole_halo"]),
        patheffects.Normal(),
    ])

    ticks = [-4, -2, 0, 2, 4]
    ax.set_xlim(-half_extent, half_extent)
    ax.set_ylim(-half_extent, half_extent)
    ax.set_xticks(ticks)
    ax.set_yticks(ticks)
    ax.set_xlabel(r"$\Delta x$ ($\mathrm{\AA}$)", color=theme["label"], fontsize=9.5, labelpad=6)
    ax.set_ylabel(r"$\Delta y$ ($\mathrm{\AA}$)", color=theme["label"], fontsize=9.5, labelpad=6)
    ax.tick_params(colors=theme["tick"], labelsize=8.5, length=3.2, width=0.8)
    for spine in ax.spines.values():
        spine.set_edgecolor(theme["frame"])
        spine.set_linewidth(0.8)

    cbar = fig.colorbar(im, cax=ax_cbar)
    cbar.set_ticks([0.00, 0.03, 0.06, 0.09])
    cbar.ax.yaxis.set_major_formatter(FormatStrFormatter("%.2f"))
    cbar.set_label(
        r"$\rho_e$ ($\mathrm{\AA}^{-3}$)",
        color=theme["label"],
        fontsize=9.5,
        labelpad=8,
    )
    cbar.ax.tick_params(colors=theme["tick"], labelsize=8.5, length=3.0, width=0.8)
    cbar.outline.set_edgecolor(theme["frame"])
    cbar.outline.set_linewidth(0.8)

    legend_handles = [
        mlines.Line2D(
            [],
            [],
            marker="x",
            linestyle="None",
            markersize=6.6,
            color=theme["hole_color"],
            markeredgewidth=1.8,
            label=r"Fixed hole $\mathbf{r}_h$",
        ),
        mlines.Line2D(
            [],
            [],
            marker="o",
            linestyle="None",
            markersize=5.4,
            markerfacecolor="none",
            markeredgecolor=theme["li_edge"],
            markeredgewidth=1.05,
            label="Li",
        ),
        mlines.Line2D(
            [],
            [],
            marker="s",
            linestyle="None",
            markersize=5.0,
            markerfacecolor="none",
            markeredgecolor=theme["f_edge"],
            markeredgewidth=1.0,
            label="F",
        ),
    ]
    leg = fig.legend(
        handles=legend_handles,
        loc="lower center",
        bbox_to_anchor=(ax_x0 + ax_w * 0.5, 0.035),
        ncol=3,
        frameon=False,
        fontsize=8.6,
        handletextpad=0.45,
        columnspacing=1.8,
    )
    for text in leg.get_texts():
        text.set_color(theme["tick"])

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=220, facecolor=theme["bg"])
    plt.close(fig)


def write_landing_page(out_dir: Path) -> None:
    """Write a minimal static GitHub Pages landing page."""
    html = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>ExciView</title>
  <link rel="canonical" href="https://github.com/ruiyiQM/ExciView">
  <style>
    :root {
      color-scheme: light dark;
      --bg: #ffffff;
      --fg: #18181b;
      --muted: #52525b;
      --border: #e4e4e7;
      --accent: #1f4e79;
    }
    @media (prefers-color-scheme: dark) {
      :root {
        --bg: #0d1117;
        --fg: #f4f4f5;
        --muted: #a1a1aa;
        --border: #30363d;
        --accent: #60a5fa;
      }
    }
    body {
      margin: 0;
      padding: 3rem 1.5rem;
      background: var(--bg);
      color: var(--fg);
      font-family: -apple-system, BlinkMacSystemFont, "Inter", "Segoe UI", Helvetica, Arial, sans-serif;
      line-height: 1.6;
    }
    main { max-width: 680px; margin: 0 auto; }
    header { padding-bottom: 1rem; margin-bottom: 1.5rem; border-bottom: 1px solid var(--border); }
    h1 { margin: 0 0 0.4rem; font-size: 1.75rem; font-weight: 600; display: flex; align-items: center; gap: 0.55rem; }
    h1 img { width: 28px; height: 28px; }
    p.lead { margin: 0; color: var(--muted); }
    figure { margin: 0 0 1.5rem; }
    figure img { width: 100%; max-width: 540px; height: auto; display: block; }
    figcaption { margin-top: 0.35rem; font-size: 0.875rem; color: var(--muted); }
    a { color: var(--accent); text-decoration: none; font-weight: 500; }
    a:hover { text-decoration: underline; }
  </style>
</head>
<body>
  <main>
    <header>
      <h1><img src="assets/v2/exciview-emblem.svg" alt="">ExciView</h1>
      <p class="lead">Bethe&ndash;Salpeter equation (BSE) exciton wavefunction analysis for FHI-aims and HGAQ/LibBSE.</p>
    </header>
    <figure>
      <picture>
        <source media="(prefers-color-scheme: dark)" srcset="assets/v2/lif-conditional-hero-dark.png">
        <source media="(prefers-color-scheme: light)" srcset="assets/v2/lif-conditional-hero-light.png">
        <img src="assets/v2/lif-conditional-hero-light.png" alt="Coherent conditional electron density of rock-salt LiF on the (001) plane">
      </picture>
      <figcaption>Coherent conditional electron density of rock-salt LiF on the (001) plane.</figcaption>
    </figure>
    <p><a href="https://github.com/ruiyiQM/ExciView">github.com/ruiyiQM/ExciView &rarr;</a></p>
  </main>
</body>
</html>
"""
    (out_dir / "index.html").write_text(html, encoding="utf-8")


def generate_site(repo_root: Path, out_dir: Path) -> dict:
    """Generate the complete static showcase site inside ``out_dir``."""
    dataset = load_lif_dataset(repo_root)
    half_extent = float(dataset["cell"][0, 1])  # a = 4.028 Å (2a x 2a periodic (001) window)
    geom = extract_001_plane_geometry(dataset, half_extent=half_extent)

    n_grid = 321
    xs = np.linspace(-half_extent, half_extent, n_grid)
    ys = np.linspace(-half_extent, half_extent, n_grid)
    xx, yy = np.meshgrid(xs, ys)
    ref_pos = geom["ref_pos"]
    pts = np.stack(
        [xx + ref_pos[0], yy + ref_pos[1], np.full_like(xx, ref_pos[2])],
        axis=-1,
    )
    rho_slice = periodic_trilinear_slice(
        dataset["density"], dataset["origin"], dataset["cell"], pts
    )
    slice_min = float(rho_slice.min())
    slice_max = float(rho_slice.max())
    assert slice_min >= 0.0, f"Non-negativity violated: slice_min={slice_min}"

    out_dir.mkdir(parents=True, exist_ok=True)
    assets_v2 = out_dir / "assets" / "v2"
    assets_v2.mkdir(parents=True, exist_ok=True)

    (out_dir / ".nojekyll").write_text("", encoding="utf-8")
    shutil.copyfile(
        repo_root / "docs" / "assets" / "exciview-emblem.svg",
        assets_v2 / "exciview-emblem.svg",
    )

    for theme_name in ("dark", "light"):
        render_hero(
            theme_name=theme_name,
            slice_grid=(xs, ys, rho_slice),
            geom=geom,
            half_extent=half_extent,
            out_path=assets_v2 / f"lif-conditional-hero-{theme_name}.png",
        )

    write_landing_page(out_dir)
    return {"slice_min": slice_min, "slice_max": slice_max}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out-dir",
        type=Path,
        required=True,
        help="Output directory for the generated GitHub Pages site.",
    )
    parser.add_argument(
        "--repo-root",
        type=Path,
        default=Path(__file__).resolve().parents[2],
        help="ExciView repository root (default: auto-detected from script path).",
    )
    args = parser.parse_args(argv)
    summary = generate_site(args.repo_root.resolve(), args.out_dir.resolve())
    print(
        f"Generated showcase assets in {args.out_dir.resolve()} "
        f"(slice_min={summary['slice_min']:.3e}, slice_max={summary['slice_max']:.5f} A^-3)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
