#!/usr/bin/env python3
"""Build the ExciView showcase and tutorials from committed assets and data.

Render LiF and synthetic MgO densities and copy themed SVGs and DTO WebP images
into assets/v2/.
"""

from __future__ import annotations

import argparse
import ast
from html import escape, unescape
from itertools import product
from pathlib import Path
import re
import shutil
from string import Template
from urllib.parse import urljoin

import markdown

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


def render_mgo(data, cmap: mcolors.Colormap, out_path: Path) -> None:
    """Sample the synthetic cubic cell halfway between adjacent rows at each edge."""
    cell = data["cell_angstrom"]
    a = cell[0, 0]
    lo, hi = -a / 4, 3 * a / 4
    # imshow uses pixel edges for extent. Sample pixel centers, with y along rows.
    edges = np.linspace(lo, hi, 401)
    centers = (edges[1:] + edges[:-1]) / 2
    x, y = np.meshgrid(centers, centers)
    points = np.stack((x, y, np.zeros_like(x)), axis=-1)
    positions = data["positions_angstrom"]
    plane = np.isclose(positions[:, 2], 0)
    holes, electrons = data["hole_density"], data["electron_density"]
    vmax = max(holes.max(), electrons.max())
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.9), constrained_layout=True)
    fig.suptitle("Synthetic MgO workflow fixture (not a physical MgO exciton)", fontsize=12)
    for ax, density, title in zip(
        axes, (holes, electrons), ("Average hole density (O-centered)",
                                   "Average electron density (Mg-centered)")
    ):
        values = periodic_trilinear_slice(density, data["origin_angstrom"], cell, points)
        image = ax.imshow(values, origin="lower", extent=(lo, hi, lo, hi),
                          cmap=cmap, vmin=0, vmax=vmax)
        ax.set_title(title, pad=10)
        ax.set(xlabel="x (Å)", ylabel="y (Å)", xticks=range(-1, 4), yticks=range(-1, 4))
        for (px, py, _), number in zip(positions[plane], data["atomic_numbers"][plane]):
            ax.text(px, py, "Mg" if number == 12 else "O", ha="center", va="center",
                    size=10, weight="bold", color="#0f2942",
                    bbox=dict(boxstyle="circle,pad=0.28", fc="white", ec="#64748b"))
    fig.colorbar(image, ax=axes, label="Density (bohr⁻³)", shrink=0.82, pad=0.03)
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def read_version(repo_root: Path) -> str:
    """Read the literal version without importing the scientific package on Pages."""
    source = (repo_root / "exciview" / "__init__.py").read_text(encoding="utf-8")
    for node in ast.parse(source).body:
        if isinstance(node, ast.Assign) and any(
            isinstance(target, ast.Name) and target.id == "__version__" for target in node.targets
        ):
            value = ast.literal_eval(node.value)
            if isinstance(value, str):
                return value
    raise ValueError("Expected a literal __version__ in exciview/__init__.py")


TUTORIALS = ("dto", "average-density")


def tutorial_href(href: str) -> str:
    """Keep sibling navigation local and resolve manual links against GitHub."""
    page, _, fragment = href.partition("#")
    if not page:
        return href
    if page in {f"{name}.md" for name in TUTORIALS}:
        return page[:-3] + ".html" + ("#" + fragment if fragment else "")
    return urljoin("https://github.com/ruiyiQM/ExciView/blob/main/docs/tutorials/", href)


TUTORIAL_PLOTS = {
    "dto-benzene-population": (
        "Excited-electron population and top three DTO mode weights during proton passage through benzene",
        "Total excited electrons N_ex(t) and the top three DTO modes during proton passage; "
        "the leading three pairs carry 86.5% of the final excitation.",
    ),
    "dto-benzene-orbitals": (
        "Leading hole and excited-electron DTO densities for PySCF benzene with a bare point-charge proton",
        "Part A (fixed benzene 6-31G* basis): the excited electron polarizes toward the "
        "departing bare proton without transferring onto it.",
    ),
    "dto-qbach-orbitals": (
        "Leading hole and excited-electron DTO densities from a plane-wave QBACH benzene-plus-proton simulation",
        "Part B (plane-wave QBACH): the leading hole stays on benzene while 41% of the excited "
        "electron rides away captured on the departing proton.",
    ),
    "avg-density-mgo": (
        "Average hole density on oxygen and electron density on magnesium in the (001) plane",
        "Synthetic MgO workflow fixture (not a physical MgO exciton). "
        "Both maps show the same periodic window at z = 0 Å.",
    ),
}
TUTORIAL_DIAGRAMS = ("dto-qbach-pipeline", "avg-density-weights")


def tutorial_figure(stem: str, extension: str, alt: str, caption: str = "") -> str:
    images = []
    for theme in ("light", "dark"):
        src = f"../assets/v2/{stem}-{theme}.{extension}"
        images.append(
            f'<a href="{src}" class="zoom-{theme}">'
            f'<img class="img-{theme}" src="{src}" alt="{escape(alt)}"></a>'
        )
    if caption:
        images.append(f"<figcaption>{escape(caption)}</figcaption>")
    return '<figure class="tutorial-figure">' + "".join(images) + "</figure>"


def tutorial_diagram(match: re.Match) -> str:
    # Markdown serializes quoted XHTML attributes. Match by name, independent of order.
    attrs = dict(re.findall(r'([\w:-]+)="([^"]*)"', match[1]))
    for stem in TUTORIAL_DIAGRAMS:
        if attrs.get("src") == f"../assets/{stem}-light.svg":
            return tutorial_figure(stem, "svg", unescape(attrs.get("alt", "")))
    return match[0]


def render_tutorial(source: str) -> str:
    return render_tutorial_with_toc(source)[0]


def render_tutorial_with_toc(source: str) -> tuple[str, str]:
    # SuperFences handles fenced code nested under the drafts' three-space list indents.
    md = markdown.Markdown(
        tab_length=3,
        extensions=["pymdownx.superfences", "tables", "toc", "pymdownx.arithmatex"],
        extension_configs={
            "toc": {"toc_depth": "2-3"},
            "pymdownx.arithmatex": {
                "generic": True,
                "tex_inline_wrap": ["$", "$"],
                "tex_block_wrap": ["$$", "$$"],
            },
        },
    )
    html = md.convert(source)
    html = re.sub(r'<a href="([^"]+)"', lambda m: f'<a href="{tutorial_href(m[1])}"', html)
    html = re.sub(r"<p>\s*<img\s+([^>]*?)\s*/?>\s*</p>", tutorial_diagram, html)
    for stem, (alt, caption) in TUTORIAL_PLOTS.items():
        extension = "webp" if stem.startswith("dto-") else "png"
        html = html.replace(
            f"<!-- EXCIVIEW_FIGURE:{stem} -->", tutorial_figure(stem, extension, alt, caption)
        )
    html = html.replace("<table>", '<div class="table-scroll"><table>').replace(
        "</table>", "</table></div>"
    )
    return html, md.toc if md.toc_tokens else ""


MATHJAX = """<script>
    window.MathJax = { tex: { inlineMath: [["$", "$"]], displayMath: [["$$", "$$"]] } };
  </script>
  <script defer src="https://cdn.jsdelivr.net/npm/mathjax@3/es5/tex-mml-chtml.js"></script>"""


PAGE_HEADER = Template("""<!DOCTYPE html>
<html lang="en" data-theme="light">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>$title</title>
  <meta name="description" content="ExciView tutorials and tools for periodic BSE excitons, natural transition orbitals, and real-time TDDFT dynamical transition orbitals.">
  <link rel="canonical" href="https://ruiyiqm.github.io/ExciView/$path">
  <link rel="icon" type="image/svg+xml" href="${prefix}assets/v2/exciview-emblem.svg">
  <link rel="preconnect" href="https://fonts.googleapis.com">
  <link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
  <link href="https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;500;600&amp;family=IBM+Plex+Sans:ital,wght@0,400;0,500;0,600;0,700;1,400&amp;display=swap" rel="stylesheet">
  <script>
    (function () {
      var saved = null;
      try { saved = localStorage.getItem("exciview-theme"); } catch (e) {}
      var prefersDark = window.matchMedia && window.matchMedia("(prefers-color-scheme: dark)").matches;
      document.documentElement.setAttribute("data-theme", saved || (prefersDark ? "dark" : "light"));
    })();
  </script>
  $mathjax
  <style>
    :root {
      color-scheme: light dark;
      --bg: #ffffff;
      --bg-swiss: #fafaf7;
      --bg-subtle: #f4f6f9;
      --bg-code: #0d1320;
      --fg: #111827;
      --fg-muted: #52525b;
      --fg-soft: #71717a;
      --border: #e4e4e7;
      --border-strong: #d4d4d8;
      --rule: #d6d3cd;
      --cobalt: #1f4e79;
      --blue: #2563eb;
      --amber: #c2410c;
      --amber-soft: rgba(194, 65, 12, 0.10);
      --cobalt-soft: rgba(31, 78, 121, 0.08);
      --wm-fg: #0f2942;
      --wm-blue: #2563eb;
      --wm-accent: #c2410c;
      --font-sans: "IBM Plex Sans", -apple-system, BlinkMacSystemFont, "Segoe UI", Helvetica, Arial, sans-serif;
      --font-mono: "IBM Plex Mono", ui-monospace, SFMono-Regular, Menlo, monospace;
    }

    [data-theme="dark"] {
      --bg: #0b0f17;
      --bg-swiss: #0d1117;
      --bg-subtle: #111827;
      --bg-code: #06090f;
      --fg: #f4f4f5;
      --fg-muted: #a1a1aa;
      --fg-soft: #94a3b8;
      --border: #232b3a;
      --border-strong: #334155;
      --rule: #262e3d;
      --cobalt: #60a5fa;
      --blue: #60a5fa;
      --amber: #fb923c;
      --amber-soft: rgba(251, 146, 60, 0.14);
      --cobalt-soft: rgba(96, 165, 250, 0.12);
      --wm-fg: #f4f4f5;
      --wm-blue: #60a5fa;
      --wm-accent: #fb923c;
    }

    * { box-sizing: border-box; }
    html { scroll-behavior: smooth; }
    body {
      margin: 0;
      background: var(--bg-swiss);
      color: var(--fg);
      font-family: var(--font-sans);
      line-height: 1.6;
      -webkit-font-smoothing: antialiased;
      transition: background-color 0.2s ease, color 0.2s ease;
    }
    code, pre, .mono { font-family: var(--font-mono); }

    img.img-dark { display: none !important; }
    img.img-light { display: block !important; }
    [data-theme="dark"] img.img-dark { display: block !important; }
    [data-theme="dark"] img.img-light { display: none !important; }

    .container {
      max-width: 1120px;
      margin: 0 auto;
      padding: 0 2rem;
    }
    @media (max-width: 640px) { .container { padding: 0 1.2rem; } }

    .topbar {
      padding: 1.15rem 0;
      border-bottom: 1.5px solid var(--fg);
      display: flex;
      justify-content: space-between;
      align-items: center;
      gap: 1rem;
      font-family: var(--font-mono);
      font-size: 0.74rem;
      letter-spacing: 0.04em;
    }
    .topbar-brand {
      color: inherit;
      text-decoration: none;
      display: inline-flex;
      align-items: center;
      gap: 0.5rem;
      font-weight: 500;
    }
    .topbar-brand img { flex-shrink: 0; }
    .topbar-nav {
      white-space: nowrap;
      display: flex;
      align-items: center;
      gap: 1.15rem;
      flex-wrap: wrap;
    }
    .topbar-nav a {
      color: var(--fg-muted);
      text-decoration: none;
    }
    .topbar-nav a:hover { color: var(--fg); }
    @media (max-width: 1000px) {
      .topbar { flex-wrap: wrap; }
      .topbar-nav { gap: 0.75rem; }
    }
    @media (max-width: 760px) {
      .topbar { flex-wrap: nowrap; font-size: 0.67rem; }
      .topbar-brand { text-wrap: balance; }
      .topbar-nav { flex-wrap: nowrap; }
      .topbar-nav a { display: none; }
    }

    .theme-btn {
      appearance: none;
      border: 1px solid var(--rule);
      background: var(--bg);
      color: var(--fg-muted);
      font-family: var(--font-mono);
      font-size: 0.72rem;
      padding: 0.24rem 0.55rem;
      border-radius: 2px;
      cursor: pointer;
    }
    .theme-btn:hover { border-color: var(--cobalt); color: var(--cobalt); }

    .hero {
      padding: 3rem 0 2.8rem;
      border-bottom: 1px solid var(--rule);
      display: grid;
      grid-template-columns: 1.05fr 0.95fr;
      gap: 2.8rem;
      align-items: center;
    }
    @media (max-width: 880px) { .hero { grid-template-columns: 1fr; padding: 2.2rem 0; } }

    .kicker {
      font-family: var(--font-mono);
      font-size: 0.75rem;
      color: var(--amber);
      letter-spacing: 0.06em;
      font-weight: 600;
      margin-bottom: 0.85rem;
    }
    .hero-title {
      font-size: clamp(3rem, 5.2vw, 4.1rem);
      line-height: 1;
      margin: 0 0 1.15rem;
    }
    .wm-svg { display: block; height: 1.05em; width: auto; max-width: 100%; }
    .hero-lead {
      font-size: 1.02rem;
      color: var(--fg-muted);
      margin: 0 0 1.5rem;
    }
    .actions {
      display: flex;
      flex-wrap: wrap;
      gap: 0.65rem;
      margin-bottom: 1.25rem;
    }
    .btn {
      display: inline-flex;
      align-items: center;
      gap: 0.45rem;
      padding: 0.58rem 1.05rem;
      border-radius: 2px;
      font-size: 0.86rem;
      font-weight: 600;
      text-decoration: none;
      cursor: pointer;
      transition: opacity 0.15s ease, border-color 0.15s ease, color 0.15s ease;
    }
    .btn-primary { background: var(--cobalt); color: #ffffff; border: 1px solid transparent; }
    [data-theme="dark"] .btn-primary { color: #090d14; }
    .btn-primary:hover { opacity: 0.9; }
    .btn-ghost { background: transparent; color: var(--fg); border: 1px solid var(--border-strong); }
    .btn-ghost:hover { border-color: var(--cobalt); color: var(--cobalt); }

    @media (max-width: 480px) {
      .actions { gap: 0.4rem; }
      .actions .btn { font-size: 0.8rem; padding: 0.55rem 0.6rem; }
    }

    .cli-bar {
      display: flex;
      width: 100%;
      align-items: center;
      gap: 0.65rem;
      font-family: var(--font-mono);
      font-size: 0.78rem;
      padding: 0.52rem 0.75rem 0.52rem 0.85rem;
      border-radius: 2px;
      background: var(--bg);
      border: 1px solid var(--rule);
      color: var(--fg);
      max-width: 100%;
    }
    .cli-bar .prompt { color: var(--amber); font-weight: 600; user-select: none; }
    .cli-bar .cmd-text { flex: 1; min-width: 0; overflow-x: auto; white-space: nowrap; }
    .copy-btn {
      appearance: none;
      border: 1px solid var(--rule);
      background: var(--bg-subtle);
      color: var(--fg-muted);
      font-family: var(--font-mono);
      font-size: 0.68rem;
      padding: 0.18rem 0.48rem;
      border-radius: 2px;
      cursor: pointer;
      flex-shrink: 0;
    }
    .copy-btn:hover { border-color: var(--cobalt); color: var(--cobalt); }

    .hero-figure {
      border: 1px solid var(--rule);
      background: var(--bg);
      padding: 0.9rem;
    }
    .hero-figure img { width: 100%; height: auto; }
    .hero-meta {
      display: flex;
      justify-content: space-between;
      align-items: baseline;
      flex-wrap: wrap;
      gap: 0.5rem 0.75rem;
      border-top: 1px solid var(--rule);
      padding-top: 0.7rem;
      margin-top: 0.7rem;
      font-size: 0.76rem;
      color: var(--fg-muted);
    }

    .spec-strip {
      display: grid;
      grid-template-columns: repeat(4, 1fr);
      border-bottom: 1px solid var(--rule);
      font-family: var(--font-mono);
    }
    @media (max-width: 760px) { .spec-strip { grid-template-columns: repeat(2, 1fr); } }
    .spec-cell {
      padding: 0.9rem 1rem;
      border-right: 1px solid var(--rule);
    }
    .spec-cell:first-child { padding-left: 0; }
    .spec-cell:last-child { padding-right: 0; border-right: none; }
    @media (max-width: 760px) {
      .spec-cell:nth-child(2n) { padding-right: 0; border-right: none; }
      .spec-cell:nth-child(odd) { padding-left: 0; }
      .spec-cell:nth-child(n+3) { border-top: 1px solid var(--rule); }
    }
    .spec-cell small {
      display: block;
      font-size: 0.67rem;
      text-transform: uppercase;
      letter-spacing: 0.08em;
      color: var(--fg-soft);
      margin-bottom: 0.15rem;
    }
    .spec-cell strong {
      font-size: 0.83rem;
      color: var(--fg);
      font-weight: 500;
    }

    .section-row {
      display: grid;
      grid-template-columns: 1fr 3fr;
      gap: 0;
      padding: 2.8rem 0;
      border-bottom: 1px solid var(--rule);
    }
    .hero > *, .section-row > *, .modules-grid > *, .ref-item > * { min-width: 0; }
    @media (min-width: 861px) {
      .section-row > :first-child { padding-right: 1.5rem; }
      .section-row > :last-child { margin-left: 1rem; }
    }
    @media (max-width: 860px) { .section-row { grid-template-columns: 1fr; gap: 1.2rem; padding: 2.2rem 0; } }
    .section-title {
      text-align: left;
      text-wrap: balance;
      font-size: 1.28rem;
      font-weight: 600;
      margin: 0;
      line-height: 1.3;
      letter-spacing: -0.015em;
    }
    .section-note {
      text-align: left;
      text-wrap: pretty;
      font-size: 0.85rem;
      color: var(--fg-muted);
      margin: 0.65rem 0 0;
    }

    .frame-box {
      border: 1px solid var(--rule);
      background: var(--bg);
      padding: 1.15rem;
    }
    .frame-box img { width: 100%; height: auto; }

    .modules-grid {
      display: grid;
      grid-template-columns: repeat(2, 1fr);
      gap: 1.6rem 2.2rem;
    }
    @media (max-width: 720px) { .modules-grid { grid-template-columns: 1fr; } }
    .module {
      border-top: 1px solid var(--rule);
      padding-top: 0.85rem;
    }
    .module-eq {
      font-family: var(--font-mono);
      font-size: 0.73rem;
      color: var(--cobalt);
      margin-bottom: 0.3rem;
    }
    .module h3 {
      font-size: 1rem;
      margin: 0 0 0.35rem;
      font-weight: 600;
    }
    .module p {
      margin: 0;
      font-size: 0.87rem;
      color: var(--fg-muted);
    }

    .hero-lead, .module p, .method-prose, .ref-body p {
      text-align: justify;
      text-justify: inter-word;
      -webkit-hyphens: auto;
      hyphens: auto;
    }
    .module p code, .method-prose code, .tutorial-prose :not(pre) > code {
      font-size: 0.84em;
      overflow-wrap: break-word;
      hyphens: none;
    }
    #tutorials .module { display: flex; flex-direction: column; align-items: flex-start; }
    #tutorials .module p { margin-bottom: 1rem; }
    #tutorials .btn { margin-top: auto; }

    .tutorial-layout {
      display: grid;
      grid-template-columns: 14rem minmax(0, 1fr);
      gap: 2.25rem;
      padding: 3rem 0;
    }
    .tutorial-toc {
      position: sticky;
      top: 1.5rem;
      align-self: start;
      max-height: calc(100vh - 3rem);
      overflow: auto;
      font-size: 0.85rem;
      overflow-wrap: anywhere;
    }
    .tutorial-toc summary {
      cursor: pointer;
      color: var(--cobalt);
      font-weight: 600;
      padding-bottom: 0.5rem;
      border-bottom: 1px solid var(--rule);
    }
    .tutorial-toc ul { list-style: none; padding: 0; margin: 0; }
    .tutorial-toc ul ul { padding-left: 0.85rem; border-left: 1px solid var(--rule); }
    .tutorial-toc li { margin: 0.55rem 0; }
    .tutorial-toc a { text-decoration: none; color: var(--fg-muted); }
    .tutorial-toc a:hover { color: var(--cobalt); text-decoration: underline; }
    .tutorial-toc code { font-size: 0.9em; }
    .tutorial-nav {
      display: flex;
      flex-wrap: wrap;
      justify-content: space-between;
      gap: 0.8rem;
      border-top: 1px solid var(--rule);
      padding-top: 1rem;
      margin-top: 2.5rem;
      font-size: 0.9rem;
    }
    .tutorial-figure { margin: 2rem 0; }
    .tutorial-figure img { width: 100%; height: auto; }
    .tutorial-figure figcaption {
      margin-top: 0.6rem;
      color: var(--fg-muted);
      font-size: 0.88rem;
      line-height: 1.5;
    }
    .tutorial-figure a, .frame-box a { display: block; cursor: zoom-in; }
    [data-theme="light"] .zoom-dark, [data-theme="dark"] .zoom-light { display: none; }
    @media (max-width: 900px) {
      .tutorial-figure a, .frame-box a {
        color: var(--cobalt);
        font-size: 0.8rem;
        overflow-x: auto;
        text-decoration: none;
      }
      .tutorial-figure a::after, .frame-box a::after {
        content: "+  Enlarge figure";
        display: block;
        position: sticky;
        left: 0;
        margin-top: 0.35rem;
      }
      .tutorial-figure a.expanded img, .frame-box a.expanded img {
        width: 960px;
        cursor: zoom-out;
      }
      .tutorial-figure a.expanded::after, .frame-box a.expanded::after {
        content: "−  Fit to screen";
      }
    }
    .tutorial-prose p, .tutorial-prose li { text-align: left; hyphens: none; }
    .tutorial-prose {
      min-width: 0;
      line-height: 1.75;
      overflow-wrap: anywhere;
    }
    @media (max-width: 900px) {
      .tutorial-layout { display: block; max-width: 820px; margin: auto; }
      .tutorial-toc { position: static; max-height: none; margin-bottom: 1.5rem; }
    }
    .tutorial-layout:not(:has(.tutorial-toc)) { display: block; }
    .tutorial-prose :is(h1, h2, h3) { scroll-margin-top: 1rem; line-height: 1.25; text-wrap: balance; }
    .tutorial-prose h1 { font-size: clamp(2rem, 4vw, 2.8rem); margin: 0 0 1.5rem; }
    .tutorial-prose h2 { color: var(--cobalt); margin: 0 0 1rem; }
    .tutorial-prose h3 { margin: 2rem 0 0.8rem; }
    .tutorial-prose a { color: var(--cobalt); text-underline-offset: 0.2em; }
    .tutorial-prose hr { border: none; border-top: 1px solid var(--rule); margin: 2.5rem 0; }
    .tutorial-prose blockquote {
      background: var(--cobalt-soft);
      border-left: 3px solid var(--cobalt);
      margin: 1.5rem 0;
      padding: 0.25rem 1.2rem;
    }
    .tutorial-prose :is(ol, ul) { padding-left: 1.45rem; }
    .tutorial-prose li { margin: 0.55rem 0; }
    .tutorial-prose li::marker { color: var(--amber); font-weight: 600; }
    .tutorial-prose :not(pre) > code { background: var(--bg-subtle); color: var(--cobalt); }
    .tutorial-prose :is(pre, .table-scroll, div.arithmatex) { margin: 1.5rem 0; overflow-x: auto; }
    .tutorial-prose table {
      width: 100%;
      border-collapse: collapse;
      background: var(--bg);
      font-size: 0.88rem;
      line-height: 1.5;
      overflow-wrap: normal;
    }
    .tutorial-prose th, .tutorial-prose td {
      border: 1px solid var(--rule);
      padding: 0.7rem;
      text-align: left;
      vertical-align: top;
      min-width: 8rem;
    }
    .tutorial-prose th { background: var(--cobalt-soft); color: var(--cobalt); }
    .tutorial-prose div.arithmatex { color: var(--cobalt); }
    .tutorial-prose mjx-container[display="true"] { min-width: max-content; }
    .tutorial-prose span.arithmatex { white-space: nowrap; }
    @media (max-width: 640px) {
      .tutorial-layout { padding: 1.25rem 0 2rem; }
      .tutorial-prose div.arithmatex { margin: 1rem 0; }
    }

    .tabs {
      display: flex;
      gap: 0.4rem;
      margin-bottom: 0.75rem;
      flex-wrap: wrap;
    }
    .tab-btn {
      font-family: var(--font-mono);
      font-size: 0.76rem;
      padding: 0.36rem 0.82rem;
      border-radius: 2px;
      border: 1px solid var(--rule);
      background: var(--bg);
      color: var(--fg-muted);
      cursor: pointer;
    }
    .tab-btn.active {
      background: var(--cobalt);
      color: #ffffff;
      border-color: var(--cobalt);
    }
    [data-theme="dark"] .tab-btn.active { color: #090d14; }
    .tab-panel { display: none; }
    .tab-panel.active { display: block; }

    .code-block, .tutorial-prose pre {
      margin: 0;
      padding: 1.1rem 1.25rem;
      border-radius: 3px;
      background: var(--bg-code);
      color: #e2e8f0;
      font-family: var(--font-mono);
      font-size: 0.79rem;
      line-height: 1.65;
      overflow-x: auto;
      border: 1px solid rgba(148, 163, 184, 0.16);
    }
    .code-block .kw { color: #60a5fa; }
    .code-block .fl { color: #93c5fd; }
    .code-block .val { color: #fdba74; }
    .code-block .cm { color: #94a3b8; }

    .method-prose {
      margin: 0 0 1.4rem;
      font-size: 0.92rem;
      color: var(--fg-muted);
    }
    .ref-list {
      list-style: none;
      margin: 0;
      padding: 0;
      border-top: 1px solid var(--rule);
    }
    .ref-item {
      padding: 1rem 0;
      border-bottom: 1px solid var(--rule);
      display: grid;
      grid-template-columns: 160px 1fr;
      gap: 1.25rem;
      align-items: baseline;
    }
    @media (max-width: 680px) { .ref-item { grid-template-columns: 1fr; gap: 0.35rem; } }
    .ref-label {
      font-family: var(--font-mono);
      font-size: 0.72rem;
      text-transform: uppercase;
      letter-spacing: 0.06em;
      color: var(--cobalt);
      font-weight: 600;
    }
    .ref-note { font-size: 0.82rem; color: var(--fg-muted); }
    .ref-label.soon { color: var(--amber); }
    .ref-body {
      font-size: 0.89rem;
      color: var(--fg);
    }
    .ref-body p { margin: 0 0 0.3rem; }
    .ref-links {
      font-family: var(--font-mono);
      font-size: 0.76rem;
      color: var(--fg-muted);
    }
    .ref-links a { color: var(--cobalt); text-decoration: none; font-weight: 500; }
    .ref-links a:hover { text-decoration: underline; }

    .site-footer {
      padding: 1.9rem 0 2.8rem;
      display: flex;
      justify-content: space-between;
      flex-wrap: wrap;
      gap: 1rem;
      font-size: 0.82rem;
      color: var(--fg-muted);
    }
    .site-footer a { color: var(--cobalt); text-decoration: none; font-weight: 500; }
    .site-footer a:hover { text-decoration: underline; }
  </style>
</head>
<body>

  <div class="container">
    <nav class="topbar" aria-label="Primary">
      <a class="topbar-brand" href="${prefix}index.html">
        <img src="${prefix}assets/v2/exciview-emblem.svg" width="20" height="20" alt="">
        <span>EXCIVIEW &mdash; EXCITON &amp; DTO ANALYSIS</span>
      </a>
      <div class="topbar-nav">
        <a href="$home#flow">01 FLOW</a>
        <a href="$home#modules">02 MODULES</a>
        <a href="$home#quickstart">03 CLI</a>
        <a href="$home#tutorials">04 TUTORIALS</a>
        <a href="$home#references">05 METHOD</a>
        <a href="https://github.com/ruiyiQM/ExciView/blob/main/docs/README.md">DOCS &#8599;</a>
        <strong style="color:var(--cobalt)">$release</strong>
        <button type="button" class="theme-btn" id="theme-toggle" aria-label="Toggle color theme">&#9728; / &#9790;</button>
      </div>
    </nav>

""")


LANDING_PAGE = r"""
  <svg width="0" height="0" style="position:absolute" aria-hidden="true">
    <defs>
      <symbol id="f4-wm" viewBox="0 0 256 56">
        <g fill="none" stroke="var(--wm-fg)" stroke-width="4.4" stroke-linecap="square" stroke-linejoin="bevel">
          <path d="M5 12 H29"/>
          <path d="M5 28 H23" stroke="var(--wm-blue)"/>
          <path d="M5 44 H29"/>
          <path d="M40 21 L60 44"/>
          <path d="M60 21 L40 44"/>
          <path d="M91.6 25.4 A11.5 11.5 0 1 0 91.6 39.6"/>
          <path d="M104 21 V44"/>
          <path d="M119 12 L134 44 L149 12" stroke="var(--wm-blue)"/>
          <path d="M160 21 V44"/>
          <path d="M171.5 32.5 H194.5 A11.5 11.5 0 1 0 191.5 40.2"/>
          <path d="M204 21 L213.5 44 L225 25 L236.5 44 L246 21"/>
        </g>
        <circle cx="50" cy="32.5" r="3.1" fill="var(--wm-accent)"/>
        <circle cx="104" cy="12" r="2.9" fill="var(--wm-accent)"/>
        <circle cx="160" cy="12" r="2.9" fill="var(--wm-blue)"/>
      </symbol>
    </defs>
  </svg>

    <header class="hero">
      <div>
        <div class="kicker">PERIODIC BSE &middot; NTO &middot; REAL-TIME DTO</div>
        <h1 class="hero-title">
          <svg class="wm-svg" viewBox="0 0 256 56" role="img" aria-label="ExciView"><use href="#f4-wm"/></svg>
        </h1>
        <p class="hero-lead">
          Analyze periodic BSE exciton wavefunctions from <strong>FHI-aims</strong>, <strong>HGAQ/LibBSE</strong>, and experimental <strong>ABACUS</strong> workflows. Follow electronic excitations in real time with dynamical transition orbitals (DTOs) from <strong>PySCF</strong> and <strong>QBACH</strong> TDDFT trajectories.
        </p>
        <div class="actions">
          <a class="btn btn-primary" href="https://github.com/ruiyiQM/ExciView">GitHub Repository &#8599;</a>
          <a class="btn btn-ghost" href="#tutorials">Tutorials</a>
          <a class="btn btn-ghost" href="https://github.com/ruiyiQM/ExciView/blob/main/docs/README.md">User Manual</a>
        </div>
        <div class="cli-bar">
          <span class="prompt">$</span>
          <span class="cmd-text" id="install-cmd">python -m pip install exciview</span>
          <button type="button" class="copy-btn" id="copy-install">Copy</button>
        </div>
      </div>

      <figure class="hero-figure" style="margin:0">
        <img class="img-light" src="assets/v2/lif-conditional-hero-light.png" alt="Coherent conditional electron density of rock-salt LiF on the (001) plane">
        <img class="img-dark" src="assets/v2/lif-conditional-hero-dark.png" alt="Coherent conditional electron density of rock-salt LiF on the (001) plane">
        <figcaption class="hero-meta">
          <span><strong>LiF (001)</strong> &middot; Coherent conditional electron density</span>
          <span class="mono" style="color:var(--cobalt)">FHI-aims G&#8320;W&#8320; + LibBSE &middot; TDA</span>
        </figcaption>
      </figure>
    </header>

    <div class="spec-strip">
      <div class="spec-cell"><small>Release</small><strong>@RELEASE@ &middot; <span style="white-space:nowrap">BSD-3-Clause</span></strong></div>
      <div class="spec-cell"><small>Backends</small><strong>FHI-aims &middot; LibBSE &middot; QBACH &middot; ABACUS</strong></div>
      <div class="spec-cell"><small>Core Runtime</small><strong>Python &ge; 3.9 &middot; NumPy</strong></div>
      <div class="spec-cell"><small>Upstream</small><strong>HGAQ/LibBSE tools/ExciView</strong></div>
    </div>

    <section id="flow" class="section-row">
      <div>
        <div class="kicker" style="margin-bottom:0.4rem">01 / DATA FLOW</div>
        <h2 class="section-title">Unified Pipeline for Excited-State Analysis</h2>
        <p class="section-note">
          ExciView runs all core analyses in Python with NumPy. Use <code>exciview stage</code> to prepare ABACUS LibRPA exports and <code>exciview inspect</code> to check the states and k-mesh of a completed run.
        </p>
      </div>
      <div class="frame-box">
        <a class="zoom-light" href="assets/v2/workflow-light.svg"><img class="img-light" src="assets/v2/workflow-light.svg" alt="ExciView analysis data flow"></a>
        <a class="zoom-dark" href="assets/v2/workflow-dark.svg"><img class="img-dark" src="assets/v2/workflow-dark.svg" alt="ExciView analysis data flow"></a>
      </div>
    </section>

    <section id="modules" class="section-row">
      <div>
        <div class="kicker" style="margin-bottom:0.4rem">02 / MODULES</div>
        <h2 class="section-title">Physics &amp; Analysis Capabilities</h2>
      </div>
      <div class="modules-grid">
        <div class="module">
          <div class="module-eq">&rho;<sub>e</sub>(r<sub>e</sub> | r<sub>h</sub>) &middot; 3D FFT &middot; TDA &amp; Full-BSE</div>
          <h3>Conditional Exciton Density</h3>
          <p>Fix the hole or electron with <code>exciview conditional</code> and export the coherent 3D density as <code>.npz</code> and Gaussian <code>.cube</code> files.</p>
        </div>
        <div class="module">
          <div class="module-eq">T<sub>k</sub> = U &Sigma; V&dagger; &middot; &lambda; = &sigma;&sup2;</div>
          <h3>Natural Transition Orbitals (NTOs)</h3>
          <p>Use <code>exciview nto</code> on TDA states to compute per-k singular values, participation ratios, coherent marginals and real-space pair densities.</p>
        </div>
        <div class="module">
          <div class="module-eq">X = L&dagger;D = U diag(sin &theta;) V&dagger; &middot; w<sub>p</sub> = sin&sup2;&theta;<sub>p</sub></div>
          <h3>Dynamical Transition Orbitals (DTOs)</h3>
          <p>Resolve principal angles by residual SVD from occupied-orbital NPZ trajectories. Use <code>exciview dto</code> for read-only import of plane-wave QBACH logs and cubes.</p>
        </div>
        <div class="module">
          <div class="module-eq">w(k,v,c) = (|X|&sup2; + |Y|&sup2;) / N<sub>+</sub></div>
          <h3>Average Hole &amp; Electron Densities</h3>
          <p>Use <code>exciview average</code> to sum band densities from FHI-aims cubes, ABACUS cubes or direct NAOs with TDA or unrelaxed LibBSE Full-BSE weights.</p>
        </div>
        <div class="module">
          <div class="module-eq">w(k, v, c) &middot; Mulliken Projections</div>
          <h3>Reciprocal Weights &amp; Mulliken Projections</h3>
          <p>Export k-point weights and dominant transitions with <code>exciview report</code>. Resolve atomic and orbital contributions with <code>exciview mulliken</code>.</p>
        </div>
        <div class="module">
          <div class="module-eq">&epsilon;&#8322;(&omega;) &middot; Lorentzian / Gaussian</div>
          <h3>Optical Absorption Spectra</h3>
          <p>Generate absorption spectra from ELSI transition dipoles with <code>exciview spectrum</code>. Choose Lorentzian or Gaussian broadening and export the spectrum as CSV.</p>
        </div>
      </div>
    </section>

    <section id="quickstart" class="section-row">
      <div>
        <div class="kicker" style="margin-bottom:0.4rem">03 / QUICK START</div>
        <h2 class="section-title">Reproducible CLI Recipes</h2>
      </div>
      <div>
        <div class="tabs" role="tablist">
          <button type="button" class="tab-btn active" role="tab" aria-selected="true" data-tab="cond">Conditional Density (LiF)</button>
          <button type="button" class="tab-btn" role="tab" aria-selected="false" data-tab="nto">Natural Transition Orbitals</button>
          <button type="button" class="tab-btn" role="tab" aria-selected="false" data-tab="elsi">FHI-aims ELSI</button>
          <button type="button" class="tab-btn" role="tab" aria-selected="false" data-tab="dto">DTO (Real-Time / QBACH)</button>
          <button type="button" class="tab-btn" role="tab" aria-selected="false" data-tab="avg">Average Density (MgO)</button>
        </div>
        <div class="tab-panel active" role="tabpanel" data-panel="cond">
<pre class="code-block"><span class="cm"># Run offline rock-salt LiF Full-BSE conditional density from a source checkout</span>
<span class="kw">exciview inspect</span> examples/conditional_density/input <span class="fl">--bse-mode</span> full
<span class="kw">exciview conditional</span> run \
  <span class="fl">--source</span> examples/conditional_density/input \
  <span class="fl">--orbitals</span> examples/conditional_density/input/aims_export \
  <span class="fl">--states</span> <span class="val">0 1 2</span> <span class="fl">--fix</span> hole <span class="fl">--atom</span> <span class="val">2</span> <span class="fl">--offset</span> <span class="val">0.25 0 0</span> \
  <span class="fl">--bse-mode</span> full \
  <span class="fl">--output-prefix</span> out/lif-density <span class="fl">--write-cube</span> <span class="fl">--crop-cells</span> <span class="val">2 2 2</span></pre>
        </div>
        <div class="tab-panel" role="tabpanel" data-panel="nto">
<pre class="code-block"><span class="cm"># TDA weights from the bundled LiF run</span>
<span class="kw">exciview nto</span> run <span class="fl">--source</span> examples/conditional_density/input <span class="fl">--state</span> <span class="val">0</span> <span class="fl">--output-prefix</span> out/s0

<span class="cm"># For pair densities, set RUN and CUBES to a native-gauge TDA run and its normalized cubes.</span>
<span class="kw">exciview nto</span> run <span class="fl">--source</span> "$RUN" <span class="fl">--state</span> <span class="val">0</span> <span class="fl">--orbitals</span> "$CUBES" <span class="fl">--pair</span> <span class="val">0 0</span> <span class="fl">--output-prefix</span> out/nto</pre>
        </div>
        <div class="tab-panel" role="tabpanel" data-panel="elsi">
<pre class="code-block"><span class="cm"># Reciprocal-space report and broadened optical absorption spectrum</span>
<span class="kw">exciview report</span> aims_run 0 out/state-0 <span class="fl">--retained-mass</span> <span class="val">0.99</span>
<span class="kw">exciview spectrum</span> aims_run out/spectrum.csv \
  <span class="fl">--broadening</span> lorentzian <span class="fl">--width</span> <span class="val">0.20</span> \
  <span class="fl">--energy-min</span> <span class="val">0</span> <span class="fl">--energy-max</span> <span class="val">10</span> <span class="fl">--step</span> <span class="val">0.01</span> <span class="fl">--axis</span> x</pre>
        </div>
        <div class="tab-panel" role="tabpanel" data-panel="dto">
<pre class="code-block"><span class="cm"># Track modes across selected frames of an occupied-orbital trajectory</span>
<span class="kw">exciview dto</span> run <span class="fl">--source</span> <span class="val">build/benzene/proton.npz</span> \
  <span class="fl">--frames</span> <span class="val">0 20 40</span> <span class="fl">--track-modes</span> <span class="fl">--output-prefix</span> <span class="val">out/selected</span>

<span class="cm"># Import QBACH stdout and convert modulus cubes to bohr^-3 densities</span>
<span class="kw">exciview dto</span> import-qbach <span class="fl">--log</span> <span class="val">stage2b.out</span> <span class="fl">--cubes-dir</span> <span class="val">cubes</span> \
  <span class="fl">--write-density-cubes</span> <span class="fl">--output-prefix</span> <span class="val">out/qbach</span></pre>
        </div>
        <div class="tab-panel" role="tabpanel" data-panel="avg">
<pre class="code-block"><span class="cm"># Prepare FHI-aims requests for MgO. The checkout includes synthetic cubes.</span>
<span class="kw">exciview average</span> prepare <span class="fl">--source</span> examples/average_density/input <span class="fl">--state</span> <span class="val">0</span>
<span class="kw">exciview average</span> run <span class="fl">--source</span> examples/average_density/input \
  <span class="fl">--orbitals</span> examples/average_density/input <span class="fl">--cube-unit</span> <span class="val">bohr^-3</span> \
  <span class="fl">--output-prefix</span> out/average-density</pre>
        </div>
      </div>
    </section>

    <section id="tutorials" class="section-row">
      <div>
        <div class="kicker" style="margin-bottom:0.4rem">04 / TUTORIALS</div>
        <h2 class="section-title">Hands-on Workflows</h2>
      </div>
      <div class="modules-grid">
        <div class="module">
          <h3>Real-Time Dynamical Transition Orbitals (DTOs)</h3>
          <p>Verify weak kicks and a proton pass in PySCF benzene. See how residual SVD avoids overlap cancellation, apply 1/Ω and cos²θ normalization to plane-wave QBACH cubes, and inspect the densities in VESTA.</p>
          <a class="btn btn-ghost" href="tutorials/dto.html">Read the DTO tutorial &rarr;</a>
        </div>
        <div class="module">
          <h3>Average Exciton Hole &amp; Electron Densities</h3>
          <p>Start with offline MgO, then export FHI-aims <code>eigenstate_density</code> cubes for FHI-aims or LibBSE. Compare TDA and Full-BSE unrelaxed weights and set up VESTA for bohr⁻³ or Å⁻³.</p>
          <a class="btn btn-ghost" href="tutorials/average-density.html">Read the average-density tutorial &rarr;</a>
        </div>
      </div>
    </section>

    <section id="references" class="section-row" style="border-bottom:none">
      <div>
        <div class="kicker" style="margin-bottom:0.4rem">05 / METHOD &amp; REFERENCES</div>
        <h2 class="section-title">Methodology &amp; Related Work</h2>
      </div>
      <div>
        <p class="method-prose">
          ExciView operates directly on converged periodic Bethe&ndash;Salpeter equation and LR-TDDFT two-particle amplitudes&mdash;both Tamm&ndash;Dancoff eigenvectors <em>A<sup>S</sup><sub>vc<strong>k</strong></sub></em> and Full-BSE resonant/antiresonant pairs (<em>X, Y</em>)&mdash;without re-solving the electronic structure. Fixing the hole (or electron) coordinate on a periodic lattice reconstructs the coherent real-space conditional density &rho;<sub>e</sub>(<strong>r</strong><sub>e</sub> | <strong>r</strong><sub>h</sub>) via 3D FFT while preserving Bloch phase coherence across bands and <strong>k</strong>-points. For TDA states, per-<strong>k</strong> singular value decomposition of the transition matrix yields compact natural transition orbital pairs alongside Mulliken and Brillouin-zone decompositions. For real-time TDDFT, <code>exciview dto</code> projects the evolving occupied orbitals out of the reference space. The singular values of this orthogonal residual give the sines of the principal angles, preserving weak excitations.
        </p>
        <ul class="ref-list">
          <li class="ref-item">
            <span class="ref-label">Exciton Analysis</span>
            <div class="ref-body">
              <p>S. Bhattacharya, J. Xu, R. Zhou, and Y. Kanai, <em>Proton Quantum Effects on Electronic Excitation in Hydrogen-Bonded Organic Solid: A First-Principles Green&rsquo;s Function Theory Study</em>, <em>J. Phys. Chem. Lett.</em> <strong>17</strong>, 1419&ndash;1427 (2026).</p>
              <div class="ref-links">
                <a href="https://doi.org/10.1021/acs.jpclett.5c03515">DOI: 10.1021/acs.jpclett.5c03515</a> &middot;
                <a href="https://arxiv.org/abs/2602.07791">arXiv:2602.07791</a>
              </div>
            </div>
          </li>
          <li class="ref-item">
            <span class="ref-label">Periodic BSE@GW</span>
            <div class="ref-body">
              <p>R. Zhou<sup>†</sup>, Y. Yao<sup>†</sup>, V. Blum, X. Ren, and Y. Kanai, <em>All-Electron BSE@GW Method with Numeric Atom-Centered Orbitals for Extended Periodic Systems</em>, <em>J. Chem. Theory Comput.</em> <strong>21</strong>, 291&ndash;306 (2025).</p>
              <div class="ref-links">
                <a href="https://doi.org/10.1021/acs.jctc.4c01245">DOI: 10.1021/acs.jctc.4c01245</a> &middot;
                <a href="https://arxiv.org/abs/2406.11122">arXiv:2406.11122</a>
              </div>
            </div>
          </li>
          <li class="ref-item">
            <span class="ref-label">Real-Time DTO</span>
            <div class="ref-body">
              <p>R. Zhou and Y. Kanai, <em>Dynamical transition orbitals: A particle–hole description in real-time TDDFT dynamics</em>, <em>J. Chem. Phys.</em> <strong>154</strong>, 054107 (2021).</p>
              <div class="ref-links">
                <a href="https://doi.org/10.1063/5.0035435">DOI: 10.1063/5.0035435</a> &middot;
                <a href="https://ruiyiqm.github.io/blog/2026/dynamical-transition-orbitals/">Conceptual Blog Post</a>
              </div>
            </div>
          </li>
          <li class="ref-item">
            <span class="ref-label soon">LibBSE &middot; Coming Soon</span>
            <div class="ref-body">
              <p><em>LibBSE</em> &mdash; periodic Bethe&ndash;Salpeter equation solver with integrated <code>ExciView</code> exciton post-processing (<code>tools/ExciView/</code>). Manuscript in preparation.</p>
              <div class="ref-links">
                <a href="https://github.com/HGAQ/LibBSE">github.com/HGAQ/LibBSE</a> &middot;
                <a href="https://github.com/HGAQ/LibBSE/tree/main/examples/09_libbse_exciview_analysis">LiF Workflow Example</a>
              </div>
            </div>
          </li>
        </ul>
        <p class="ref-note"><sup>†</sup> Co-first authors.</p>
      </div>
    </section>

"""


PAGE_FOOTER = """
    <footer class="site-footer" style="border-top:1px solid var(--rule)">
      <span>ExciView &middot; BSD-3-Clause &middot; Developed by Ruiyi Zhou</span>
      <span>
        <a href="https://github.com/ruiyiQM/ExciView">GitHub</a> &middot;
        <a href="https://github.com/ruiyiQM/ExciView/blob/main/docs/README.md">Manual</a> &middot;
        <a href="https://github.com/ruiyiQM/ExciView/blob/main/docs/data-contract.md">Data Contract</a> &middot;
        <a href="https://github.com/HGAQ/LibBSE">HGAQ/LibBSE</a> &middot;
        <a href="https://ruiyiqm.github.io/software/">ruiyiqm.github.io</a>
      </span>
    </footer>
  </div>

  <script>
    (function () {
      var root = document.documentElement;
      var toggle = document.getElementById("theme-toggle");
      if (toggle) {
        toggle.addEventListener("click", function () {
          var next = root.getAttribute("data-theme") === "dark" ? "light" : "dark";
          root.setAttribute("data-theme", next);
          try { localStorage.setItem("exciview-theme", next); } catch (e) {}
        });
      }
      var contents = document.querySelector(".tutorial-toc details");
      if (contents && window.matchMedia("(max-width: 900px)").matches) contents.open = false;
      document.querySelectorAll(".tutorial-figure a, .frame-box a").forEach(function (link) {
        link.addEventListener("click", function (event) {
          if (window.matchMedia("(max-width: 900px)").matches) {
            event.preventDefault();
            link.classList.toggle("expanded");
          }
        });
      });
      var copyBtn = document.getElementById("copy-install");
      var cmdEl = document.getElementById("install-cmd");
      if (copyBtn) {
        if (cmdEl && navigator.clipboard && navigator.clipboard.writeText) {
          copyBtn.addEventListener("click", function () {
            navigator.clipboard.writeText(cmdEl.textContent.trim()).then(function () {
              copyBtn.textContent = "Copied";
              setTimeout(function () { copyBtn.textContent = "Copy"; }, 1600);
            }).catch(function () {});
          });
        } else {
          copyBtn.style.display = "none";
        }
      }
      var tabBtns = document.querySelectorAll(".tab-btn");
      var panels = document.querySelectorAll(".tab-panel");
      tabBtns.forEach(function (btn) {
        btn.addEventListener("click", function () {
          var target = btn.getAttribute("data-tab");
          tabBtns.forEach(function (b) {
            var on = b === btn;
            b.classList.toggle("active", on);
            b.setAttribute("aria-selected", on ? "true" : "false");
          });
          panels.forEach(function (p) { p.classList.toggle("active", p.getAttribute("data-panel") === target); });
        });
      });
    })();
  </script>
</body>
</html>
"""


def write_pages(repo_root: Path, out_dir: Path) -> None:
    release = "v" + read_version(repo_root)

    def write(path: str, title: str, content: str) -> None:
        prefix = "../" if path.startswith("tutorials/") else ""
        header = PAGE_HEADER.substitute(
            title=escape(title),
            path=path if prefix else "",
            prefix=prefix,
            home=prefix + "index.html" if prefix else "",
            release=escape(release),
            mathjax=MATHJAX if prefix else "",
        )
        (out_dir / path).write_text(header + content + PAGE_FOOTER, encoding="utf-8")

    write(
        "index.html",
        "ExciView — Exciton & DTO Analysis",
        LANDING_PAGE.replace("@RELEASE@", escape(release)),
    )
    (out_dir / "tutorials").mkdir(exist_ok=True)
    for name in TUTORIALS:
        source = (repo_root / "docs" / "tutorials" / f"{name}.md").read_text(encoding="utf-8")
        title = source.splitlines()[0].removeprefix("# ")
        article, toc = render_tutorial_with_toc(source)
        sidebar = (
            '<aside class="tutorial-toc"><details open><summary>On this page</summary>'
            f'{toc}</details></aside>'
        ) if toc else ""
        other = "average-density" if name == "dto" else "dto"
        label = "Average density" if other == "average-density" else "Real-time DTOs"
        write(
            f"tutorials/{name}.html",
            f"{title} — ExciView",
            f'<div class="tutorial-layout">{sidebar}<main class="tutorial-prose">{article}'
            '<nav class="tutorial-nav" aria-label="Tutorial navigation">'
            '<a href="../index.html">&larr; Showcase</a>'
            f'<a href="{other}.html">{label} &rarr;</a></nav></main></div>',
        )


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
    for asset_name in (
        "exciview-emblem.svg",
        "wordmark-light.svg",
        "wordmark-dark.svg",
        "workflow-light.svg",
        "workflow-dark.svg",
        *(f"{stem}-{theme}.svg" for stem in TUTORIAL_DIAGRAMS for theme in ("light", "dark")),
        *(f"{stem}-{theme}.webp" for stem in TUTORIAL_PLOTS if stem.startswith("dto-")
          for theme in ("light", "dark")),
    ):
        shutil.copyfile(
            repo_root / "docs" / "assets" / asset_name,
            assets_v2 / asset_name,
        )

    for theme_name in ("dark", "light"):
        render_hero(
            theme_name=theme_name,
            slice_grid=(xs, ys, rho_slice),
            geom=geom,
            half_extent=half_extent,
            out_path=assets_v2 / f"lif-conditional-hero-{theme_name}.png",
        )

    with np.load(repo_root / "examples/average_density/expected/average-density.npz") as mgo:
        for name, theme in _themes().items():
            with plt.rc_context({
                "font.size": 12, "axes.titlesize": 13, "axes.titleweight": "bold",
                "figure.facecolor": theme["bg"], "axes.facecolor": theme["bg"],
                "text.color": theme["label"], "axes.labelcolor": theme["label"],
                "axes.edgecolor": theme["tick"], "grid.color": theme["frame"],
                "xtick.color": theme["tick"], "ytick.color": theme["tick"],
            }):
                render_mgo(mgo, theme["cmap"], assets_v2 / f"avg-density-mgo-{name}.png")

    write_pages(repo_root, out_dir)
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
