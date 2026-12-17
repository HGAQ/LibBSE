"""Scalar ABACUS LCAO LR-TDDFT and internal BSE response files."""

import json
import math
import re
from copy import copy
from dataclasses import dataclass, replace
from hashlib import sha256
from pathlib import Path
from typing import Optional

import numpy as np

from .._constants import RYDBERG_TO_EV
from ..data import ExcitonState, KPoint
from ..results import sha256_file
from .abacus import read_stru_out
from .abacus_binding import _ks_blocks, read_band_out, validate_energy_qp_strict, validate_ks_nao_identity
from .libbse import ASCII_NORM_ATOL, _check_state_index, _relative_provenance

_NUMBER = r"[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[Ee][+-]?[0-9]+)?"
_REAL = re.compile(_NUMBER)
_PAIR = re.compile(rf"\(({_NUMBER}),({_NUMBER})\)")
_ABACUS_EV = 13.605698


@dataclass(frozen=True)
class AbacusLRMetadata:
    directory: Path
    source_kind: str
    spin: str
    mode: str
    step: Optional[int]
    energies_ry: np.ndarray
    energies_ev: np.ndarray
    oscillator_strengths: Optional[np.ndarray]
    optical_energies: Optional[np.ndarray]
    dipoles: Optional[np.ndarray]
    k_points: tuple
    k_grid: tuple
    nv: int
    nc: int
    v_start: int
    c_start: int
    nbands: int
    nao: int
    gamma_only: bool
    gauge: str
    layout: tuple
    layout_source: str
    input_paths: tuple
    shards: tuple
    ks_dir: Optional[Path] = None
    ks_hash: Optional[str] = None
    min_overlap: Optional[float] = None

    @property
    def bse_channel(self):
        return self.spin

    @property
    def nk(self):
        return len(self.k_points)

    @property
    def nstates(self):
        return len(self.energies_ry)

    def state_row(self, state_idx):
        _check_state_index(state_idx, self.nstates)
        return int(state_idx)

    def to_run_summary(self):
        result = dict(producer=self.source_kind, k_grid=list(self.k_grid), bse_channel=self.spin,
                      tda=self.mode == "tda", step=self.step, wavefunction_gauge=self.gauge,
                      layout=dict(zip(("nprows", "npcols", "nb"), self.layout)),
                      layout_source=self.layout_source, nstates=self.nstates,
                      optics="unavailable" if self.oscillator_strengths is None else "trans_analysis")
        if self.ks_hash:
            result["ks_sha256"] = self.ks_hash
        if self.min_overlap is not None:
            result.update(original_gauge="first_k", phase_method="euclidean_k_dagger_k0",
                          min_overlap=self.min_overlap)
        return result


def _array(values):
    data = np.asarray(values)
    if not np.isfinite(data).all():
        raise ValueError("Nonfinite ABACUS response data.")
    data.setflags(write=False)
    return data


def _scalar(word, pair=False):
    match = (_PAIR if pair else _REAL).fullmatch(word)
    if not match:
        raise ValueError(f"Malformed ABACUS scalar {word!r}.")
    return complex(*map(float, match.groups())) if pair else float(word)


def _settings(path):
    settings = {}
    for line in path.read_text().splitlines():
        fields = line.partition("#")[0].split()
        if len(fields) > 1:
            key, value = fields[0].lower(), " ".join(fields[1:])
            if settings.setdefault(key, value) != value:
                raise ValueError(f"Conflicting INPUT.info setting {key}.")
    required = {"esolver_type", "lr_solver", "out_wfc_lr", "xc_kernel", "nspin",
                "gamma_only", "nbands", "nelec", "nocc", "nvirt", "lr_nstates"}
    if required - settings.keys():
        raise ValueError(f"Missing INPUT.info settings: {sorted(required - settings.keys())}")
    solvers = ("elpa",) if settings["xc_kernel"] == "bse" else ("dav", "dav_subspace", "cg", "lapack")
    if (settings["esolver_type"] not in ("lr", "ks-lr") or settings["out_wfc_lr"] != "1"
            or settings["lr_solver"] not in solvers
            or settings.get("basis_type", "lcao") != "lcao"
            or settings.get("bse_continue", "0") != "0"):
        raise ValueError("Require an original ABACUS LR solve with out_wfc_lr 1.")
    if (settings["nspin"] != "1" or settings["gamma_only"] not in ("0", "1")
            or any(settings.get(key, "0") != "0" for key in
                   ("lspinorb", "noncolin", "lr_unrestricted", "bse_use_fine_kgrid"))
            or any(settings.get(key, "1") != "1" for key in ("kpar", "bndpar"))):
        raise ValueError("Require scalar nspin=1, single-pool LR without SOC, open shell or fine grid.")
    return settings


def _logged(log, key, default=None):
    values = set(re.findall(rf"(?im)^[ \t]*{re.escape(key)}[ \t]*[:=][ \t]*(\S+)", log))
    if not values and default is not None:
        return default
    if len(values) != 1:
        raise ValueError(f"Missing or inconsistent {key} in ABACUS log.")
    return values.pop()


def _dimensions(log, settings, nk):
    h = int(_logged(log, "full occupied bands in largest spin channel"))
    nb = int(_logged(log, "number of KS bands"))
    nao = int(_logged(log, "number of Atom orbitals (LCAO-basis size)"))
    count = float(settings["nelec"])
    ne = float(_logged(log, "Autoset the number of electrons", count))
    if not np.isfinite([ne, count]).all() or ne <= 0 or count < 0 or (count and abs(count-ne) > 1e-8):
        raise ValueError("Unresolved or inconsistent electron count.")
    population = ne/2
    if abs(population-round(population)) < 1e-8:
        population = round(population)
    if (math.ceil(population) != h or not 0 < h < nb <= nao or int(settings["nbands"]) not in (0, nb)
            or int(_logged(log, "nspin", 1)) != 1 or int(_logged(log, "nkstot", nk)) != nk
            or int(_logged(log, "gamma_only", settings["gamma_only"])) != int(settings["gamma_only"])):
        raise ValueError("Inconsistent LR dimensions, spin or mesh.")

    def window(key, limit):
        n = int(settings[key])
        return limit if n <= 0 else min(n, limit)

    nv, nc = window("nocc", h), window("nvirt", nb-h)
    ns = int(settings["lr_nstates"])
    if ns <= 0:
        ns = nk*nv*nc
    expected = {"shared core bands omitted from LR window": h-nv, "number of occupied bands": nv,
                "number of virtual bands": nc, "number of excited states to be solved": ns}
    if (ns > nk*nv*nc or int(_logged(log, "number of KS bands in LR window", nv+nc)) != nv+nc
            or any(int(_logged(log, key)) != n for key, n in expected.items())):
        raise ValueError("Inconsistent LR band window or state count.")
    return h, nb, nao, nv, nc, ns


def _mesh(root, mesh, gamma, inputs):
    tables = []
    for name in ("KPT.info", "kpts_coarse.dat"):
        path = root/name
        if not path.is_file():
            continue
        inputs.append(path)
        lines = path.read_text().splitlines()
        coarse = name == "kpts_coarse.dat"
        if coarse:
            nk = int(_logged(lines[0] if lines else "", "kpts_coarse"))
            records = lines[1:]
        else:
            nk = int(_logged("\n".join(lines), "nkstot now"))
            headers = [i for i, line in enumerate(lines) if line.split() ==
                       "KPOINTS DIRECT_X DIRECT_Y DIRECT_Z WEIGHT".split()]
            if len(headers) != 1:
                raise ValueError("Missing or ambiguous KPT.info table.")
            records = lines[headers[0]+1:]
        rows = []
        for line in records:
            if not line.strip():
                continue
            fields = line.replace("|", " ").split()
            if len(fields) != (8 if coarse else 5) or int(fields[0]) != len(rows)+int(not coarse):
                raise ValueError(f"Invalid k order or record in {name}.")
            rows.append([_scalar(w) for w in fields[1:]])
        if nk <= 0 or len(rows) != nk:
            raise ValueError(f"Invalid k count in {name}.")
        table = _array(rows)
        weights = table[:, -1]
        if np.ptp(weights) or abs(weights[0] - (1 if coarse else 1/nk)) > 5.01e-5:
            raise ValueError("Expected uniform ABACUS k weights.")
        tables.append((table[:, -4:-1], 5.01e-7 if coarse else 5.01e-9))
    if not tables:
        raise ValueError("Missing KPT.info or kpts_coarse.dat.")
    points = tables[0][0]
    if mesh is None:
        mesh = tuple(len(np.unique(axis % 1)) for axis in points.T)
    if (len(mesh) != 3 or any(type(n) is not int or n < 1 for n in mesh)
            or math.prod(mesh) != len(points) or (gamma and len(points) != 1)):
        raise ValueError("Expected complete Gamma-centered mesh.")
    slots = np.rint(points*mesh).astype(int)
    if len(np.unique(slots % mesh, axis=0)) != len(points):
        raise ValueError("Duplicate k points.")
    snapped = slots / mesh
    for coords, tolerance in tables:
        if coords.shape != snapped.shape or np.max(abs(coords-snapped-np.rint(coords-snapped))) > tolerance:
            raise ValueError("Shifted or inconsistent k points.")
    return tuple(mesh), tuple(KPoint(i, tuple(row), 1/len(points)) for i, row in enumerate(snapped))


def _files(root, settings, bse, spin, mode, step):
    spins = settings.get("bse_spin_types" if bse else "lr_target_spin", "").split()
    method = settings.get("bse_tda") if bse else "tda"
    modes = ["tda", "full"] if method == "both" else [method]
    if (not spins or len(spins) != len(set(spins)) or not set(spins) <= {"singlet", "triplet"}
            or not set(modes) <= {"tda", "full"}
            or (bse and settings["esolver_type"] != "lr")):
        raise ValueError("Unsupported spin or solver family.")
    energies = {}
    amplitudes = set(root.glob("Excitation_Amplitude_*.dat"))
    groups = {}
    for path in root.glob("Excitation_Energy_*.dat"):
        m = re.fullmatch(r"Excitation_Energy_(full_)?(singlet|triplet)(?:_step(0|[1-9]\d*))?\.dat", path.name)
        if not m or m[2] not in spins or ("full" if m[1] else "tda") not in modes:
            raise ValueError(f"Conflicting ABACUS energy family: {path.name}")
        key = (m[2], "full" if m[1] else "tda", int(m[3]) if m[3] else None)
        energies[key] = path
        suffix = m[2] + (f"_step{m[3]}" if m[3] else "")
        groups[key] = []
        for prefix in (("full_X_", "full_Y_") if m[1] else ("",)):
            stem = "Excitation_Amplitude_" + prefix + suffix + "_"
            files = list(root.glob(stem + "[0-9]*.dat"))
            expected = tuple(root/f"{stem}{i+1}.dat" for i in range(len(files)))
            if not files or set(files) != set(expected):
                raise ValueError(f"Missing or duplicate rank in {stem}")
            amplitudes.difference_update(files)
            groups[key].append(expected)
    families = {(channel, method) for channel in spins for method in modes}
    if (amplitudes or {(s, m) for s, m, _ in energies} != families
            or len({step is None for _, _, step in energies}) > 1
            or len({len(g) for entry in groups.values() for g in entry}) != 1):
        raise ValueError("Missing energies, orphan amplitudes or inconsistent rank sets.")
    if step is not None and (type(step) is not int or step < 0):
        raise ValueError("Expected a nonnegative LR step.")
    matches = [key for key in energies if all(x is None or x == y for x, y in zip((spin, mode, step), key))]
    if len(matches) != 1 or (len(modes) > 1 and mode is None) or (len(spins) > 1 and spin is None):
        raise ValueError(f"Select spin, mode and step from {list(energies)}.")
    key, = matches
    return key, energies[key], tuple(groups[key])


def _layout(settings, log, size, layout, inputs):
    def unique(pairs):
        if len(pairs) != len(dict(pairs)):
            raise ValueError("Duplicate layout key.")
        return dict(pairs)

    if isinstance(layout, (str, Path)):
        path = Path(layout).expanduser().resolve()
        inputs.append(path)
        layout = json.loads(path.read_text(), object_pairs_hook=unique)
        if layout is None:
            raise ValueError("Expected an LR layout object.")
    standalone = settings["esolver_type"] == "lr"
    nb = int(settings.get("nb2d", 0))
    rank_count = _logged(log, "DSIZE", "")
    if (rank_count and int(rank_count) != size) or nb < 0 or int(_logged(log, "GSIZE", 1)) != 1:
        raise ValueError("ABACUS rank count or block size mismatch.")
    rows = max(i for i in range(1, math.isqrt(size)+1) if size % i == 0)
    default = (rows, size//rows, 1)
    if layout is None:
        if not standalone or settings.get("kpar") != "1" or (size > 1 and not rank_count):
            raise ValueError("Require explicit --lr-layout for an inherited or unknown process grid.")
        return default, "standalone_world"
    keys = ("nprows", "npcols", "nb")
    if (not isinstance(layout, dict) or set(layout) != set(keys)
            or any(type(n) is not int or n <= 0 for n in layout.values())):
        raise ValueError("Require positive integer nprows, npcols and nb in LR layout.")
    grid = tuple(layout[k] for k in keys)
    if (grid[0]*grid[1] != size or (standalone and grid != default)
            or (not standalone and nb and grid[2] != nb)):
        raise ValueError("LR layout disagrees with producer or rank count.")
    return grid, "explicit_world"


def _rounding(x, digits):
    # defaultfloat suppresses trailing zeros. Use the writer's significant digits.
    order = np.floor(np.log10(np.where(x == 0, 1, abs(x))))
    return np.where(x == 0, 0., .5*10.**(order+1-digits))


def _optics(path, energies, bse, inputs):
    if not path.is_file():
        return None, None, None
    inputs.append(path)
    rows = []
    with path.open() as stream:
        for line in stream:
            if "State" in line and "Excitation Energy" in line:
                break
        for line in stream:
            if not line.strip() or set(line.strip()) == {"-"}:
                if rows:
                    break
                continue
            words = line.split()
            if len(words) != 7 or int(words[0]) != len(rows):
                raise ValueError("Invalid trans_analysis state table.")
            rows.append(words[1:])
    if len(rows) != len(energies):
        raise ValueError("Incomplete trans_analysis state table.")
    printed = _array([[_scalar(w) for w in row[:2]] for row in rows])
    dipoles = _array([[_scalar(w, w.startswith("(")) for w in row[2:5]] for row in rows])
    strengths = _array([_scalar(row[5]) for row in rows])
    expected = energies[:, None] * [1, _ABACUS_EV]
    tolerance = (_rounding(printed, 6 if bse else 17)
                 + _rounding(energies, 9 if bse else 17)[:, None]*[1, _ABACUS_EV])
    if np.any(abs(printed-expected) > tolerance + 4*np.spacing(abs(expected))):
        raise ValueError("Unstepped trans_analysis energies do not match the selected solve/step.")
    return strengths, printed, dipoles


def _check_qp(meta, band, qp):
    points = np.array([p.fractional_coordinates for p in meta.k_points])
    with qp.open() as stream:
        first = next((int(w[0]) for w in map(str.split, stream) if w and w[0].isdigit()), 0)
    validate_energy_qp_strict(qp, band, points, nocc=meta.nv, nvirt=meta.nc, ncore=first-1)


def _check_logged_geometry(log, structure):
    """Compare the printed initial cell to v0 exports, allowing wrapped atoms."""
    lines = log.splitlines()
    cells = [i for i, line in enumerate(lines) if line.strip().startswith("Lattice vectors:")]
    atoms = [i for i, line in enumerate(lines) if line.strip() == "DIRECT COORDINATES"]
    if not cells and not atoms:
        return
    if not cells or not atoms:
        raise ValueError("Incomplete LR geometry in solve log.")
    lat0 = float(_logged(log, "Lattice constant (Bohr)"))
    cell = _array([list(map(float, line.split())) for line in lines[cells[0]+1:cells[0]+4]])
    start = atoms[0]+2
    frac = _array([list(map(float, line.split()[1:4])) for line in lines[start:start+len(structure.types)]])
    # Both the lattice scale and vectors are printed to six significant digits.
    if (cell.shape != (3, 3) or frac.shape != structure.positions.shape or not lat0 > 0
            or not np.allclose(lat0*cell, structure.cell, atol=1e-8, rtol=1.1e-5)):
        raise ValueError("LR cell differs from the supplied structure.")
    delta = frac - structure.positions @ np.linalg.inv(structure.cell)
    if np.max(abs(delta-np.rint(delta))) > 1e-7:
        raise ValueError("LR positions differ from the supplied structure.")


def _bind_ks(meta, directory):
    directory = Path(directory).expanduser().resolve()
    band, stru, ks = (directory/name for name in ("band_out", "stru_out", "KS_eigenvector_0.txt"))
    if set(directory.glob("KS_eigenvector*")) != {ks}:
        raise ValueError("Require one scalar KS_eigenvector_0.txt.")
    bands = read_band_out(band)
    s = read_stru_out(stru)
    points = np.array([p.fractional_coordinates for p in meta.k_points])
    if (bands.h+1 != meta.c_start or bands.energies.shape != (meta.nk, meta.nbands)
            or bands.nao != meta.nao or s.mesh != meta.k_grid
            or not np.allclose(points-s.kpoints, np.rint(points-s.kpoints), atol=1e-8, rtol=0)):
        raise ValueError("KS bands, basis or ordered mesh differ from LR.")
    paths = [band, stru, ks]
    root = meta.directory
    settings = _settings(root/"INPUT.info")
    if meta.step is None:
        log, = (p for p in meta.input_paths if p.parent == root and p.name.startswith("running_"))
        _check_logged_geometry(log.read_text(), s)
    qp = directory/"energy_qp"
    if meta.source_kind == "abacus_bse":
        # Require either the original solver inputs or the archived job's checksums.
        original = root.parent/settings.get("rpa_outdir", "librpa.d")
        manifest = root.parent/"inputs.sha256"
        hashes = {}
        if manifest.is_file():
            paths.append(manifest)
            for line in manifest.read_text().splitlines():
                digest, name = line.split(maxsplit=1)
                if hashes.setdefault(root.parent/name, digest) != digest:
                    raise ValueError("Conflicting ABACUS input checksums.")
        for path, name in zip((band, stru, ks), ("band_out.txt", "stru_out.txt", "KS_eigenvector.txt")):
            source = original/name
            digest = sha256_file(path)
            if source.is_file():
                paths.append(source)
                if sha256_file(source) != digest:
                    raise ValueError(f"Original BSE input differs from {path}.")
            elif source not in hashes:
                raise ValueError(f"Missing original BSE input or checksum for {source}.")
            if hashes.get(source, digest) != digest:
                raise ValueError(f"BSE input checksum mismatch for {path}.")
        if qp.is_file() and original/"energy_qp.txt" in hashes:
            if sha256_file(qp) != hashes[original/"energy_qp.txt"]:
                raise ValueError("Archived QP checksum mismatch.")
    else:
        restart = root.parent/settings.get("read_file_dir", root.name)
        if settings["esolver_type"] == "ks-lr":
            restart = root
        if meta.step is not None:
            # Unlabelled restarts can belong to a different ionic geometry.
            restart = restart/f"step{meta.step}"
            if not (restart/"stru_out").is_file() or sha256_file(restart/"stru_out") != sha256_file(stru):
                raise ValueError("Stepped LR fields require a matching step-specific restart and stru_out.")
            paths.append(restart/"stru_out")
        validate_ks_nao_identity(ks, restart, band)
        paths.extend(sorted(restart.glob("wfk*_nao.dat")))
    if meta.source_kind == "abacus_bse" and qp.is_file() and qp not in meta.input_paths:
        _check_qp(meta, band, qp)
        paths.append(qp)
    # Keep the representative used by the native orbital provider for interpolation.
    records = tuple(KPoint(i, tuple(row), 1/meta.nk) for i, row in enumerate(s.kpoints))
    return replace(meta, ks_dir=directory, ks_hash=sha256_file(ks), k_points=records,
                   input_paths=tuple(dict.fromkeys((*meta.input_paths, *paths))))


def read_abacus_lr_metadata(out_dir, *, spin=None, mode=None, step=None, layout=None,
                            mesh=None, ks_dir=None) -> AbacusLRMetadata:
    """Discover one solve and verify its dimensions without reading response vectors."""
    root = Path(out_dir).expanduser().resolve()
    logs = list(root.glob("running_*.log"))
    if (not re.fullmatch(r"OUT\..+", root.name) or not (root/"INPUT.info").is_file()
            or (root/"libbse.in").exists() or len(logs) != 1):
        raise ValueError("Require one original ABACUS OUT.* with INPUT.info and one running_*.log.")
    settings = _settings(root/"INPUT.info")
    bse = settings["xc_kernel"] == "bse"
    log = logs[0].read_text()
    solver = "lr_lcao" if settings["esolver_type"] == "lr" else "ksdft_lr_lcao"
    logged_solvers = set(re.findall(r"#ENERGY SOLVER#\s+(\S+)", log))
    if (len(re.findall(r"(?m)^\s*Finish\s+Time\s*:", log)) != 1
            or ("calculation" in settings and logs[0].stem != "running_" + settings["calculation"])
            or (logged_solvers and logged_solvers != {solver})
            or ("ESolver_BSE" in log and not bse)):
        raise ValueError("Incomplete or mismatched ABACUS solve log.")
    key, energy, shards = _files(root, settings, bse, spin, mode, step)
    spin, mode, step = key
    written = re.findall(r"Write (LR|BSE) excitation energies to (\S+)", log)
    if written and ("BSE" if bse else "LR", energy.name) not in {(kind, Path(p).name) for kind, p in written}:
        raise ValueError("Selected energy file is absent from the ABACUS solve log.")
    inputs = [root/"INPUT.info", logs[0], energy, *(path for group in shards for path in group)]
    grid, origin = _layout(settings, log, len(shards[0]), layout, inputs)
    gamma = settings["gamma_only"] == "1"
    if not gamma and mesh is None and settings.get("symmetry", "-1") != "-1":
        raise ValueError("Supply the full --kmesh when symmetry reduction was enabled.")
    mesh, points = _mesh(root, mesh, gamma, inputs)
    h, nb, nao, nv, nc, ns = _dimensions(log, settings, len(points))
    lines = log.splitlines()
    for i, line in enumerate(lines):
        if line.split() != "KPOINTS DIRECT_X DIRECT_Y DIRECT_Z WEIGHT".split():
            continue
        for point in points:
            row = i+1+point.index
            words = lines[row].split() if row < len(lines) else []
            if len(words) != 5 or int(words[0]) != point.index+1:
                raise ValueError("Incomplete LR log k table.")
            diff = _array(list(map(float, words[1:4]))) - point.fractional_coordinates
            if np.max(abs(diff-np.rint(diff))) > 5.01e-9:
                raise ValueError("Ordered k mesh disagrees with LR log.")
    energies = _array([_scalar(w) for w in energy.read_text().split()])
    if len(energies) != ns:
        raise ValueError("Wrong number of excitation energies.")
    optics = _optics(root/f"trans_analysis_{spin}_{mode}.dat", energies, bse, inputs)
    meta = AbacusLRMetadata(
        directory=root, source_kind="abacus_bse" if bse else "abacus_lr", spin=spin, mode=mode, step=step,
        energies_ry=energies, energies_ev=_array(energies*RYDBERG_TO_EV), oscillator_strengths=optics[0],
        optical_energies=optics[1], dipoles=optics[2], k_points=points, k_grid=mesh,
        nv=nv, nc=nc, v_start=h-nv+1, c_start=h+1, nbands=nb, nao=nao, gamma_only=gamma,
        gauge="first_k" if bse else "native", layout=grid, layout_source=origin,
        input_paths=tuple(inputs), shards=shards,
    )
    if bse:
        original = root.parent/settings.get("rpa_outdir", "librpa.d")
        for band, qp in ((original/"band_out.txt", original/"energy_qp.txt"), (root/"band_out", root/"energy_qp")):
            if band.is_file():
                bands = read_band_out(band)
                if bands.h != h or bands.energies.shape != (meta.nk, nb) or bands.nao != nao:
                    raise ValueError("Original band_out differs from the LR window or basis.")
                inputs.append(band)
                if qp.is_file():
                    _check_qp(meta, band, qp)
                    inputs.append(qp)
            elif qp.is_file():
                raise ValueError("Missing band_out for BSE QP validation.")
        meta = replace(meta, input_paths=tuple(inputs))
    return meta if ks_dir is None else _bind_ks(meta, ks_dir)


def _assemble(meta, files, selection, provenance):
    rows, cols, nb = meta.layout
    covered = np.zeros((meta.nv, meta.nc), bool)
    result = np.empty((len(selection), meta.nk, meta.nv, meta.nc), float if meta.gamma_only else complex)
    norms = np.zeros(meta.nstates)
    for rank, path in enumerate(files):
        a, b = divmod(rank, cols)
        c = np.flatnonzero(np.arange(meta.nc)//nb % rows == a)
        v = np.flatnonzero(np.arange(meta.nv)//nb % cols == b)
        if covered[np.ix_(v, c)].any():
            raise ValueError("Overlapping LR process tiles.")
        covered[np.ix_(v, c)] = True
        digest = sha256()
        with path.open("rb") as stream:
            for i in range(meta.nstates):
                line = stream.readline()
                digest.update(line)
                words = line.decode("ascii").split()
                if not line or len(words) != meta.nk*len(v)*len(c):
                    raise ValueError(f"Wrong local width or missing state {i} in {path}.")
                data = _array([_scalar(w, not meta.gamma_only) for w in words])
                norms[i] += np.vdot(data, data).real
                if i in selection:
                    x = result[selection[i]]
                    x[:, v[:, None], c[None, :]] = data.reshape(meta.nk, len(v), len(c))
            for line in stream:
                digest.update(line)
                if line.strip():
                    raise ValueError(f"Extra LR amplitude states in {path}.")
        provenance[path.name] = digest.hexdigest()
    if not covered.all():
        raise ValueError("Incomplete LR process tiles.")
    return result, norms


def read_abacus_lr_states(out_dir, states, **options):
    """Scan all shards once, keeping only selected rows in the producer gauge."""
    meta = read_abacus_lr_metadata(out_dir, **options)
    indices = tuple(meta.state_row(i) for i in states)
    selection = {i: j for j, i in enumerate(indices)}
    if not indices or len(selection) != len(indices):
        raise ValueError("Require distinct nonempty LR state indices.")
    shards = {p for group in meta.shards for p in group}
    provenance = _relative_provenance((p for p in meta.input_paths if p not in shards), meta.directory)
    x, norms = _assemble(meta, meta.shards[0], selection, provenance)
    y = None
    if meta.mode == "full":
        y, ynorms = _assemble(meta, meta.shards[1], selection, provenance)
        norms -= ynorms
    if not np.all(abs(norms-1) <= ASCII_NORM_ATOL):
        raise ValueError("Invalid ABACUS LR signed normalization.")
    result = []
    for i, j in selection.items():
        state = ExcitonState(i, meta.nk, meta.nv, meta.nc, meta.k_grid, meta.k_points)
        state.run_metadata = meta
        state.v_start, state.c_start = meta.v_start, meta.c_start
        state.bse_approximation = meta.mode
        state.wavefunction_gauge = meta.gauge
        state.amplitude_convention = "pv_pc_conj"
        state.energy_ry = float(meta.energies_ry[i])
        state.norm_atol, state.norm_rtol = ASCII_NORM_ATOL, 0.
        state.input_paths, state.provenance = meta.input_paths, provenance.copy()
        state.coefficients = x[j]
        if y is None:
            state.weights = abs(x[j])**2
        else:
            state.coefficients_y = y[j]
        result.append(state)
    return tuple(result)


def read_abacus_lr(out_dir, state_idx, *, spin=None, mode=None, step=None, layout=None,
                   mesh=None, ks_dir=None) -> ExcitonState:
    """Read one zero-based state. Supplying KS evidence does not change gauge."""
    return read_abacus_lr_states(out_dir, [state_idx], spin=spin, mode=mode, step=step,
                                 layout=layout, mesh=mesh, ks_dir=ks_dir)[0]


def convert_first_k_to_native(state, ks_coefficients):
    """Return a new TDA state using native (k, AO, band) coefficients or a v0 KS path."""
    return _native_states((state,), ks_coefficients)[0]


def _native_states(states, ks_coefficients):
    """Share the verified KS rotation across a selection from a single read."""
    state = states[0]
    state.require_tda()
    meta = state.run_metadata
    if (not isinstance(meta, AbacusLRMetadata) or meta.gauge != "first_k"
            or state.wavefunction_gauge != "first_k"):
        raise ValueError("Require raw first_k internal BSE amplitudes.")
    if isinstance(ks_coefficients, (str, Path)):
        path = Path(ks_coefficients).expanduser().resolve()
        directory = path if path.is_dir() else path.parent
        if not path.is_dir() and path.name != "KS_eigenvector_0.txt":
            raise ValueError("Expected the native KS_eigenvector_0.txt.")
        if meta.ks_dir is None:
            meta = _bind_ks(meta, directory)
        ks = directory/"KS_eigenvector_0.txt"
        if meta.ks_dir != directory or sha256_file(ks) != meta.ks_hash:
            raise ValueError("KS source changed after LR binding.")
        coefficients = np.stack(list(_ks_blocks(ks, read_band_out(directory/"band_out"))))
    else:
        coefficients = np.asarray(ks_coefficients, dtype=complex)
        if meta.ks_dir is not None:
            ref = _ks_blocks(meta.ks_dir/"KS_eigenvector_0.txt", read_band_out(meta.ks_dir/"band_out"))
            if not np.array_equal(coefficients, np.stack(list(ref))):
                raise ValueError("Coefficients differ from bound KS source.")
        else:
            meta = replace(meta, ks_hash=sha256(coefficients.tobytes()).hexdigest())
    if coefficients.shape != (meta.nk, meta.nao, meta.nbands) or not np.isfinite(coefficients).all():
        raise ValueError("Invalid LR KS coefficient dimensions or values.")
    active = coefficients[:, :, meta.v_start-1:meta.c_start-1+meta.nc]
    z = np.einsum("kan,an->kn", active.conj(), active[0])
    overlap = abs(z)
    scale = np.linalg.norm(active, axis=1)
    if (not np.isfinite(overlap).all() or overlap.min() <= 1e-10
            or np.any(overlap <= 1e-10*scale*scale[0])):
        raise ValueError("Ill-conditioned first_k overlap.")
    phase = z / overlap
    phase[0] = 1
    bound = replace(meta, gauge="native", min_overlap=float(overlap.min()))
    extra = set(meta.input_paths) - set(state.input_paths)
    hashes = _relative_provenance(extra, meta.directory)
    rotation = phase[:, :meta.nv, None].conj() * phase[:, None, meta.nv:]
    result = []
    for raw in states:
        native = copy(raw)
        native.coefficients = raw.coefficients * rotation
        native.weights = abs(native.coefficients)**2
        native.wavefunction_gauge = "native"
        native.run_metadata = bound
        native.k_points = bound.k_points
        native.input_paths = bound.input_paths
        native.provenance = {**raw.provenance, **hashes}
        result.append(native)
    return tuple(result)
