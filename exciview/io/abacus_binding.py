"""Fail-closed checks for the scalar ABACUS → LibRPA v0 → LibBSE route."""

import json
import math
import re
import shutil
import struct
import tempfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ..results import sha256_file
from .abacus import read_stru_out
from .libbse import LibBSERunMetadata, _CHANNELS, _energy_qp_path, _parse_string_list, _read_parameters


def _finite(words, count):
    values = np.asarray(words, float)
    if values.shape != (count,) or not np.isfinite(values).all():
        raise ValueError(f"Expected {count} finite numbers.")
    return values


def _end(stream):
    if stream.read().strip():
        raise ValueError(f"Unexpected trailing records in {stream.name}")


@dataclass(frozen=True)
class Bands:
    occupations: np.ndarray
    energies: np.ndarray  # Ha
    energies_ev: np.ndarray
    nao: int
    h: int


def read_band_out(path):
    """Require the doubly occupied, common insulating edge of a scalar export."""
    with Path(path).open() as stream:
        nk, spin, nb, nao = (int(stream.readline()) for _ in range(4))
        if spin != 1 or nk < 1 or not 0 < nb <= nao or nk*nb > Path(path).stat().st_size:
            raise ValueError("Invalid scalar band_out dimensions.")
        _finite(stream.readline().split(), 1)
        occ, energies, energies_ev = np.empty((3, nk, nb))
        for k in range(nk):
            if list(map(int, stream.readline().split())) != [k+1, 1]:
                raise ValueError("Unexpected band_out k/spin order.")
            for b in range(nb):
                row = stream.readline().split()
                if len(row) != 4 or int(row[0]) != b+1:
                    raise ValueError("Invalid band_out state order.")
                occ[k, b], energies[k, b], energies_ev[k, b] = _finite(row[1:], 3)
        _end(stream)
    h = int(np.sum(occ[0] > 1))
    if (not 0 < h < nb or not np.allclose(occ, 2*(np.arange(nb) < h), atol=1e-6, rtol=0)
            or energies[:, :h].max() >= energies[:, h:].min()):
        raise ValueError("Expected a common insulating band_out edge.")
    return Bands(occ, energies, energies_ev, nao, h)


@dataclass(frozen=True)
class Restart:
    k: int
    kvec_c: np.ndarray
    energies_ry: np.ndarray
    weights: np.ndarray
    coefficients: np.ndarray  # AO × band


def _check_coefficient_budget(nk, nao, nb):
    if nk*nao*nb*16 > 128 << 20:
        raise ValueError("KS coefficient set exceeds memory budget.")


def read_abacus_nao_binary(path, *, nk=None):
    path = Path(path)
    with path.open("rb") as stream:
        header = stream.read(36)
        if len(header) < 36:
            raise ValueError("Truncated NAO header.")
        k, *xyz, nb, nao = struct.unpack("<i3dii", header)
        if nk is not None:
            _check_coefficient_budget(nk, nao, nb)
        if k < 1 or not 0 < nb <= nao or path.stat().st_size != 36 + nb*(20 + 16*nao):
            raise ValueError(f"Invalid NAO dimensions or byte count in {path}")
        data = stream.read()
    dtype = np.dtype([("band", "<i4"), ("energy", "<f8"), ("weight", "<f8"),
                      ("C", "<c16", (nao,))])
    rows = np.frombuffer(data, dtype=dtype)
    if (not np.array_equal(rows["band"], np.arange(1, nb+1))
            or not all(np.isfinite(rows[name]).all() for name in ("energy", "weight", "C"))):
        raise ValueError(f"Invalid band ID or nonfinite NAO data in {path}")
    return Restart(k, _finite(xyz, 3), rows["energy"], rows["weight"], rows["C"].T)


def _restarts(directory, nk):
    paths = [Path(directory) / f"wfk{k}_nao.dat" for k in range(1, nk+1)]
    if set(paths) != set(Path(directory).glob("wfk*_nao.dat")):
        raise ValueError("Missing or extra scalar NAO restarts.")
    for k, path in enumerate(paths, 1):
        restart = read_abacus_nao_binary(path)
        if restart.k != k:
            raise ValueError(f"Wrong restart ordinal at k={k}. Require kpar 1.")
        yield restart


def _scalar_settings(text):
    pattern = r"(?im)^\s*(nspin|kpar|lspinorb|noncolin)(?:[ \t]*[:=][ \t]*|[ \t]+)(\S+)"
    for key, value in re.findall(pattern, text):
        allowed = ("1",) if key.lower() in ("nspin", "kpar") else ("0", "false", "f", ".false.")
        if value.lower() not in allowed:
            raise ValueError(f"Unsupported ABACUS setting {key} {value}.")


def _log_table(path, points, settings):
    lines = Path(path).read_text().splitlines()
    text = "\n".join(lines)
    if settings is not None:
        settings_text = Path(settings).read_text()
        if not re.search(r"(?im)^\s*symmetry[ \t]+-1(?:\s|$)", settings_text):
            raise ValueError(f"Require explicit symmetry -1 in {settings}")
        text += "\n" + settings_text
    _scalar_settings(text)
    symmetry = re.findall(r"(?im)^\s*symmetry(?:[ \t]*[:=][ \t]*|[ \t]+)([-+]?\d+)\b", text)
    if set(symmetry) != {"-1"}:
        raise ValueError(f"Require explicit symmetry -1 for {path}")
    tables = []
    for i, line in enumerate(lines):
        if line.split() != "KPOINTS DIRECT_X DIRECT_Y DIRECT_Z WEIGHT".split():
            continue
        rows = []
        for record in lines[i+1:]:
            words = record.split()
            if not words or not words[0].isdecimal():
                break
            if int(words[0]) != len(rows)+1:
                raise ValueError("Invalid direct k table ID.")
            rows.append(_finite(words[1:], 4))
        table = np.array(rows)
        # ABACUS prints weights before and after spin degeneracy normalization.
        if (len(rows) != len(points) or np.ptp(table[:, 3]) != 0
                or min(abs(table[0, 3]-n/len(points)) for n in (1, 2)) > 5.01e-5
                or not np.allclose(table[:, :3], points, rtol=0, atol=1e-8)):
            raise ValueError(f"Inconsistent direct k table or weights in {path}")
        tables.append(table)
    if not tables:
        raise ValueError(f"Missing direct k table in {path}")
    return tables


def validate_k_binding(stru_out, scf_log, get_wf_log, restart_dir, lat0, *,
                       scf_input=None, get_wf_input=None):
    """G0. Compare physical representatives before reducing to FFT slots."""
    s = read_stru_out(stru_out)
    scf = _log_table(scf_log, s.kpoints, scf_input)
    replay = _log_table(get_wf_log, s.kpoints, get_wf_input)
    if not np.array_equal(scf, replay):
        raise ValueError("SCF and get_wf direct tables differ.")
    if not np.isfinite(lat0) or lat0 <= 0:
        raise ValueError("Invalid lat0 in Bohr.")
    errors = []
    for r, point in zip(_restarts(restart_dir, len(s.kpoints)), s.kpoints):
        # kvec_c × 2π/lat0 → Cartesian, then multiply by Aᵀ/(2π).
        errors.append(float(np.max(abs(r.kvec_c @ s.cell.T / lat0 - point))))
        if not errors[-1] <= 1e-8:
            raise ValueError(f"Restart k mismatch at ordinal {r.k}.")
    return dict(max_fractional_error=max(errors), worst_k=int(np.argmax(errors))+1)


def _ks_records(path, nao, nb):
    """Read one AO-major block at a time, including the physical k ordinal."""
    if nao*nb > Path(path).stat().st_size:
        raise ValueError("KS dimensions exceed file size.")
    with Path(path).open() as stream:
        while header := stream.readline():
            if not header.strip():
                _end(stream)
                break
            k = int(header)
            pairs = np.empty((nao*nb, 2))
            for start in range(0, len(pairs), 4096):
                block = pairs[start:start+4096]
                rows = np.asarray([stream.readline().split() for _ in block], float)
                if rows.shape != block.shape or not np.isfinite(rows).all():
                    raise ValueError("Invalid KS block.")
                block[:] = rows
            yield k, pairs.view(complex).reshape(nao, nb)


def _ks_blocks(path, bands):
    """Require a single file in solver order, including the final EOF check."""
    nk, nb = bands.energies.shape
    count = 0
    for count, (k, c) in enumerate(_ks_records(path, bands.nao, nb), 1):
        if k != count or k > nk:
            raise ValueError(f"Expected KS k ordinal {count}.")
        yield c
    if count != nk:
        raise ValueError("Incomplete KS blocks.")


def validate_ks_nao_identity(ks, restart_dir, band_out, *, overlaps=None):
    """G1. Direct complex comparison without a fitted phase or subspace rotation."""
    bands = read_band_out(band_out)
    nk, nb = bands.energies.shape
    if overlaps is not None and np.shape(overlaps) != (nk, bands.nao, bands.nao):
        raise ValueError("Invalid k-resolved AO overlap dimensions.")
    worst = dict(max_error=-1.)
    for c, r in zip(_ks_blocks(ks, bands), _restarts(restart_dir, nk)):
        i = r.k-1
        if (r.coefficients.shape != c.shape
                or not np.allclose(r.energies_ry/2, bands.energies[i], rtol=0, atol=1e-12)
                or not np.allclose(r.weights*nk, bands.occupations[i], rtol=0, atol=1e-12)):
            raise ValueError(f"KS/restart/band_out mismatch at k={r.k}.")
        errors = abs(c - r.coefficients)
        if errors.max() > worst["max_error"]:
            a, b = np.unravel_index(errors.argmax(), errors.shape)
            worst.update(max_error=float(errors[a, b]), k=r.k, ao=int(a)+1, band=int(b)+1)
        if overlaps is not None:
            residual = np.max(abs(c.conj().T @ overlaps[i] @ c - np.eye(nb)))
            if not residual <= 1e-8:
                raise ValueError(f"Invalid C†SC at k={r.k}.")
            worst["overlap_error"] = max(worst.get("overlap_error", 0.), float(residual))
    if worst["max_error"] > 1e-12:
        raise ValueError(f"KS coefficient mismatch {worst}")
    return worst


def check_bloch_seam(psi, k, *, threshold=0.01, points=None):
    """G2. Compare cubic limits at −½ ≡ N−½ and optional independent AO samples.

    Each sample is [ix, iy, iz, real, imag] in Å⁻³ᐟ². Unwrapped indices
    designate independent evaluations in translated cells.
    """
    psi = np.asarray(psi, complex)
    k = _finite(k, 3)
    if (psi.ndim != 3 or min(psi.shape) < 8 or not np.isfinite(psi).all()
            or not 0 < threshold <= np.inf):
        raise ValueError("Need eight finite planes per axis and a positive seam threshold.")
    peak = np.max(abs(psi))
    u = psi.copy()
    for axis, n in enumerate(psi.shape):
        phase = np.exp(-2j*np.pi*k[axis]*np.arange(n)/n)
        np.moveaxis(u, axis, -1)[:] *= phase
    errors = []
    weights = np.array([35, -35, 21, -5])/16
    for axis in range(3):
        planes = np.moveaxis(u, axis, 0)
        left, right = (np.einsum("i,ijk->jk", weights, block)
                       for block in (planes[:4], planes[:-5:-1]))
        rms = np.sqrt(np.mean(abs(left)**2 + abs(right)**2)/2)
        if rms <= 1e-12*peak:
            errors.append(None)
            continue
        error = float(np.sqrt(np.mean(abs(left-right)**2))/rms)
        if not error < threshold:
            raise ValueError(f"Bloch seam jump axis {axis}: {error}")
        errors.append(error)
    if all(e is None for e in errors):
        raise ValueError("No non-nodal Bloch seam.")
    result = dict(face_errors=errors)
    if points is not None:
        samples = np.array([_finite(row, 5) for row in points])
        if not len(samples) or np.any(samples[:, :3] != np.rint(samples[:, :3])):
            raise ValueError("Expected integer AO grid indices.")
        translations, indices = np.divmod(samples[:, :3].astype(int), psi.shape)
        expected = psi[tuple(indices.T)] * np.exp(2j*np.pi*(translations @ k))
        residual = abs(expected - (samples[:, 3] + 1j*samples[:, 4]))/peak
        if not residual.max() <= 3e-5:
            raise ValueError(f"Independent AO mismatch at sample {residual.argmax()}.")
        base = {tuple(p) for p in indices[~translations.any(axis=1)]}
        phases = translations @ k
        translated = translations.any(axis=1)
        if np.any(abs(k-np.rint(k)) > 1e-8):
            translated &= abs(phases-np.rint(phases)) > 1e-8
        images = {tuple(p) for p in indices[translated]}
        paired = np.array(list(base & images))
        result.update(point_error=float(residual.max()), paired_points=len(paired),
                      coverage=bool(len(paired) >= 12 and np.any(paired == 0)
                                    and np.any(((paired > 0) & (paired < np.array(psi.shape)-1)).all(axis=1))))
    return result


def convert_eband_vxc(source, destination, *, nk, nb):
    """M5. Remove only the leading provenance, preserving numeric spelling."""
    lines = []
    for line in Path(source).read_text().splitlines():
        line = line.strip()
        if not line or (not lines and line.startswith("#")):
            continue
        lines.append(line)
    if (nk < 1 or nb < 1 or len(lines) != 3+nk*nb
            or list(map(int, lines[:3])) != [nk, 1, nb]):
        raise ValueError("Invalid vxc dimensions or extra frames.")
    for line in lines[3:]:
        ha, ev = _finite(line.split(), 2)
        if abs(ev - ha*27.2114) > 1e-5*abs(ev) + 1e-7:
            raise ValueError("Inconsistent Ha/eV in eband_vxc.")
    with Path(destination).open("x") as stream:
        stream.write("\n".join(lines) + "\n")


def validate_energy_qp_strict(path, band_out, kpoints, *, nocc, nvirt, ncore=0,
                              nstates=None, v_start=None, c_start=None, newer_than=None):
    """Check a requested consecutive QP window against the scalar KS export."""
    path = Path(path)
    if newer_than is not None and path.stat().st_mtime_ns <= Path(newer_than).stat().st_mtime_ns:
        raise ValueError("Stale energy_qp.")
    bands = read_band_out(band_out)
    nk, nb = bands.energies.shape
    points = np.asarray(kpoints)
    first, virtual = bands.h-nocc+1, bands.h+1
    stop = nb if nstates is None else ncore+nstates
    if (points.shape != (nk, 3) or min(nocc, nvirt) < 1 or not 0 <= ncore < first
            or not virtual+nvirt-1 <= stop <= nb or v_start not in (None, first)
            or c_start not in (None, virtual)):
        raise ValueError("Incompatible QP or active window.")
    seen = set()
    k = None
    b = ncore
    ends = set()
    for number, line in enumerate(path.read_text().splitlines(), 1):
        words = line.split()
        if not words or re.fullmatch("-{3,}", line.strip()):
            continue
        if number == 1 and words == ["state", "occ_num", "e_gs(Ha)", "e_qp(Ha)"]:
            continue
        match = re.fullmatch(r"\s*K_point\s+(\d+)\s*:\s*(.*)", line)
        if match:
            delta = points - _finite(match[2].split(), 3)
            hits = np.flatnonzero(np.max(abs(delta - np.rint(delta)), axis=1) <= 5.1e-5)
            if k is not None:
                ends.add(b)
            if int(match[1]) != len(seen)+1 or len(hits) != 1 or hits[0] in seen:
                raise ValueError(f"Invalid K_point or incomplete QP window at line {number}.")
            k, b = hits[0], ncore
            seen.add(k)
            continue
        if k is None or b >= stop or len(words) != 4 or int(words[0]) != b+1:
            raise ValueError(f"Unexpected energy_qp row at line {number}.")
        occ, ks, qp = _finite(words[1:], 3)
        if (abs(occ-bands.occupations[k, b]) > 5.1e-5
                or not math.isclose(ks, bands.energies[k, b], rel_tol=1e-10, abs_tol=1e-12)):
            raise ValueError(f"QP and band_out disagree at k={k+1}, state={b+1}.")
        b += 1
    ends.add(b)
    if (len(ends) != 1 or len(seen) != nk or b < bands.h+nvirt
            or (nstates is not None and b != stop)):
        raise ValueError("Incomplete energy_qp.")
    return dict(h=bands.h, v_start=first, c_start=virtual)


def _rank_files(root, prefix):
    start = 1
    files = sorted(root.glob(prefix+"_*"))
    ranks = []
    for path in files:
        match = re.fullmatch(prefix+r"_(\d+)\.txt", path.name)
        if not match:
            raise ValueError(f"Unexpected v0 rank file {path}")
        ranks.append(int(match[1]))
    # Legacy exports number shrink_sinvS from zero, current v0 from one.
    if prefix == "shrink_sinvS" and 0 in ranks:
        start = 0
    if not ranks or sorted(ranks) != list(range(start, start+len(files))):
        raise ValueError(f"Missing or duplicate ranks for {prefix}.")
    return files


def _payload(stream, count, width):
    for _ in range(count):
        _finite(stream.readline().split(), width)


def _aux_sizes(files, nat, nao):
    orbitals, auxiliary = {}, {}
    for path in files:
        with path.open() as stream:
            if list(map(int, stream.readline().split())) != [nat, 0]:
                raise ValueError(f"Invalid Cs header in {path}")
            for line in stream:
                i, j, x, y, z, ni = map(int, line.split())
                nj, naux = map(int, stream.readline().split())
                if (not 1 <= i <= nat or not 1 <= j <= nat or min(ni, nj, naux) < 1
                        or orbitals.setdefault(i, ni) != ni or orbitals.setdefault(j, nj) != nj
                        or auxiliary.setdefault(i, naux) != naux):
                    raise ValueError(f"Invalid Cs block in {path}")
                _payload(stream, ni*nj*naux, 1)
    if len(auxiliary) != nat or sum(orbitals.values()) != nao:
        raise ValueError("Incomplete Cs coverage or wrong AO dimension.")
    return [auxiliary[i+1] for i in range(nat)]


def _check_metric(files, nk, rows, cols=None):
    def spans(sizes):
        return set(zip(np.cumsum([1]+sizes[:-1]), np.cumsum(sizes)))

    dims = [sum(rows)] if cols is None else [sum(rows), sum(cols)]
    left, right = spans(rows), spans(cols or rows)
    seen = set()
    for path in files:
        with path.open() as stream:
            if int(stream.readline()) != nk:
                raise ValueError(f"Wrong k count in {path}")
            for line in stream:
                *sizes, i, j, a, b = map(int, line.split())
                k, weight = stream.readline().split()
                k = int(k)
                if (sizes != dims or (i, j) not in left or (a, b) not in right
                        or not 1 <= k <= nk or not abs(float(weight)-1/nk) <= 5.1e-7
                        or (k, i, a) in seen):
                    raise ValueError(f"Invalid auxiliary block in {path}")
                seen.add((k, i, a))
                _payload(stream, (j-i+1)*(b-a+1), 2)
    if any((k, i, a) not in seen for k in range(1, nk+1)
           for (i, _), (a, _) in zip(sorted(left), sorted(right))):
        raise ValueError("Incomplete diagonal auxiliary blocks.")


def _validate_ri(root, nk, nat, nao):
    large = _rank_files(root, "Cs_data")
    small = _rank_files(root, "Cs_shrinked_data")
    full = _aux_sizes(large, nat, nao)
    shrunk = _aux_sizes(small, nat, nao)
    if any(a < b for a, b in zip(full, shrunk)):
        raise ValueError("Shrunk auxiliary basis exceeds the full basis.")
    files = large + small
    for prefix, rows, cols in (("shrink_sinvS", shrunk, full), ("coulomb_cut", shrunk, None),
                               ("coulomb_mat", shrunk, None), ("coulomb_unshrinked_cut", full, None)):
        parts = _rank_files(root, prefix)
        if len(parts) != len(large) or len(small) != len(large):
            raise ValueError("Inconsistent RI rank counts.")
        _check_metric(parts, nk, rows, cols)
        files.extend(parts)
    return files


def stage_abacus_librpa_v0(scf, librpa, solver, analysis):
    """Copy immutable raw files to two fresh, disjoint views. Return the manifest path."""
    scf, librpa, solver, analysis = (Path(p).resolve() for p in (scf, librpa, solver, analysis))
    for dest, other in ((solver, analysis), (analysis, solver)):
        if dest.exists() or any(dest.is_relative_to(p) for p in (scf, librpa, other)):
            raise ValueError("Require fresh distinct destinations outside the raw directories.")
    s = read_stru_out(librpa/"stru_out.txt")
    bands = read_band_out(librpa/"band_out.txt")
    if (scf/"INPUT").is_file():
        _scalar_settings((scf/"INPUT").read_text())
    nk, nb = bands.energies.shape
    if len(s.kpoints) != nk:
        raise ValueError("Inconsistent structure and band count.")
    ri = _validate_ri(librpa, nk, len(s.types), bands.nao)
    ks = librpa/"KS_eigenvector.txt"
    for _ in _ks_blocks(ks, bands):
        pass
    velocity = librpa/"velocity_matrix.txt"
    with velocity.open() as stream:
        if [int(stream.readline()) for _ in range(4)] != [nk, 1, nb, bands.nao]:
            raise ValueError("Invalid velocity dimensions.")
        for k in range(1, nk+1):
            for direction in range(1, 4):
                if list(map(int, stream.readline().split())) != [direction, k, 1]:
                    raise ValueError("Invalid velocity direction, k or spin.")
                _payload(stream, nb**2, 2)
        _end(stream)
    vxc = scf/"eband_vxc.txt"
    with tempfile.TemporaryDirectory() as tmp:
        converted = Path(tmp)/"vxc_out"
        convert_eband_vxc(vxc, converted, nk=nk, nb=nb)
        solver.mkdir(parents=True)
        analysis.mkdir(parents=True)
        shutil.copyfile(converted, solver/"vxc_out")
    aliases = {p.name: p for p in ri}
    aliases.update(stru_out=librpa/"stru_out.txt", band_out=librpa/"band_out.txt",
                   velocity_matrix=velocity, **{"KS_eigenvector_0.txt": ks})
    sources = {}
    for name, source in aliases.items():
        shutil.copyfile(source, solver/name)
        sources[solver/name] = source
        if name in ("band_out", "KS_eigenvector_0.txt"):
            shutil.copyfile(source, analysis/name)
            sources[analysis/name] = source
    sources[solver/"vxc_out"] = vxc
    bz = analysis/"bz_sampling_out"
    with bz.open("x") as stream:
        print(*s.mesh, file=stream)
        print(nk, file=stream)
        for k, point in enumerate(s.kpoints, 1):
            print(k, 1/nk, *point, file=stream)
    sources[bz] = aliases["stru_out"]
    manifest = analysis/"abacus_stage.json"
    records = {str(p): dict(source=str(raw), source_sha256=sha256_file(raw), sha256=sha256_file(p))
               for p, raw in sources.items()}
    manifest.write_text(json.dumps(dict(version=0, aliases=records), indent=2, sort_keys=True)+"\n")
    return manifest


def _native_control(control, *, mode=None, spin=None):
    params = _read_parameters(control)
    _scalar_settings(control.read_text())
    if params.get("soc", "0").lower() not in ("0", "false", "f", ".false."):
        raise ValueError("Unsupported SOC in LibBSE control.")
    approximation = params.get("bse_tda", "").lower()
    channels = set(_parse_string_list(params.get("bse_spin_types", "")))
    allowed = channels & {"singlet", "triplet"}
    if (params.get("wavefunction_gauge") != "native" or params.get("bse_use_fine_kgrid") != "0"
            or approximation not in ("tda", "full", "both")
            or (mode is not None and approximation not in (mode, "both"))
            or not allowed or not channels.issubset(_CHANNELS)
            or (spin is not None and spin not in allowed)
            or params.get("input_format") != "librpa"):
        raise ValueError("Require explicit native, single-grid LibRPA with matching BSE mode and spin.")
    return params


def validate_binding(manifest, provider, *, bands=None, band_out=None, ks=None, control=None, lr=False):
    """Recompute producer evidence. Missing independent evidence never earns a pass."""
    result = dict(status="incomplete", solver_frame="unverified")
    if manifest is None:
        return result
    path = Path(manifest).resolve()
    data = json.loads(path.read_text())
    provider.used_files.add(path)
    if not isinstance(data, dict):
        raise ValueError("Expected an ABACUS binding object.")
    if data.get("nspin", 1) != 1 or data.get("soc") or data.get("kpar", 1) != 1:
        raise ValueError("Require scalar ABACUS with kpar 1.")
    if (not isinstance(data.get("files", {}), dict) or not isinstance(data.get("sha256", {}), dict)
            or any(not isinstance(name, str) for name in data.get("files", {}).values())):
        raise ValueError("Expected path and hash mappings.")
    files = {role: (path.parent/name).resolve() for role, name in data.get("files", {}).items()}
    provider.used_files.update(files.values())
    if not lr and "control" in files:
        if control is not None and sha256_file(control) != sha256_file(files["control"]):
            raise ValueError("Binding manifest references a different libbse.in.")
        control = files["control"]
    if control is not None:
        _native_control(control)
        provider.used_files.add(control)
    if not lr and "echo" in files:
        gauges = re.findall(r"(?im)^\s*wavefunction_gauge:\s*(\S+)", files["echo"].read_text())
        if set(gauges) != {"native"}:
            raise ValueError("Require a captured native LibBSE gauge echo.")
    if "restart_dir" not in data:
        if files or data.get("sha256"):
            raise ValueError("Incomplete binding request without restart_dir.")
        return result
    restart = (path.parent/data["restart_dir"]).resolve()
    provider.used_files.update(restart.glob("wfk*_nao.dat"))
    if not {"scf_log", "get_wf_log"} <= files.keys() or "lat0" not in data:
        raise ValueError("Missing G0 tables or lattice constant.")
    result["G0"] = validate_k_binding(
        provider.geometry, files["scf_log"], files["get_wf_log"], restart, data["lat0"],
        scf_input=files.get("scf_input"), get_wf_input=files.get("get_wf_input"),
    )
    if "scf_kpt" in files and "get_wf_kpt" in files:
        kpt = [line.split("#")[0].split() for line in files["scf_kpt"].read_text().splitlines()]
        kpt = [words for words in kpt if words]
        if (len(kpt) != 4 or kpt[1] != ["0"] or kpt[2][0].lower() not in ("gamma", "g")
                or not np.array_equal(_finite(kpt[3], 6), (*provider.structure.mesh, 0, 0, 0))):
            raise ValueError("Expected the unshifted Gamma mesh in KPT.")
        if sha256_file(files["scf_kpt"]) != sha256_file(files["get_wf_kpt"]):
            raise ValueError("KPT changed between runs.")
    band_out = band_out or files.get("band_out")
    ks = ks or files.get("ks")
    for role, selected in (("band_out", band_out), ("ks", ks)):
        if role in files and sha256_file(files[role]) != sha256_file(selected):
            raise ValueError(f"Staged {role} differs from the binding manifest.")
    if not band_out or not ks:
        raise ValueError("Missing G1 band or KS file.")
    provider.used_files.update((band_out, ks))
    if len(read_band_out(band_out).energies) != len(provider.structure.kpoints):
        raise ValueError("Structure and KS mesh sizes disagree.")
    overlaps = np.load(files["overlaps"], allow_pickle=False) if "overlaps" in files else None
    result["G1"] = validate_ks_nao_identity(ks, restart, band_out, overlaps=overlaps)
    samples = json.loads(files["points"].read_text()) if "points" in files else {}
    faces = {}
    gram = 0.
    for k, point in enumerate(provider.structure.kpoints, 1):
        active = bands or sorted({b for i, b, part in provider.files if i == k})
        fields = []
        for band in active:
            key = f"{k},{band}"
            psi, _ = provider.read_orbital(k, band)
            faces[key] = check_bloch_seam(psi, point, points=samples.get(key))
            fields.append(psi.ravel())
        if not fields:
            raise ValueError(f"No active orbitals at k={k}.")
        matrix = np.array(fields)
        error = np.max(abs((matrix.conj() @ matrix.T)*provider.voxel_volume - np.eye(len(fields))))
        if not error <= 1e-3:
            raise ValueError(f"Primitive orbital Gram error {error} at k={k}.")
        gram = max(gram, float(error))
    result["G2"] = dict(orbitals=faces, gram_error=gram)
    digests = {str(p): sha256_file(p) for p in sorted(provider.used_files)}
    result["sha256"] = digests
    for name, digest in data.get("sha256", {}).items():
        if digests.get(str((path.parent/name).resolve())) != digest:
            raise ValueError(f"ABACUS SHA-256 mismatch for {name}.")
    required = {"scf_kpt", "get_wf_kpt", "scf_input", "get_wf_input", "echo", "overlaps"}
    if lr:
        required.remove("echo")
    if ((lr or control is not None) and provider.type_to_z and required <= files.keys()
            and all(item.get("coverage") for item in faces.values())):
        result["status"] = "producer_verified"
    return result


def validate_state_binding(s, geometry, state, points, inputs, used_files):
    """Bind an ordered scalar ABACUS mesh and active bands to a native BSE run."""
    meta = state.run_metadata
    if state.bse_approximation == "full" and not isinstance(meta, LibBSERunMetadata):
        raise ValueError("ABACUS Full-BSE fields require a LibBSE source.")
    if (state.wavefunction_gauge != "native" or state.bse_approximation not in ("tda", "full")
            or state.v_start < 1 or tuple(state.nk_grid) != s.mesh
            or not np.allclose(points, s.kpoints, rtol=0, atol=1e-8)
            or any(abs(p.weight-1/state.nk) > 1e-10 for p in state.k_points or ())
            or state.v_start + state.nv != state.c_start):
        raise ValueError("Require native single-grid data with matching ABACUS k order and weights.")
    control = band_out = ks = None
    if getattr(meta, "source_kind", None) in ("abacus_lr", "abacus_bse"):
        if (meta.ks_dir is None or meta.gauge != "native" or meta.mode != "tda"
                or meta.spin not in ("singlet", "triplet")
                or (state.v_start, state.c_start, state.nc) != (meta.v_start, meta.c_start, meta.nc)
                or (meta.source_kind == "abacus_bse" and meta.min_overlap is None)):
            raise ValueError("Require native LR TDA with verified --ks-dir evidence.")
        band_out, ks = meta.ks_dir/"band_out", meta.ks_dir/"KS_eigenvector_0.txt"
        if (sha256_file(geometry) != sha256_file(meta.ks_dir/"stru_out")
                or sha256_file(ks) != meta.ks_hash):
            raise ValueError("LR geometry or KS coefficients differ from the bound source.")
        used_files.update((band_out, ks, meta.ks_dir/"stru_out"))
    elif meta is not None:
        if (getattr(meta, "input_format", None) != "librpa"
                or meta.bse_approximation != state.bse_approximation):
            raise ValueError("Require matching LibRPA state metadata.")
        controls = [p for p in inputs if p.name == "libbse.in"]
        if len(controls) != 1:
            raise ValueError("Require one verified libbse.in.")
        control, = controls
        params = _native_control(control, mode=state.bse_approximation, spin=meta.bse_channel)
        directory = control.parent / params["input_dir"]
        band_out, ks = directory/"band_out", directory/"KS_eigenvector_0.txt"
        if set(directory.glob("KS_eigenvector*")) != {ks}:
            raise ValueError("Require one staged KS_eigenvector_0.txt.")
        bands = read_band_out(band_out)
        if (bands.energies.shape[0] != state.nk or bands.h+1 != state.c_start
                or bands.h+state.nc > bands.energies.shape[1]):
            raise ValueError("Inconsistent active ABACUS bands.")
        used_files.update((control, band_out, ks))
        qp = _energy_qp_path(control.parent, directory, params)
        marker = directory/"abacus_stage.json"
        if marker.is_file():
            aliases = json.loads(marker.read_text())["aliases"]
            structure = [item for name, item in aliases.items() if Path(name).name == "stru_out"]
            if len(structure) != 1 or structure[0]["sha256"] != sha256_file(geometry):
                raise ValueError("Staged stru_out differs from the supplied structure.")
            for path in (band_out, ks, directory/"bz_sampling_out"):
                entries = [item for name, item in aliases.items() if Path(name).name == path.name]
                if not entries or any(item["sha256"] != sha256_file(path) for item in entries):
                    raise ValueError(f"Staged analysis file changed: {path}")
            used_files.add(marker)
        if qp is not None:
            validate_energy_qp_strict(qp, band_out, points, nocc=state.nv, nvirt=state.nc,
                                      v_start=state.v_start, c_start=state.c_start,
                                      newer_than=marker if marker.is_file() else None)
            used_files.add(qp)
    return control, band_out, ks


def validate_route(store, state, points, inputs):
    """Apply Stage 1 restrictions before contracting complex orbitals."""
    control, band_out, ks = validate_state_binding(
        store.structure, store.geometry, state, points, inputs, store.used_files,
    )
    if hasattr(store, "coefficients"):
        return validate_nao_binding(store, band_out, ks)
    lr = getattr(state.run_metadata, "source_kind", None) in ("abacus_lr", "abacus_bse")
    result = validate_binding(store.manifest, store, band_out=band_out, ks=ks, control=control,
                              bands=range(state.v_start, state.c_start+state.nc), lr=lr)
    if lr and "G1" not in result:
        raise ValueError("LR orbital fields require a binding manifest with restart evidence.")
    return result


def _text_restart(path, gamma, nk):
    with path.open() as stream:
        line = stream.readline()
        if line.startswith("# ABACUS version:"):
            if not stream.readline().startswith("# Written at"):
                raise ValueError("Invalid restart provenance.")
            line = stream.readline()
            if re.fullmatch(r"# Ionic_Step [1-9]\d*\s*", line):
                line = stream.readline()

        def labelled(label, cast=float):
            nonlocal line
            value, _, description = line.strip().partition(" ")
            if description.strip() != f"({label})":
                raise ValueError(f"Expected {label} in {path}")
            line = stream.readline()
            return cast(value)

        k, cart = 1, np.zeros(3)
        if not gamma:
            k = labelled("index of k points", int)
            cart = _finite(line.split(), 3)
            line = stream.readline()
        nb = labelled("number of bands", int)
        nao = labelled("number of orbitals", int)
        _check_coefficient_budget(nk, nao, nb)
        if not 0 < nb <= nao or nb*nao > path.stat().st_size:
            raise ValueError("Invalid restart dimensions.")
        c = np.empty((nao, nb), complex)
        energies, weights = np.empty((2, nb))
        for b in range(nb):
            if labelled("band", int) != b+1:
                raise ValueError("Invalid restart band order.")
            energies[b] = labelled("Ry")
            weights[b] = labelled("Occupations")
            count = nao if gamma else 2*nao
            words = []
            while len(words) < count and line.strip():
                words.extend(line.split())
                line = stream.readline()
            values = _finite(words, count)
            c[:, b] = values if gamma else values.view(complex)
        if line.strip() or not np.isfinite([energies, weights]).all():
            raise ValueError("Invalid or appended restart data.")
        _end(stream)
        return Restart(k, cart, energies, weights, c)


def _gamma_binary(path):
    with path.open("rb") as stream:
        header = stream.read(8)
        if len(header) < 8:
            raise ValueError("Truncated Gamma restart.")
        nb, nao = struct.unpack("<ii", header)
        _check_coefficient_budget(1, nao, nb)
        if not 0 < nb <= nao or path.stat().st_size != 8+nb*(20+8*nao):
            raise ValueError("Invalid Gamma restart size.")
        data = stream.read()
    rows = np.frombuffer(data, dtype=[("band", "<i4"), ("data", "<f8", (nao+2,))])
    values = rows["data"]
    if not np.array_equal(rows["band"], np.arange(1, nb+1)) or not np.isfinite(values).all():
        raise ValueError("Invalid Gamma restart bands.")
    return Restart(1, np.zeros(3), values[:, 0], values[:, 1], values[:, 2:].T)


def _ks_shards(paths, nk, nao, nb):
    _check_coefficient_budget(nk, nao, nb)
    blocks = np.empty((nk, nao, nb), complex)
    seen = set()
    for path in paths:
        before = len(seen)
        for k, c in _ks_records(path, nao, nb):
            if not 1 <= k <= nk or k in seen:
                raise ValueError("Duplicate or invalid KS ordinal.")
            blocks[k-1] = c
            seen.add(k)
        if before == len(seen):
            raise ValueError("Empty KS shard.")
    if len(seen) != nk:
        raise ValueError("Incomplete KS blocks.")
    return blocks


def read_nao_coefficients(root, structure, scale, nao, bands, source):
    nk = len(structure.kpoints)
    if bands is not None and (bands.nao != nao or len(bands.energies) != nk):
        raise ValueError("Basis or k mesh differs from band_out.")
    options = {"ks": sorted(root.glob("KS_eigenvector*.txt"))}
    for ext in ("dat", "txt"):
        options[ext] = sorted(root.glob(f"wfk*_nao.{ext}"))
        options[f"gamma-{ext}"] = list(root.glob(f"wf_nao.{ext}"))
    choices = [name for name, paths in options.items() if paths]
    if source is None and len(choices) == 1 and not choices[0].startswith("gamma"):
        source, = choices
    if source not in choices:
        raise ValueError(f"Select a unique coefficient source from {choices}.")
    paths = options[source]
    if source == "ks":
        if bands is None:
            raise ValueError("LibRPA KS coefficients require band_out.")
        return _ks_shards(paths, nk, nao, bands.energies.shape[1]), paths, source
    gamma = source.startswith("gamma")
    text = source.endswith("txt")
    if len(paths) != nk or (gamma and nk != 1):
        raise ValueError("Incomplete restart set.")
    blocks = [None]*nk
    for path in paths:
        if text:
            r = _text_restart(path, gamma, nk)
        else:
            r = _gamma_binary(path) if gamma else read_abacus_nao_binary(path, nk=nk)
        i = r.k-1
        if (not 0 <= i < nk or (not gamma and path.stem != f"wfk{r.k}_nao")
                or r.coefficients.shape[0] != nao
                or not np.allclose(r.kvec_c @ structure.cell.T / scale, structure.kpoints[i],
                                   rtol=0, atol=1e-7 if text else 1e-8)):
            raise ValueError("Wrong restart ordinal, k vector or AO count.")
        tol = 1e-8 if text else 1e-12
        if bands is not None and (len(r.weights) != bands.energies.shape[1]
                or not np.allclose(r.energies_ry/2, bands.energies[i], atol=tol, rtol=tol)
                or not np.allclose(r.weights*nk, bands.occupations[i], atol=tol, rtol=tol)):
            raise ValueError("Restart differs from band_out.")
        blocks[i] = r.coefficients
    return np.stack(blocks).astype(complex, copy=False), paths, source


def validate_nao_binding(store, band_out, ks):
    """Verify the selected AO frame against solver columns without phase alignment."""
    if any(sha256_file(p) != digest for p, digest in store.hashes.items()):
        raise ValueError("NAO source changed after loading.")
    if band_out is not None:
        bands = read_band_out(band_out)
        if store.band_out and sha256_file(store.band_out) != sha256_file(band_out):
            raise ValueError("NAO band_out differs from solver.")
        nk, nb = bands.energies.shape
        if store.coefficients.shape != (nk, bands.nao, nb):
            raise ValueError("NAO dimensions differ from solver.")
        for k, reference in enumerate(_ks_blocks(ks, bands)):
            c = store.coefficients[k]
            if store.source.endswith("txt"):
                # Text restarts round each component to %.8e, while KS uses %.15f.
                matches = (np.allclose(c.real, reference.real, rtol=1.5e-8, atol=1e-12)
                           and np.allclose(c.imag, reference.imag, rtol=1.5e-8, atol=1e-12))
            else:
                matches = np.allclose(c, reference, rtol=0, atol=1e-12)
            if not matches:
                raise ValueError("NAO coefficients differ from solver.")
    evidence = dict(grid=list(store.shape), origin_angstrom=store.origin.tolist(),
                    source=store.source, dr_uniform=store.bases[0].step,
                    sha256={str(p): digest for p, digest in store.hashes.items()})
    if store.manifest:
        if json.loads(store.manifest.read_text()) != evidence:
            raise ValueError("Stale NAO binding manifest.")
    return dict(evidence, solver_frame=ks is not None, overlap_error=store.overlap_error)
