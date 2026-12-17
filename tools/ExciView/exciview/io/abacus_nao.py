"""Scalar ABACUS numerical atomic orbitals. Internal distances are in Bohr."""

import itertools
import math
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .._constants import BOHR_TO_ANGSTROM as BOHR, ELEMENTS
from ..results import sha256_file
from .abacus import Structure, read_stru_out
from .abacus_binding import read_band_out, read_nao_coefficients


def _spline(y, dr, natural, r):
    """Uniform-knot tridiagonal solve, extrapolating the last cubic for slopes."""
    n = len(y)
    diagonal = np.full(n, 4.)
    rhs = np.empty(n)
    rhs[1:-1] = np.diff(y, 2)
    rhs[0], rhs[-1] = y[1]-y[0], y[-2]-y[-1]
    rhs *= 6/dr**2
    diagonal[[0, -1]] = 2
    if natural:
        diagonal[[0, -1]] = np.inf
        rhs[[0, -1]] = 0
    for i in range(1, n):
        diagonal[i] -= 1/diagonal[i-1]
        rhs[i] -= rhs[i-1]/diagonal[i-1]
    rhs[-1] /= diagonal[-1]
    for i in range(n-2, -1, -1):
        rhs[i] = (rhs[i]-rhs[i+1])/diagonal[i]
    i = np.minimum((r/dr).astype(int), n-2)
    b = r/dr-i
    a = 1-b
    value = a*y[i]+b*y[i+1]+dr**2/6*((a**3-a)*rhs[i]+(b**3-b)*rhs[i+1])
    slope = (y[i+1]-y[i])/dr+dr/6*((1-3*a*a)*rhs[i]+(3*b*b-1)*rhs[i+1])
    return value, slope


def harmonics(direction, lmax):
    """ABACUS Ylm::sph_harm Cartesian recurrence, including non-unit clamped inputs."""
    if not 0 <= lmax <= 4:
        raise ValueError("Only s through g orbitals are supported.")
    x, y, z = np.asarray(direction).T
    h = np.empty(((lmax+1)**2, len(x)))
    h[0] = 1/math.sqrt(4*math.pi)
    if lmax >= 1:
        c = math.sqrt(3/(4*math.pi))
        h[1], h[2], h[3] = c*z, -c*x, -c*y
    if lmax >= 2:
        h[4] = math.sqrt(15)/2*z*h[1]-math.sqrt(5)/2*h[0]
        h[5:7] = math.sqrt(5)*z*h[2:4]
        h[7] = h[4]/math.sqrt(3)-math.sqrt(5/3)*h[0]-math.sqrt(5)*x*h[2]
        h[8] = -math.sqrt(5)*x*h[3]
    if lmax >= 3:
        h[9] = math.sqrt(35)/3*z*h[4]-math.sqrt(7/3)/1.5*h[1]
        h[10:12] = math.sqrt(35/8)*z*h[5:7]-math.sqrt(7/8)*h[2:4]
        h[12:14] = math.sqrt(7)*z*h[7:9]
        h[14:16] = h[10:12]/math.sqrt(15)-math.sqrt(14/15)*h[2:4]-math.sqrt(14/3)*x*h[7:9]
    if lmax == 4:
        h[16] = math.sqrt(7)*.75*z*h[9]-2.25/math.sqrt(5)*h[4]
        h[17:19] = math.sqrt(21/5)*z*h[10:12]-math.sqrt(24/25)*h[5:7]
        h[19:21] = math.sqrt(21)/2*z*h[12:14]-math.sqrt(3)/2*h[7:9]
        h[21:23] = 3*z*h[14:16]
        h[23:25] = h[19:21]/math.sqrt(28)-1.5*math.sqrt(3/7)*h[7:9]-3/math.sqrt(2)*x*h[14:16]
    return h.T


@dataclass
class Basis:
    element: str
    counts: tuple
    rcut: float
    step: float
    psi: np.ndarray
    dpsi: np.ndarray

    @property
    def size(self):
        return sum((2*l+1)*n for l, n in enumerate(self.counts))

    def radial(self, distances):
        p = np.clip(distances, 1e-9, self.rcut)/self.step
        i = p.astype(int)
        t = (p-i)[:, None]
        w = t*t*(3-2*t)
        values = ((1-w)*self.psi[i]+w*self.psi[i+1]
                  + self.step*(t*(1-t)**2*self.dpsi[i]+t*t*(t-1)*self.dpsi[i+1]))
        values[distances > self.rcut] = 0
        return values

    def evaluate(self, delta, distance):
        y = harmonics(delta / np.maximum(distance[:, None], 1e-9), len(self.counts)-1)
        radial = self.radial(distance)
        out = np.empty((len(delta), self.size))
        col = z = 0
        for l, count in enumerate(self.counts):
            width = 2*l+1
            for _ in range(count):
                out[:, col:col+width] = radial[:, z:z+1]*y[:, l*l:(l+1)**2]
                col += width
                z += 1
        return out


def read_orb(path, dr_uniform=.001):
    parts = re.split(r"(?m)^\s*Type\s+L\s+N\s*$", Path(path).read_text())

    def field(label, cast):
        matches = re.findall(rf"(?m)^\s*{label}\s+(\S+)\s*$", parts[0])
        if len(matches) != 1:
            raise ValueError(f"Missing or duplicate {label} in {path}")
        return cast(matches[0])

    element = field("Element", str)
    lmax = field("Lmax", int)
    mesh, dr = field("Mesh", int), field("dr", float)
    cutoff = field(r"Radius\s+Cutoff\(a\.u\.\)", float)
    if (not 0 <= lmax <= 4 or mesh < 3 or not 0 < dr < np.inf or not 0 < dr_uniform < np.inf
            or not math.isclose(cutoff, (mesh-1)*dr, abs_tol=1e-8)):
        raise ValueError("Invalid orbital grid, cutoff or angular momentum.")
    counts = tuple(field(rf"Number\s+of\s+{s}orbital-->", int) for s in "SPDFG"[:lmax+1])
    if min(counts) < 0 or not sum(counts) or len(parts)-1 < sum(counts):
        raise ValueError("Invalid orbital multiplicities.")
    nr = mesh + (mesh % 2 == 0)
    rcut = (nr-1)*dr
    length = int(rcut/dr_uniform)+10
    if length*sum(counts)*16 > 64 << 20 or nr > Path(path).stat().st_size:
        raise ValueError("Orbital table exceeds memory budget or input size.")
    r = np.arange(nr)*dr
    weights = np.ones(nr)
    weights[1:-1:2], weights[2:-1:2] = 4, 2
    uniform = np.arange(length)*dr_uniform
    psi = np.empty((length, sum(counts)))
    dpsi = np.empty_like(psi)
    seen = set()
    selected = set()
    for block in parts[1:]:
        words = block.split()
        _, l, z = map(int, words[:3])
        if l < 0 or z < 0 or (l, z) in seen or len(words) != mesh+3:
            raise ValueError("Invalid or duplicate radial table.")
        seen.add((l, z))
        # Reduced bases can retain unused radial tables from the larger basis.
        if l > lmax or z >= counts[l]:
            continue
        selected.add((l, z))
        values = np.zeros(nr)
        values[:mesh] = words[3:]
        norm = np.sqrt(dr/3*(weights @ (r*values)**2))
        if not 0 < norm < np.inf:
            raise ValueError("Invalid radial norm.")
        col = sum(counts[:l])+z
        psi[:, col], dpsi[:, col] = _spline(values/norm, dr, l % 2, uniform)
    if len(selected) != sum(counts):
        raise ValueError("Missing required radial table.")
    psi[uniform >= rcut] = 0
    return Basis(element, counts, rcut, dr_uniform, psi, dpsi)


def read_stru(path):
    lines = [re.split(r"#|//", line)[0].strip() for line in Path(path).read_text().splitlines()]
    sections = {}
    for line in filter(None, lines):
        if re.fullmatch("[A-Z]+_[A-Z_]+", line):
            if line in sections:
                raise ValueError(f"Duplicate STRU section {line}")
            sections[line] = []
        elif sections:
            sections[next(reversed(sections))].append(line)
    try:
        species = [row.split()[0] for row in sections["ATOMIC_SPECIES"]]
        files = sections.get("NUMERICAL_ORBITAL", [])
        scale, = map(float, sections["LATTICE_CONSTANT"])
        cell = scale*np.array([line.split() for line in sections["LATTICE_VECTORS"]], float)
        rows = iter(sections["ATOMIC_POSITIONS"])
        # read_atoms_helper.cpp uses the producer's BOHR_TO_A for STRU input only.
        transform = {"Direct": cell, "Cartesian": scale*np.eye(3),
                     "Cartesian_au": np.eye(3), "Cartesian_angstrom": np.eye(3)/.5291770}[next(rows)]
        positions, types = [], []
        for t, name in enumerate(species, 1):
            if next(rows) != name or float(next(rows)) != 0:
                raise ValueError("Expected scalar STRU species in ATOMIC_SPECIES order.")
            count = int(next(rows))
            if count < 1:
                raise ValueError("Invalid STRU atom count.")
            for _ in range(count):
                xyz = next(rows).split()
                flags = xyz[3:]
                if flags[:1] == ["m"] and len(flags) == 4:
                    flags = flags[1:]
                if len(xyz) < 3 or (flags and (len(flags) != 3 or set(flags)-{"0", "1"})):
                    raise ValueError("Unsupported STRU atom record.")
                positions.append(np.array(xyz[:3], float) @ transform)
                types.append(t)
    except (KeyError, StopIteration) as exc:
        raise ValueError("Incomplete STRU or unsupported coordinate mode.") from exc
    if (next(rows, None) or not species or len(set(species)) != len(species)
            or files and len(files) != len(species) or not scale > 0 or cell.shape != (3, 3)
            or not np.isfinite(cell).all() or not np.isfinite(positions).all()
            or abs(np.linalg.det(cell)) < 1e-14):
        raise ValueError("Invalid STRU geometry or species.")
    return scale, cell, np.array(positions), np.array(types), species, dict(zip(species, files))


class NaoProvider:
    """Grid and point evaluation in Å⁻³ᐟ², with one-based physical k and band IDs."""

    periodic = True

    @classmethod
    def from_directory(cls, root, *, stru, grid, orbitals=None, stru_out=None, band_out=None,
                       mesh=None, origin=None, binding_manifest=None, source=None,
                       overlaps=None, dr_uniform=.001):
        self = cls()
        self.directory = root = Path(root).resolve()
        stru = Path(stru).resolve()
        scale, cell, pos, types, names, files = read_stru(stru)
        self.used_files = {stru}
        if mesh is not None:
            mesh = _shape(mesh)
        self.geometry = Path(stru_out or root/"stru_out").resolve()
        if stru_out or self.geometry.is_file():
            s = read_stru_out(self.geometry)
            if (not np.array_equal(types, s.types) or not np.allclose(cell, s.cell, atol=1e-8, rtol=0)
                    or not np.allclose(pos, s.positions, atol=1e-8, rtol=0)
                    or mesh is not None and tuple(mesh) != s.mesh):
                raise ValueError("STRU and stru_out disagree.")
            self.used_files.add(self.geometry)
            mesh, points = s.mesh, s.kpoints
        else:
            self.geometry = stru
            if mesh is None or math.prod(mesh) > 1_000_000:
                raise ValueError("Supply stru_out or an explicit bounded k mesh.")
            points = np.array(np.unravel_index(np.arange(math.prod(mesh)), mesh, order="F")).T/mesh
        self.structure = Structure(cell, 2*np.pi*np.linalg.inv(cell).T, pos, types, mesh, points)
        paths = {name: stru.parent/file for name, file in files.items()}
        paths.update(orbitals or {})
        if set(paths) != set(names):
            raise ValueError("Require an orbital file for every STRU species.")
        basis = []
        for name in names:
            path = Path(paths[name]).resolve()
            self.used_files.add(path)
            table = read_orb(path, dr_uniform)
            if table.element != name or name not in ELEMENTS[1:]:
                raise ValueError("Orbital species differs from STRU.")
            basis.append(table)
        self.bases = [basis[t-1] for t in types]
        self.shape = _shape(grid)
        if math.prod(self.shape)*8 > 64 << 20:
            raise ValueError("Primitive density grid exceeds memory budget.")
        self.cell = cell*BOHR
        self.origin = np.zeros(3) if origin is None else np.array(origin, float)
        if self.origin.shape != (3,) or not np.isfinite(self.origin).all():
            raise ValueError("Invalid grid origin.")
        self.spacing = self.cell/np.array(self.shape)[:, None]
        self.voxel_volume = abs(float(np.linalg.det(self.spacing)))
        self.atoms = self.geometry_atoms = np.array([ELEMENTS.index(names[t-1]) for t in types]), pos*BOHR
        self.band_out = Path(band_out or root/"band_out").resolve()
        bands = None
        if band_out or self.band_out.is_file():
            bands = read_band_out(self.band_out)
            self.used_files.add(self.band_out)
        else:
            self.band_out = None
        nao = sum(b.size for b in self.bases)
        self.coefficients, paths, self.source = read_nao_coefficients(
            root, self.structure, scale, nao, bands, source)
        self.used_files.update(paths)
        self.overlap_error = self._metric_norms = None
        if overlaps is not None:
            if isinstance(overlaps, (str, Path)):
                self.used_files.add(Path(overlaps).resolve())
                overlaps = np.load(overlaps, allow_pickle=False)
            if np.shape(overlaps) != (len(points), nao, nao) or not np.isfinite(overlaps).all():
                raise ValueError("Invalid k-resolved overlap shape.")
            c = self.coefficients
            gram = c.conj().transpose(0, 2, 1) @ overlaps @ c
            self._metric_norms = np.diagonal(gram, axis1=1, axis2=2).real.copy()
            self.overlap_error = float(np.max(abs(gram - np.eye(c.shape[2]))))
            if not self.overlap_error <= (1e-6 if self.source.endswith("txt") else 1e-8):
                raise ValueError("Invalid C†SC in NAO basis.")
        self.hashes = {p: sha256_file(p) for p in self.used_files}
        self.manifest = Path(binding_manifest).resolve() if binding_manifest else None
        if self.manifest:
            self.used_files.add(self.manifest)
        return self

    def select_grid(self, pairs):
        nk, _, nb = self.coefficients.shape
        for k, b in pairs:
            if (any(isinstance(v, bool) or not isinstance(v, (int, np.integer)) for v in (k, b))
                    or not 1 <= k <= nk or not 1 <= b <= nb):
                raise ValueError("NAO k or band outside available range.")

    def _images(self, points):
        """Intersect each atom's reciprocal-coordinate bounds with a Cartesian ball."""
        cell = self.structure.cell
        inverse = np.linalg.inv(cell)
        pad = np.linalg.norm(inverse, axis=0)
        start = 0
        for center, basis in zip(self.structure.positions, self.bases):
            columns = slice(start, start+basis.size)
            start = columns.stop
            frac = (points-center) @ inverse
            lo = np.ceil(frac.min(0)-basis.rcut*pad-1e-12).astype(int)
            hi = np.floor(frac.max(0)+basis.rcut*pad+1e-12).astype(int)
            for image in itertools.product(*(range(a, b+1) for a, b in zip(lo, hi))):
                delta = points-(center+image @ cell)
                squared = np.einsum("ij,ij->i", delta, delta)
                rows, = np.nonzero(squared <= basis.rcut**2)
                if rows.size:
                    yield columns, image, rows, basis.evaluate(delta[rows], np.sqrt(squared[rows]))

    def contract(self, points_angstrom, vectors, kpoints, *, conjugate=False):
        """Each column of vectors has its own k. Conjugation applies only to B."""
        points = np.asarray(points_angstrom, float)
        if points.ndim != 2 or not len(points) or points.shape[1] != 3 or not np.isfinite(points).all():
            raise ValueError("Expected finite Cartesian triples.")
        if (np.shape(vectors) != (self.coefficients.shape[1], len(kpoints))
                or not len(kpoints) or np.shape(kpoints) != (len(kpoints), 3)
                or not np.isfinite(vectors).all() or not np.isfinite(kpoints).all()):
            raise ValueError("Invalid NAO vectors or fractional k points.")
        if len(points)*len(kpoints)*16 > 32 << 20:
            raise ValueError("NAO tile exceeds memory budget.")
        result = np.zeros((len(points), len(kpoints)), complex)
        sign = -1 if conjugate else 1
        phases = {}
        for start in range(0, len(points), 4096):
            tile = slice(start, start+4096)
            for cols, image, rows, local in self._images(points[tile]/BOHR):
                if image not in phases:
                    phases[image] = np.exp(sign*2j*np.pi*(kpoints @ image))
                block = np.ascontiguousarray(vectors[cols]*phases[image], dtype=complex)
                # Real AO values act on interleaved real and imaginary columns.
                result[start+rows] += (local @ block.view(float)).view(complex)
        return result*BOHR**-1.5

    def evaluate(self, points_angstrom, k1, bands1):
        bands = list(bands1)
        self.select_grid((k1, b) for b in bands)
        c = self.coefficients[k1-1][:, np.array(bands, int)-1]
        return self.contract(points_angstrom, c, np.tile(self.structure.kpoints[k1-1], (len(bands), 1)))

    def tiles(self, size=2048):
        if not 1 <= size <= 8192:
            raise ValueError("Invalid NAO tile budget.")
        for start in range(0, math.prod(self.shape), size):
            ids = np.arange(start, min(start+size, math.prod(self.shape)))
            points = np.array(np.unravel_index(ids, self.shape)).T @ self.spacing
            yield slice(start, start+len(ids)), self.origin+points

    def iter_linear_combinations(self, k1, bands1, coefficients, *, tile_size=2048):
        bands = list(bands1)
        self.select_grid((k1, b) for b in bands)
        columns = np.asarray(coefficients, complex)
        if columns.ndim == 1:
            columns = columns[:, None]
        if columns.ndim != 2 or not columns.size or len(columns) != len(bands) or not np.isfinite(columns).all():
            raise ValueError("Invalid NAO linear combinations.")
        vectors = self.coefficients[k1-1][:, np.array(bands)-1] @ columns
        points = np.tile(self.structure.kpoints[k1-1], (vectors.shape[1], 1))
        for ids, xyz in self.tiles(tile_size):
            yield ids, self.contract(xyz, vectors, points)

    def orbital_norms(self, bands):
        """Use supplied overlap evidence or independently integrate active MOs."""
        bands = list(bands)
        c = self.coefficients
        nk = len(c)
        self.select_grid((k+1, b) for k in range(nk) for b in bands)
        if self.overlap_error is not None:
            return self._metric_norms[:, np.array(bands)-1]
        norms = np.zeros((nk, len(bands)))
        for start in range(0, norms.size, 128):
            ids = np.arange(start, min(start+128, norms.size))
            k, j = np.unravel_index(ids, norms.shape)
            vectors = c[k, :, np.array(bands)[j]-1].T
            for _, xyz in self.tiles():
                values = self.contract(xyz, vectors, self.structure.kpoints[k])
                norms[k, j] += (np.abs(values)**2).sum(0)*self.voxel_volume
        return norms

    def read_orbital(self, k, band):
        if math.prod(self.shape)*16 > 64 << 20:
            raise ValueError("Orbital exceeds memory budget. Use tiled evaluation.")
        grid = np.empty(self.shape, complex)
        for ids, values in self.iter_linear_combinations(k, [band], [1]):
            grid.flat[ids] = values[:, 0]
        return grid, float(np.vdot(grid, grid).real*self.voxel_volume)


def _shape(values):
    a = np.asarray(values)
    if a.shape != (3,) or a.dtype.kind not in "iu" or min(a) < 1:
        raise ValueError("Require three positive grid or mesh sizes.")
    return tuple(map(int, a))
