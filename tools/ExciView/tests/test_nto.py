"""Independent direct-sum, real-space and gauge checks for NTOs."""

import subprocess
import sys
import unittest
from unittest.mock import patch

import numpy as np

from exciview.analysis import nto
from test_conditional import _MemoryStore, _state


def close(actual, expected, tol=1e-14):
    np.testing.assert_allclose(actual, expected, atol=tol, rtol=0)


class NaturalOrbitals(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(9231)

    def complex(self, shape):
        return self.rng.normal(size=shape) + 1j*self.rng.normal(size=shape)

    def test_gamma_rank_and_direct_sum(self):
        real = nto.decompose(np.array([[3, 0], [0, 4]], dtype=np.float32))
        self.assertEqual(real.sigma.dtype, np.float64)
        close(real.sigma, [[4, 3]])
        self.assertAlmostEqual(real.participation, 25**2/(16**2 + 9**2))
        rank_one = nto.decompose(np.outer([1, 1j, 2], [1, -1j]))
        self.assertAlmostEqual(rank_one.participation, 1.)
        blocks = self.complex((3, 2, 3)) / 8
        blocks[1] = 0
        x = blocks[[2, 0, 1]]
        result = nto.decompose(x)
        close(result.k_indices, [0, 1, 2])
        close(result.sigma[0], nto.decompose(blocks[2]).sigma[0])
        close(result.weights[2], [0, 0])
        self.assertEqual(result.tie_groups, ((2, 0, 2),))
        with self.assertRaisesRegex(ValueError, "zero-weight"):
            next(nto.iter_fields(result, None, v_start=1, c_start=3, pairs=[(2, 0)]))
        dense = np.zeros((6, 9), complex)
        for k, block in enumerate(x):
            dense[2*k:2*k+2, 3*k:3*k+3] = block
        close(np.sort(result.sigma.ravel())[::-1], np.linalg.svd(dense, compute_uv=False))
        close(result.weights.sum(), np.vdot(x, x).real)

    def test_conventions_and_complex_reconstruction(self):
        x = self.complex((1, 3, 5))
        x /= np.linalg.norm(x)
        valence, conduction = np.split(np.linalg.qr(self.complex((10, 8)))[0], [3], axis=1)
        direct = valence.conj() @ x[0] @ conduction.T
        for convention, raw in (("pv_conj_pc", x.conj()), ("pv_pc_conj", x)):
            state = _state((1, 1, 1), raw, convention=convention)
            with patch.object(state, "canonical_x_coefficients",
                              wraps=state.canonical_x_coefficients) as accessor:
                result = nto.from_state(state)
                accessor.assert_called_once_with()
            h, e = result.hole[0], result.electron[0]
            close(((valence @ h).conj() * result.sigma[0]) @ (conduction @ e).T, direct)
            wrong = ((valence @ h.conj()).conj() * result.sigma[0]) @ (conduction @ e.conj()).T
            self.assertGreater(np.linalg.norm(wrong - direct), 0.1)

    def test_phases_and_exact_marginals(self):
        x = self.complex((3, 2, 3))
        x /= np.linalg.norm(x)
        orbitals = np.linalg.qr(self.complex((3, 24, 5)))[0]
        phase = np.exp(1j*self.rng.uniform(-np.pi, np.pi, (3, 5)))
        rotated = x * phase[:, :2, None] * phase[:, None, 2:].conj()
        kwargs = dict(v_start=1, c_start=3)
        references = []
        for matrix, basis in ((x, orbitals), (rotated, orbitals * phase[:, None])):
            store = _MemoryStore(basis.transpose(0, 2, 1).reshape(3, 5, 4, 3, 2))
            result = nto.decompose(matrix)
            h = basis[:, :, :2] @ result.hole
            e = basis[:, :, 2:] @ result.electron
            product = e[:, :, None, :] * h[:, None, :, :].conj()
            references.append((result.weights, result.participation, abs(h)**2, abs(e)**2, product))
            fields = list(nto.iter_fields(result, store, pairs=[(2, 1), (0, 0)], **kwargs))
            self.assertEqual([(k, i) for k, i, *_ in fields], [(2, 1), (0, 0)])
            for k, i, hole, electron in fields:
                close(hole.ravel(), abs(h[k, :, i])**2)
                close(electron.ravel(), abs(e[k, :, i])**2)
            for source in (result, matrix):
                hole, electron = nto.coherent_marginals(source, store, **kwargs)
                close(hole.ravel(), (abs(orbitals[:, :, :2].conj() @ x)**2).sum(axis=(0, 2)))
                close(electron.ravel(), (abs(orbitals[:, :, 2:] @ x.transpose(0, 2, 1))**2)
                      .sum(axis=(0, 2)))
                close([hole.sum(), electron.sum()], [1, 1])
        for a, b in zip(*references):
            close(a, b, 1e-13)

    def test_tied_subspace_under_band_rotations(self):
        x = np.diag([2., 2., 1.])
        v, c = (np.linalg.qr(self.complex((3, 3)))[0] for _ in range(2))
        result = nto.decompose(v.T @ x @ c.conj())
        self.assertEqual(result.tie_groups, ((0, 0, 2),))
        for columns in (v @ result.hole[0], c @ result.electron[0]):
            tied = columns[:, :2]
            close(tied @ tied.conj().T, np.diag([1, 1, 0]))
            close((abs(tied)**2).sum(axis=1), [1, 1, 0])

    def test_multiple_batches_preserve_small_weights(self):
        sigma = np.linspace(1., .1, 10)
        sigma[-1] = 1e-8
        sigma[1] = np.nextafter(1., 0.)
        result = nto.decompose(np.diag(sigma))
        self.assertEqual(result.tie_groups, ((0, 0, 2),))
        store = _MemoryStore(np.eye(20).reshape(1, 20, 5, 2, 2))
        hole, electron = nto.coherent_marginals(result, store, v_start=1, c_start=11)
        np.testing.assert_allclose(hole.ravel()[:10], sigma**2, rtol=1e-14, atol=0)
        np.testing.assert_allclose(electron.ravel()[10:], sigma**2, rtol=1e-14, atol=0)

    def test_virtual_interference(self):
        rows = np.array([[0, 0, 1], [1, 1, 0], [1, -1, 0]], float)
        rows[1:] /= np.sqrt(2)
        store = _MemoryStore(rows.reshape(1, 3, 3, 1, 1))
        x = np.array([[1., 1.]])
        for source in (x, nto.decompose(x)):
            hole, electron = nto.coherent_marginals(source, store, v_start=1, c_start=2)
            close(hole.ravel(), [0, 0, 2])
            close(electron.ravel(), [2, 0, 0])
            close(abs(x[0])**2 @ (rows[1:]**2), [1, 1, 0])

    def test_invalid_inputs_and_gauge(self):
        for bad in ([], [1], [[0]], [[np.nan]], [[np.inf]], [["1"]], [[True]],
                    np.zeros((1, 0, 1)), np.ones((1, 1, 1, 1))):
            with self.assertRaises(ValueError):
                nto.decompose(bad)
        x = np.ones((1, 1, 1))
        state = _state((1, 1, 1), x, np.zeros_like(x))
        for mode in ("full", "tda"):
            state.bse_approximation = mode
            with self.assertRaises(ValueError):
                nto.from_state(state)
        state.coefficients_y = None
        state.coefficients = x * 2
        with self.assertRaisesRegex(ValueError, "normalization"):
            nto.from_state(state)
        state.coefficients = x
        for gauge in ("first_k", "unknown"):
            state.wavefunction_gauge = gauge
            result = nto.from_state(state)
            with self.assertRaisesRegex(ValueError, "native"):
                next(nto.iter_fields(result, None, v_start=1, c_start=2))
            with self.assertRaisesRegex(ValueError, "native"):
                nto.coherent_marginals(result, None, v_start=1, c_start=2)

    def test_clean_import(self):
        subprocess.run([sys.executable, "-c", """
import sys
blocked = {'ase', 'scipy', 'matplotlib'}
class Trap:
    def find_spec(self, fullname, *args):
        assert fullname.split('.')[0] not in blocked, fullname
sys.meta_path.insert(0, Trap())
import exciview.analysis.nto
assert blocked.isdisjoint(sys.modules)
assert exciview.analysis.nto.decompose([[1]]).norm2 == 1
"""], check=True)
