import os
import struct

import numpy as np

from abacus_fixture import C, Fixture, POINTS, structure
from exciview.io.abacus import read_stru_out
from exciview.io.abacus_binding import (
    check_bloch_seam, read_abacus_nao_binary, validate_energy_qp_strict,
    validate_k_binding, validate_ks_nao_identity,
)


class BindingTests(Fixture):
    def g0(self):
        return validate_k_binding(self.stru, self.scf, self.wf, self.root, 8.)

    def test_g0_signed_and_positive_representatives(self):
        self.assertLess(self.g0()["max_fractional_error"], 1e-12)
        points = POINTS.copy()
        points[2, 0] -= 1
        structure(self.stru, points)
        self.assertEqual(read_stru_out(self.stru).kpoints[2, 0], -1/3)
        with self.assertRaises(ValueError):
            self.g0()

    def test_m1_same_ids_changed_or_swapped_k(self):
        original = self.wf.read_text()
        for bad in (original.replace("0.33333333", "q").replace("0.66666667", "0.33333333")
                    .replace("q", "0.66666667"), original.replace("0.66666667", "-0.33333333"),
                    original.replace("0.3333\n", "0.32\n", 1), original.replace("-1", "0"),
                    original.replace("kpar 1", "kpar 2"), original.replace("KPOINTS", "OTHER")):
            with self.subTest(log=bad), self.assertRaises(ValueError):
                self.wf.write_text(bad)
                self.g0()
        self.wf.write_text(original)
        path = self.root/"wfk2_nao.dat"
        data = path.read_bytes()
        path.write_bytes(data[:4]+struct.pack("<d", 0.)+data[12:])
        with self.assertRaisesRegex(ValueError, "ordinal 2"):
            self.g0()

    def test_structure_failures(self):
        original = self.stru.read_text()
        for bad in (original[:-2], original.replace("1\n2\n3\n", "1\n3\n2\n"),
                    original.replace("8.000000000", "9.000000000", 1)):
            with self.assertRaises(ValueError):
                self.stru.write_text(bad)
                read_stru_out(self.stru)
        for delta in (1/6, 1/3):
            points = POINTS.copy()
            points[1, 0] += delta
            structure(self.stru, points)
            with self.assertRaises(ValueError):
                read_stru_out(self.stru)

    def g1(self):
        return validate_ks_nao_identity(self.ks, self.root, self.bands,
                                        overlaps=np.tile(np.eye(2), (3, 1, 1)))

    def test_identity_and_no_phase_fitting(self):
        self.assertEqual(self.g1()["max_error"], 0.)
        path = self.root/"wfk2_nao.dat"
        data = path.read_bytes()
        self.assertEqual(len(data), 36+2*(20+16*2))
        np.testing.assert_array_equal(read_abacus_nao_binary(path).coefficients, C)
        for altered in (C.T, C*np.exp(0.23j), C.conj()):
            bad = bytearray(data)
            for b in range(2):
                start = 56+b*52
                bad[start:start+32] = altered[:, b].astype("<c16").tobytes()
            path.write_bytes(bad)
            with self.assertRaisesRegex(ValueError, "coefficient mismatch"):
                self.g1()

    def test_binary_integrity_and_band_binding(self):
        path = self.root/"wfk1_nao.dat"
        data = path.read_bytes()
        for bad in (data[:35], data[:-1], data+b"0", data[:28]+struct.pack("<ii", 3, 1)+data[36:],
                    data[:36]+struct.pack("<i", 2)+data[40:], data[:40]+bytes(8)+data[48:],
                    data[:48]+bytes(8)+data[56:], data[:56]+struct.pack("<d", np.nan)+data[64:]):
            path.write_bytes(bad)
            with self.assertRaises(ValueError):
                self.g1()

    def test_seam_sign_and_independent_points(self):
        f = np.arange(48)[:, None, None]/48
        u = (1+0.25j*np.exp(2j*np.pi*f))*np.ones((1, 8, 8))
        for k in (1/3, 2/3, -1/3):
            psi = u*np.exp(2j*np.pi*k*f)
            image = (1+.25j)*np.exp(2j*np.pi*k)
            correct = check_bloch_seam(psi, [k, 0, 0], points=[[48, 0, 0, image.real, image.imag]])
            wrong = check_bloch_seam(psi, [-k, 0, 0], threshold=3)
            self.assertGreater(wrong["face_errors"][0], max(.1, 10*correct["face_errors"][0]))
            with self.assertRaises(ValueError):
                check_bloch_seam(psi, [-k, 0, 0])
            with self.assertRaises(ValueError):
                check_bloch_seam(psi, [k, 0, 0], points=[[0, 0, 0, 1, -.25]])

    def check_qp(self, **options):
        return validate_energy_qp_strict(self.qp, self.bands, POINTS, nocc=1, nvirt=1, **options)

    def test_qp_window_and_freshness(self):
        self.qp.write_text(self.qp.read_text().replace("0.6667", "-0.3333"))
        self.assertEqual(self.check_qp(), dict(h=1, v_start=1, c_start=2))
        os.utime(self.qp, (1, 1))
        for options in (dict(v_start=2), dict(c_start=1), dict(ncore=1), dict(newer_than=self.bands)):
            with self.assertRaises(ValueError):
                self.check_qp(**options)

    def test_qp_no_silent_skips_or_metal(self):
        original = self.qp.read_text()
        for old, new in (("2 0 5", "3 0 5"), ("2 0 5", "1 0 5"), ("1 2 -5", "2 2 -5"),
                         ("-0.7", "NaN"), ("-0.7", "bad\nignored"), ("2 0 5", "2 0 6"),
                         ("0.6667", "0.3333"), ("K_point 2", "K_point 1"), ("-----", "junk")):
            self.qp.write_text(original.replace(old, new, 1))
            with self.subTest(new=new), self.assertRaises(ValueError):
                self.check_qp()
        self.qp.write_text(original)
        self.bands.write_text(self.bands.read_text().replace("1 2 -0.5", "1 1.000000000044 -0.5")
                              .replace("2 0 0.5", "2 0.999999999956 0.5"))
        with self.assertRaisesRegex(ValueError, "insulating"):
            self.check_qp()


    def test_qp_subset_with_core_and_extra_virtual(self):
        self.bands.write_text("3\n1\n4\n4\n0\n"+"".join(
            f"{k} 1\n1 2 -1 -27.2114\n2 2 -0.5 -13.6057\n3 0 0.5 13.6057\n4 0 1 27.2114\n"
            for k in (1, 2, 3)))
        qp = self.qp.read_text().replace("1 2 -5", "2 2 -5").replace("2 0 5", "3 0 5")
        self.qp.write_text(qp)
        self.assertEqual(self.check_qp(ncore=1), dict(h=2, v_start=2, c_start=3))
        with self.assertRaises(ValueError):
            self.check_qp(ncore=1, nstates=3)
        rows = qp.splitlines()
        rows[4], rows[5] = rows[5], rows[4]
        self.qp.write_text("\n".join(rows))
        with self.assertRaises(ValueError):
            self.check_qp(ncore=1)

    def test_ks_text_and_overlap_integrity(self):
        original = self.ks.read_text()
        for altered in (original+"0 0\n", original.replace("0.6 0.0", "nan 0", 1), original[2:]):
            self.ks.write_text(altered)
            with self.assertRaises(ValueError):
                self.g1()
        self.ks.write_text(original)
        with self.assertRaisesRegex(ValueError, "C†SC"):
            validate_ks_nao_identity(self.ks, self.root, self.bands, overlaps=np.zeros((3, 2, 2)))
