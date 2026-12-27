"""Small, independent v0 producer writers for the ABACUS tests."""

import struct
import tempfile
import unittest
from pathlib import Path

import numpy as np


CELL = np.array([[8., 1., 0.], [0., 6., 1.], [1., 0., 6.]])
POINTS = np.array([[0., 0., 0.], [1/3, 0., 0.], [2/3, 0., 0.]])
C = np.array([[0.6, 0.8j], [0.8, -0.6j]])
X = np.array([0, 0.6, 0.8j])


def write_full_bse(root, x, y, spin="singlet"):
    """Write one full-precision state on the scalar three-point mesh."""
    _, nv, nc = x.shape
    control = root/"libbse.in"
    control.write_text(
        f"nocc {nv}\nnvirt {nc}\ninput_dir .\noutput_dir .\ninput_format librpa\n"
        f"bse_nstates 1\nbse_spin_types {spin}\nbse_tda full\n"
        "bse_use_fine_kgrid 0\nwavefunction_gauge native\n")
    (root/"bz_sampling_out").write_text("3 1 1\n3\n"+"".join(
        f"{i+1} {1/3} {k} 0 0\n" for i, k in enumerate(POINTS[:, 0])))
    (root/f"Excitation_Energy_full_{spin}.dat").write_text(".2\n")
    for part, block in (("X", x), ("Y", y)):
        row = " ".join(f"({z.real},{z.imag})" for z in block.flat)
        (root/f"Excitation_Amplitude_full_{part}_{spin}_0.dat").write_text(row+"\n")
    return control


def rows(values):
    return "".join(" ".join(f"{v:.9f}" for v in row)+"\n" for row in values)


def structure(path, points=POINTS):
    reciprocal = 2*np.pi*np.linalg.inv(CELL).T
    path.write_text(rows(CELL)+rows(reciprocal)+"2\n0 0 0 1\n1 2 3 2\n3 1 1\n"
                    + rows(points @ reciprocal)+"1\n2\n3\n")


class Fixture(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.stru = self.root/"stru_out.txt"
        structure(self.stru)
        self.bands = self.root/"band_out"
        self.ks = self.root/"KS_eigenvector_0.txt"
        self.qp = self.root/"energy_qp"
        self.scf = self.root/"scf.log"
        self.wf = self.root/"get_wf.log"
        band = "3\n1\n2\n2\n0\n"
        ks = ""
        qp = "  state     occ_num        e_gs(Ha)        e_qp(Ha)\n" + "-"*99+"\n"
        log = "symmetry -1\nnspin 1\nkpar 1\nKPOINTS DIRECT_X DIRECT_Y DIRECT_Z WEIGHT\n"
        for k, point in enumerate(POINTS, 1):
            log += f"{k} {point[0]:.8f} 0 0 0.3333\n"
            band += f"{k} 1\n1 2 -0.5 -13.6057\n2 0 0.5 13.6057\n"
            ks += f"{k}\n" + "".join(f"{z.real} {z.imag}\n" for z in C.flat)
            qp += (f"K_point {k} : {point[0]%1:.4f} 0.0000 0.0000\n-----\n"
                   "1 2 -5.0000000000E-01 -0.7\n2 0 5.0000000000E-01 0.8\n-----\n")
            xyz = point @ np.linalg.inv(CELL).T * 8
            binary = struct.pack("<i3dii", k, *xyz, 2, 2)
            for b in range(2):
                binary += struct.pack("<idd", b+1, 2*b-1, (2-2*b)/3)
                binary += C[:, b].astype("<c16").tobytes()
            (self.root/f"wfk{k}_nao.dat").write_bytes(binary)
        self.bands.write_text(band)
        self.ks.write_text(ks)
        self.qp.write_text(qp)
        self.scf.write_text(log)
        self.wf.write_text(log)
