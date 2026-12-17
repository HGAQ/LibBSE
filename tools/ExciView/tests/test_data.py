import unittest

import numpy as np

from exciview import ExcitonState, KPoint


class StateDataTests(unittest.TestCase):
    def test_aims_index_is_one_based(self):
        for index in (0, 4):
            point = KPoint(index, (0.0, 0.0, 0.0), 1.0)
            self.assertEqual(point.aims_index, index + 1)

    @staticmethod
    def weighted_state():
        state = ExcitonState(0, nk=2, nv=2, nc=3, nk_grid=(2, 1, 1))
        state.weights = np.arange(1, 13).reshape(2, 2, 3) / 78
        return state

    def test_hole_weights_sum_conduction_bands(self):
        state = self.weighted_state()
        np.testing.assert_allclose(
            state.get_hole_weights(), np.array([[6, 15], [24, 33]]) / 78
        )

    def test_electron_weights_sum_valence_bands(self):
        state = self.weighted_state()
        np.testing.assert_allclose(
            state.get_electron_weights(), np.array([[5, 7, 9], [17, 19, 21]]) / 78
        )
