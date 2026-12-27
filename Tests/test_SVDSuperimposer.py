# Copyright 2017 by Maximilian Greil.  All rights reserved.
# This code is part of the Biopython distribution and governed by its
# license.  Please see the LICENSE file that should have been included
# as part of this package.

"""Tests for SVDSuperimposer module."""

import unittest

try:
    from numpy import around
    from numpy import array
    from numpy import array_equal
    from numpy import asfortranarray
    from numpy import dot  # missing in old PyPy's micronumpy
    from numpy import float32
    from numpy import float64
    from numpy import int8
    from numpy import ma
    from numpy import nan
    from numpy import zeros
    from numpy.linalg import det  # Missing in PyPy 2.0 numpypy
    from numpy.linalg import svd  # Missing in PyPy 2.0 numpypy
    from numpy.random import default_rng
except ImportError:
    from Bio import MissingPythonDependencyError

    raise MissingPythonDependencyError(
        "Install NumPy if you want to use Bio.SVDSuperimposer."
    ) from None

from Bio.SVDSuperimposer import SVDSuperimposer
from Bio.SVDSuperimposer import _sum_rows


class SVDSuperimposerTest(unittest.TestCase):
    def setUp(self):
        self.x = array(
            [
                [51.65, -1.90, 50.07],
                [50.40, -1.23, 50.65],
                [50.68, -0.04, 51.54],
                [50.22, -0.02, 52.85],
            ]
        )

        self.y = array(
            [
                [51.30, -2.99, 46.54],
                [51.09, -1.88, 47.58],
                [52.36, -1.20, 48.03],
                [52.71, -1.18, 49.38],
            ]
        )

        self.sup = SVDSuperimposer()
        self.sup.set(self.x, self.y)

    def test_get_init_rms(self):
        x = array([[1.19, 1.28, 1.37], [1.46, 1.55, 1.64], [1.73, 1.82, 1.91]])
        y = array([[1.91, 1.82, 1.73], [1.64, 1.55, 1.46], [1.37, 1.28, 1.19]])
        self.sup.set(x, y)
        self.assertIsNone(self.sup.init_rms)
        self.assertAlmostEqual(self.sup.get_init_rms(), 0.8049844719)

    def test_set_shape_mismatch(self):
        with self.assertRaisesRegex(ValueError, "Coordinate number/dimension mismatch"):
            self.sup.set(self.x, self.y[:3])
        with self.assertRaisesRegex(ValueError, "Coordinate number/dimension mismatch"):
            self.sup.set(self.x[:, :2], self.y[:, :2])

    def test_oldTest(self):
        self.assertTrue(
            array_equal(
                around(self.sup.reference_coords, decimals=3),
                around(self.x, decimals=3),
            )
        )
        self.assertTrue(
            array_equal(around(self.sup.coords, decimals=3), around(self.y, decimals=3))
        )
        self.assertIsNone(self.sup.rot)
        self.assertIsNone(self.sup.tran)
        self.assertIsNone(self.sup.rms)
        self.assertIsNone(self.sup.init_rms)

        self.sup.run()
        self.assertTrue(
            array_equal(
                around(self.sup.reference_coords, decimals=3),
                around(self.x, decimals=3),
            )
        )
        self.assertTrue(
            array_equal(around(self.sup.coords, decimals=3), around(self.y, decimals=3))
        )
        rot = array(
            [
                [0.68304983, 0.53664371, 0.49543563],
                [-0.52277295, 0.83293229, -0.18147242],
                [-0.51005037, -0.13504564, 0.84947707],
            ]
        )
        tran = array([38.78608157, -20.65451334, -15.42227366])
        self.assertTrue(
            array_equal(around(self.sup.rot, decimals=3), around(rot, decimals=3))
        )
        self.assertTrue(
            array_equal(around(self.sup.tran, decimals=3), around(tran, decimals=3))
        )
        self.assertIsNone(self.sup.rms)
        self.assertIsNone(self.sup.init_rms)

        self.assertAlmostEqual(self.sup.get_rms(), 0.00304266526014)

        rot_get, tran_get = self.sup.get_rotran()
        self.assertTrue(
            array_equal(around(rot_get, decimals=3), around(rot, decimals=3))
        )
        self.assertTrue(
            array_equal(around(tran_get, decimals=3), around(tran, decimals=3))
        )

        y_on_x1 = dot(self.y, rot) + tran
        y_x_solution = array(
            [
                [5.16518846e01, -1.90018270e00, 5.00708397e01],
                [5.03977138e01, -1.22877050e00, 5.06488200e01],
                [5.06801788e01, -4.16095666e-02, 5.15368866e01],
                [5.02202228e01, -1.94372374e-02, 5.28534537e01],
            ]
        )
        self.assertTrue(
            array_equal(around(y_on_x1, decimals=3), around(y_x_solution, decimals=3))
        )

        y_on_x2 = self.sup.get_transformed()
        self.assertTrue(
            array_equal(around(y_on_x2, decimals=3), around(y_x_solution, decimals=3))
        )

    def test_sum_rows(self):
        """Rows are added in order, exactly as the built-in sum adds them."""
        coords = default_rng(1).normal(size=(1000, 3)) * 50
        for dtype in (float32, float64):
            x = coords.astype(dtype)
            for name, y in (
                ("C order", x),
                ("Fortran order", asfortranarray(x)),
                ("reversed", x[::-1]),
                ("one row", x[:1]),
                ("negative zeros", -zeros((4, 3), dtype)),
            ):
                with self.subTest(dtype=dtype.__name__, layout=name):
                    result = _sum_rows(y)
                    self.assertEqual(result.dtype, sum(y).dtype)
                    self.assertEqual(result.tobytes(), sum(y).tobytes())

    def test_sum_rows_other_types(self):
        """Arrays that np.sum treats differently give what they always gave."""
        x = array([[100, 1, 2], [100, 3, 4]], dtype=int8)
        self.assertEqual(_sum_rows(x).dtype, int8)
        self.assertEqual(_sum_rows(x).tolist(), [-56, 4, 6])
        x = ma.masked_invalid(array([[1.0, nan, 2.0], [3.0, 4.0, 5.0]]))
        self.assertEqual(_sum_rows(x).tolist(), [4.0, None, 7.0])
        sup = SVDSuperimposer()
        sup.set(zeros((0, 3)), zeros((0, 3)))
        with self.assertRaises(ZeroDivisionError):
            sup.run()


if __name__ == "__main__":
    runner = unittest.TextTestRunner(verbosity=2)
    unittest.main(testRunner=runner)
