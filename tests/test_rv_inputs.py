"""Regression checks for RV instrument files, including single measurements.

Run with ``python -m unittest discover -s tests -p 'test_rv_inputs.py'``.
"""

from pathlib import Path
import tempfile
import unittest

import numpy as np

from astroemperor.qol_utils import DataWrapper


class RVInputTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.base = Path(temporary.name)
        self.rv_directory = self.base / 'datafiles' / 'target' / 'RV'
        self.rv_directory.mkdir(parents=True)

    def write_rvs(self, name, rows):
        np.savetxt(self.rv_directory / name, rows, header='BJD RV eRV')

    def load(self):
        return DataWrapper('target', read_loc=str(self.base) + '/', include=['RV'])

    def test_single_measurement_is_one_row_and_preserves_time_and_uncertainty(self):
        self.write_rvs('target_single.vels', [[2457001.25, 12.5, 0.75]])

        wrapper = self.load()
        rv = wrapper['RV']
        self.assertTrue(rv['use'])
        self.assertEqual(rv['ndata'], [1])
        self.assertEqual(rv['ncols'], [3])
        self.assertEqual(rv['nsai'], [0])
        self.assertEqual(rv['data'][0].shape, (1, 4))
        np.testing.assert_allclose(rv['data'][0].iloc[0],
                                   [2457001.25, 0.0, 0.75, 1])

    def test_singleton_and_multirow_instruments_keep_all_measurements_and_flags(self):
        self.write_rvs('a_multi.vels', [
            [2457002.0, 9.0, 0.5],
            [2457003.0, 12.0, 0.6],
            [2457004.0, 15.0, 0.7],
        ])
        self.write_rvs('b_single.vels', [[2457001.0, -8.0, 1.25]])

        wrapper = self.load()
        rv = wrapper['RV']
        self.assertEqual(rv['ndata'], [3, 1])
        self.assertEqual(rv['ncols'], [3, 3])
        self.assertEqual(rv['nsai'], [0, 0])
        self.assertEqual(rv['labels'], ['a_multi.vels', 'b_single.vels'])
        combined = wrapper.get_data__()
        np.testing.assert_allclose(combined['BJD'], [0.0, 1.0, 2.0, 3.0])
        np.testing.assert_allclose(combined['RV'], [0.0, -3.0, 0.0, 3.0])
        np.testing.assert_allclose(combined['eRV'], [1.25, 0.5, 0.6, 0.7])
        np.testing.assert_array_equal(combined['Flag'], [2, 1, 1, 1])

    def test_multirow_activity_columns_keep_existing_normalization(self):
        self.write_rvs('activity.vels', [
            [2457001.0, 9.0, 0.5, 2.0],
            [2457002.0, 12.0, 0.6, 3.0],
            [2457003.0, 15.0, 0.7, 4.0],
        ])

        rv = self.load()['RV']
        self.assertEqual(rv['ndata'], [3])
        self.assertEqual(rv['ncols'], [4])
        self.assertEqual(rv['nsai'], [1])
        np.testing.assert_allclose(rv['data'][0]['Staract 1 0'], [-3.0, 0.0, 3.0])
        np.testing.assert_allclose(rv['data'][0]['eRV'], [0.5, 0.6, 0.7])

    def test_files_with_fewer_than_three_columns_still_raise(self):
        for content in ('2457001.0\n', '2457001.0 5.0\n',
                        '2457001.0\n2457002.0\n'):
            with self.subTest(content=content):
                (self.rv_directory / 'invalid.vels').write_text(content)
                with self.assertRaises(ValueError):
                    self.load()

    def test_nonnumeric_measurements_still_raise(self):
        (self.rv_directory / 'invalid.vels').write_text('2457001.0 invalid 0.5\n')
        with self.assertRaises(ValueError):
            self.load()


if __name__ == '__main__':
    unittest.main()
