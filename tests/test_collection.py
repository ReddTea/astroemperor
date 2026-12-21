"""Cross-run selection, compact reads and physical labels."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import h5py
import matplotlib.pyplot as plt
import numpy as np

import astroemperor as emp
from astroemperor.result_storage import FORMAT, VERSION, _write_json


class CollectionTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.addCleanup(plt.close, 'all')
        self.root = Path(tmp.name)

    def model(self, target, run, k, bic, z, *, joint=False, metallicity=None):
        folder = self.root / target / f'run_{run}' / f'k{k}' / 'restore'
        folder.mkdir(parents=True)
        params = []
        for i in range(1, k + 1):
            for key, value in [('Period', 20 * i), ('Amplitude', 3.), ('Eccentricity', .2),
                               ('Mass' if joint else 'Minimum Mass', .15 * i)]:
                params.append(dict(name=f'{key} {i}', value=42, value_median=value))
        settings = dict(starmass=.8, stellar_metallicity=metallicity,
                        astrometry_mode='GDR4_HCAT' if joint else None)
        with h5py.File(folder / 'results.h5', 'w') as f:
            f.attrs.update(format=FORMAT, schema_version=VERSION)
            _write_json(f, 'metadata', dict(
                target=target, k=k, storage='standard', settings=settings, parameters=params,
                statistics=dict(BIC=bic, evidence=[z, .5] if z is not None else None)))
            # No collection operation should attempt to follow these links.
            for key in ('cold', 'history', 'rv', 'joint'):
                f[key] = h5py.ExternalLink('missing.h5', '/missing')
        return folder

    def test_deltas_filters_and_selection(self):
        self.model('A', 2, 1, 70, 2.)
        self.model('A', 10, 0, 100, -20.)
        self.model('A', 10, 1, 80, -15.)
        self.model('A', 10, 2, 81, -10., joint=True)
        self.model('B', 1, 0, 40, None)
        self.model('B', 1, 1, 50, -10.)
        self.model('C', 1, 0, 60, -50.)
        self.model('C', 1, 2, 30, -10.)
        collection = emp.Collection(self.root)
        table = collection.summary()
        self.assertEqual(len(table), 8)
        self.assertEqual(table.delta_logZ.notna().sum(), 2)
        self.assertEqual(table.delta_BIC.notna().sum(), 3)
        self.assertAlmostEqual(table.delta_logZ_err.dropna().iloc[0], np.sqrt(.5))
        good = collection.filter(delta_logZ=5).filter(delta_BIC=10)
        self.assertEqual(good.summary().k.tolist(), [1])
        self.assertEqual(good.summary().delta_BIC.item(), 20)
        self.assertEqual(good.summary().run.item(), 10)
        self.assertEqual(good.planets().mass_kind.tolist(), ['minimum'])
        self.assertEqual(collection.planets('bic').target.tolist(), ['A', 'C', 'C'])
        self.assertEqual(collection.filter(target='A').planets().period_days.tolist(),
                         [20, 40])
        self.assertEqual(len(collection.planets('all')), 7)
        self.assertTrue(collection.filter(delta_logZ=100).planets().empty)
        self.assertTrue(collection.filter(k=0).planets().empty)
        with self.assertRaisesRegex(ValueError, 'Missing logZ'):
            collection.planets()
        self.assertEqual(len(collection.summary()), 8)

    def test_legacy_does_not_open_backends_or_read_observations(self):
        folder = self.root / 'Old' / 'run_1' / 'k_1'
        (folder / 'tables').mkdir(parents=True)
        (folder / 'tables' / 'stats.dat').write_text('logZ\t-inf +- inf\nBIC \t50\n')
        (folder / 'tables' / 'chain_summary.dat').write_text(
            'Parameter\tMedian   \nPeriod 1\t3.2\nMinimum Mass 1\t0.41\nEccentricity 1\t0.02\n')
        (folder / 'restore' / 'backends').mkdir(parents=True)
        (folder / 'restore' / 'backends' / 'old_0.h5').touch()
        (folder / 'restore' / 'residuals.dat').write_text('not numeric')
        with patch('h5py.File', side_effect=AssertionError('opened backend')):
            sample = emp.Collection(self.root, strict=True)
        self.assertTrue(np.isnan(sample.summary().logZ.item()))
        self.assertAlmostEqual(sample.planets().mass_mjup.item(), .41)
        self.assertEqual(sample.planets().mass_kind.item(), 'minimum')
        with self.assertRaisesRegex(ValueError, 'metallicity'):
            sample.plot('mass_metallicity')

    def test_plot_and_host_metadata(self):
        self.model('A', 1, 1, 4., 1., metallicity=-.15)
        folder = self.model('B', 1, 1, 5., 2., joint=True)
        self.assertEqual(emp.Collection(folder / 'results.h5').summary().target.item(), 'B')
        sample = emp.Collection(self.root, metallicity={'B': .25})
        frame = sample.planets()
        self.assertEqual(frame.feh.tolist(), [-.15, .25])
        self.assertEqual(frame.mass_kind.tolist(), ['minimum', 'mass'])
        for name in ('period_mass', 'eccentricity_period', 'mass_metallicity', 'mass_distribution'):
            path = self.root / f'{name}.png'
            fig = sample.plot(name, output=path, dpi=45)
            self.assertGreater(path.stat().st_size, 1000)
            self.assertEqual(len(fig.axes[0].get_legend().get_texts()), 2)
            plt.close(fig)

    def test_bad_snapshot_is_reported_not_replaced_by_legacy(self):
        self.model('A', 1, 0, 10., None)
        bad = self.model('B', 1, 1, 5., None)
        with h5py.File(bad / 'results.h5', 'r+') as f:
            f.attrs['schema_version'] = VERSION + 1
        with self.assertWarnsRegex(UserWarning, 'Skipped 1'):
            sample = emp.Collection(self.root)
        self.assertIn(bad.parent.resolve(), sample.issues)
        self.assertEqual(sample.summary().target.item(), 'A')
        with self.assertRaisesRegex(ValueError, 'schema version'):
            emp.Collection(self.root, strict=True)
