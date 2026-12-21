"""Parity, failure modes and storage contracts for the offline sampling tab."""
import json
from pathlib import Path
import re
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import h5py
from matplotlib import colormaps
from matplotlib.colors import to_hex
import numpy as np
from reddemcee.utils import get_ss, get_ti

import astroemperor as emp
from astroemperor.evidence_diagnostics import (
    evidence_summary, reduce_temperatures, save_evidence_series,
)
from astroemperor.result_storage import FORMAT, VERSION, _write_json
from astroemperor.sampling_diagnostics import _ladder, rank_split_rhat


class SamplingTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()
        self.rng = np.random.default_rng(761)
        self.n = 96
        self.betas = np.repeat(np.array([[1.], [.42], [.12], [.015], [0.]]), self.n, axis=1)
        self.likes = self.rng.normal(-51, 7, (5, self.n, 8))
        self.chain = self.rng.normal(size=(self.n, 8, 2))

    def backends(self, folder):
        folder.mkdir(parents=True, exist_ok=True)
        for i, rows in enumerate(self.likes):
            with h5py.File(folder / f'pt_{i}.h5', 'w') as f:
                g = f.create_group('mcmc')
                g.attrs['iteration'] = self.n
                g['log_like'] = rows
                g['beta_history'] = self.betas[i]
                if i == 0:
                    g['chain'] = self.chain

    def snapshot(self, run, seed, level='standard', shift=0, evidence=True):
        folder = self.root / f'run_{run}' / 'k0' / 'restore'
        self.backends(folder / 'backends')
        sim = SimpleNamespace(backend_name='pt', switch_evidence=evidence,
                              _backend_path=lambda suffix: folder / 'backends' / ('pt'+suffix))
        meta = dict(storage=level, target='Example', engine='reddemcee', k=0,
                    settings=dict(engine_config=dict(seed=seed)), free_names=['A', 'B'],
                    parameters=[dict(name='A'), dict(name='B')], discard=16, thin=2,
                    statistics={'evidence': [-50., .3]}, evidence_estimator='ss')
        with h5py.File(folder / 'results.h5', 'w') as f:
            f.attrs.update(format=FORMAT, schema_version=VERSION)
            if level != 'light':
                f['history/betas'] = self.betas
                f['history/tsw'] = np.tile([.1, .2, .3, .4], (self.n//2, 1))
                f['history/smd'] = np.ones((self.n//2, 4))
                f['cold/chain'] = self.chain + shift
                f['cold/log_like'] = self.likes[0]
                save_evidence_series(sim, f, self.betas)
            _write_json(f, 'metadata', meta)
        for path in (folder / 'backends').glob('*.h5'):
            path.unlink()
        return emp.restore(folder)

    def test_temperature_medians_and_colours_survive_cleanup(self):
        self.likes[-1, :, -1] = -1e6  # Mean differs sharply from the median.
        expected = np.median(self.likes, axis=2)
        palette = [to_hex(c) for c in colormaps['plasma'](np.linspace(0, .85, len(expected)))]
        for run, evidence in enumerate((True, False), 1):
            result = self.snapshot(run, 42, evidence=evidence)
            np.testing.assert_array_equal(result.history['median_log_like'], expected)
            ladder = result.sampling_diagnostics(burnin=.5, thin=3)['ladder']
            np.testing.assert_array_equal(ladder['median_log_like'], expected[:, ladder['steps']-1])
            self.assertEqual(ladder['steps'][0], 1)
            html = result.report(posterior_samples=0).read_text()
            payload = json.loads(re.search('id="payload">(.*?)</script>', html).group(1))
            saved = payload['runs'][0]['models'][0]['sampling']['ladder']
            self.assertEqual(saved['colors'], palette)
            np.testing.assert_array_equal(saved['median_log_like'], expected)
            with h5py.File(result.saveplace / 'restore' / 'results.h5') as f:
                self.assertEqual('evidence_series' in f, evidence)
        fig = result.plot('median_log_like', dpi=40)
        for i, line in enumerate(fig.axes[0].lines):
            np.testing.assert_array_equal(line.get_ydata(), expected[i])
            self.assertEqual(to_hex(line.get_color()), palette[i])
        for ax in result.plot('rates', dpi=40).axes:
            for i, line in enumerate(ax.lines):
                self.assertEqual(to_hex(line.get_color()), palette[i])

    def test_old_standards_do_not_invent_hot_medians(self):
        result = self.snapshot(1, 42)
        with h5py.File(result.saveplace / 'restore' / 'results.h5', 'a') as f:
            del f['history/median_log_like']
        old = emp.restore(result.saveplace)
        self.assertNotIn('median_log_like', old.available_plots)
        diag = old.sampling_diagnostics()
        self.assertNotIn('median_log_like', diag['ladder'])
        self.assertIn('ss', diag['evidence'])

    def test_compact_paths_match_reddemcee(self):
        self.backends(self.root)
        for fixed in (True, False):
            beta = self.betas if fixed else self.betas**self.rng.uniform(.8, 1.2, self.n)
            reduced = reduce_temperatures(self.root, 'pt', beta)
            sl = slice(17, self.n, 2)
            result = evidence_summary(beta, reduced, sl)
            self.assertEqual(result['fixed'], fixed)
            for key, estimator, col in [('ti', get_ti, 2), ('ss', get_ss, 1)]:
                value, error = estimator(beta[:, sl], self.likes[:, sl], fixed_ladder=fixed)
                self.assertAlmostEqual(result[key], value)
                self.assertAlmostEqual(result[key+'_intervals'].sum(), value)
                if fixed:
                    self.assertAlmostEqual(result[key+'_error'], error)
                else:
                    self.assertIsNone(result[key+'_error'])
                for step, *rest in result['path'][::8]:
                    cut = slice(17, step, 2)
                    prefix, _ = estimator(beta[:, cut], self.likes[:, cut], fixed_ladder=fixed)
                    self.assertAlmostEqual(rest[col-1], prefix)
                for pct, ss, ti, moving in result['sensitivity']:
                    cut = slice(self.n*pct//100+1, self.n, 2)
                    val, _ = estimator(beta[:, cut], self.likes[:, cut], fixed_ladder=fixed)
                    self.assertAlmostEqual(ss if key == 'ss' else ti, val)

    def test_restored_chain_still_supports_diagnostics_after_cleanup(self):
        result = self.snapshot(1, 42)
        with patch.object(result, 'get_chain', side_effect=AssertionError('full chain read')):
            d = result.sampling_diagnostics()
        self.assertEqual(d['cold']['retained'], 40)
        self.assertEqual(d['cold']['trace_steps'][0], 18)
        self.assertEqual(d['ladder']['tsw']['steps'][0], 2)
        self.assertIsNone(d['ladder']['last_change'])
        self.assertAlmostEqual(d['ladder']['swap_mean'], .25)
        self.assertAlmostEqual(d['ladder']['swap_sd'], np.std([.1,.2,.3,.4]))
        p = d['cold']['params'][0]
        np.testing.assert_allclose(p['traces'][0], self.chain[17::2, 0, 0])
        self.assertAlmostEqual(p['ess'], 40*8*2/p['tau'])
        sl = slice(24, self.n)
        custom = result.sampling_diagnostics(burnin=.25, thin=1)
        self.assertEqual((result.burnin, result.thin), (16, 2))
        self.assertAlmostEqual(custom['evidence']['ss'], get_ss(self.betas[:, sl], self.likes[:, sl])[0])
        short = result.sampling_diagnostics(burnin=self.n-1, thin=1)
        self.assertIn('reason', short['evidence'])
        self.assertTrue(short['cold']['params'][0]['short'])

    def test_moving_and_invalid_ladders_not_silently_repaired(self):
        self.betas[1, :48] = .8
        notes = []
        ladder = _ladder({'betas': self.betas}, self.n, 0, notes)
        self.assertEqual(ladder['last_change'], 49)
        self.assertAlmostEqual(ladder['drift'], np.log(.8/.42))
        self.assertTrue(any('production' in s for s in notes))
        self.assertIsNone(ladder['tsw'])
        self.betas[-1] = .0047
        result = self.snapshot(1, 42)
        self.assertFalse(result.sampling_diagnostics()['evidence']['complete'])
        self.betas[-2, 32] = 1.e-24
        bad = self.snapshot(2, 43)
        d = bad.sampling_diagnostics()
        self.assertEqual(d['ladder']['invalid'], 1)
        self.assertIn('suppressed', d['evidence']['reason'])
        self.assertTrue(bad.sampling_diagnostics(burnin=.6)['evidence']['fixed'])

    def test_nonfinite_hot_likelihood(self):
        self.likes[-1, 35, 3] = -np.inf
        result = self.snapshot(1, 42)
        d = result.sampling_diagnostics()
        self.assertIn('Non-finite', d['evidence']['reason'])
        self.assertTrue(d['cold']['retained'])
        self.assertIn('ss', result.sampling_diagnostics(burnin=.5)['evidence'])

    def test_report_opt_out_and_explicit_replicates(self):
        self.snapshot(1, 42)
        self.snapshot(2, 43, shift=3.)
        def data(**kwargs):
            html = emp.report(self.root, posterior_samples=0, **kwargs).read_text()
            return json.loads(re.search('id="payload">(.*?)</script>', html).group(1))['runs'][0]['models'][0]
        with patch('astroemperor.sampling_diagnostics.sampling_diagnostics', side_effect=AssertionError):
            self.assertNotIn('sampling', data(diagnostics=False))
        d = data(independent_runs=[1,2])['sampling']
        self.assertGreater(d['cold']['params'][0]['rhat'], 1.1)
        self.assertNotIn('_replicas', d)
        self.assertNotIn('rhat', data()['sampling']['cold']['params'][0])
        self.snapshot(3, 42)
        repeated = data(independent_runs=[1,3])['sampling']
        self.assertTrue(any('repeated seed' in s for s in repeated['warnings']))
        with self.assertRaises(ValueError):
            data(independent_runs=[1])
        self.assertIn('reason', self.snapshot(4, 1, 'light').sampling_diagnostics())

    def test_rank_split_rhat_compares_runs_not_walker_slots(self):
        sample = self.rng.normal(size=(4, 1000, 3, 2)) + np.arange(3)[None, None, :, None]*100
        self.assertLess(rank_split_rhat(sample).max(), 1.02)
        sample[0, :, 1, 0] += 5.
        self.assertGreater(rank_split_rhat(sample)[1, 0], 1.1)
