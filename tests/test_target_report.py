"""Offline target report: real result snapshots, compact posterior and legacy fallbacks."""
import base64
import json
from pathlib import Path
import re
import tempfile
import unittest
from unittest.mock import patch

import h5py
import numpy as np

import astroemperor as emp
from astroemperor.result_storage import FORMAT, VERSION, _write_json, _activity_inputs


def payload(path):
    text = path.read_text(encoding='utf8')
    return json.loads(re.search('<script type="application/json" id="payload">(.*?)</script>', text).group(1))


class ReportTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve() / 'star'

    def model(self, run, k, *, target='Star', light=False):
        folder = self.root / f'run_{run}' / f'k{k}' / 'restore'
        folder.mkdir(parents=True)
        t = np.linspace(0., 72., 60)
        signal = np.cos(2*np.pi*t/4.231)
        fields = ['Period 1', 'Amplitude 1', 'Phase 1', 'Eccentricity 1', 'Longitude 1']
        meta = dict(k=k, target=target, storage='light' if light else 'standard',
                    settings={'engine_config': {'setup': [2, 4, 6, 1]}},
                    epoch=2451234., instruments=['A', 'B'], engine='reddemcee',
                    free_names=fields if k else ['Offset 1'], discard=2, thin=2,
                    statistics={'evidence': [10*k, .5], 'BIC': 40-k}, evidence_estimator='ss',
                    blocks=[dict(type_='Keplerian', parameters=fields, parameterisation=0)] if k else [],
                    parameters=[dict(name=n, fixed=None, derived=False) for n in fields] if k else [],
                    orbits=[[4.231, 1., 0., 0., 0.]] if k else [])
        with h5py.File(folder / 'results.h5', 'w') as f:
            f.attrs.update(format=FORMAT, schema_version=VERSION)
            _write_json(f, 'metadata', meta)
            _write_json(f, 'activity', [dict(name='BIS', time=t, values=signal, instrument=1, errors=None)])
            f['rv/BJD'] = t
            f['rv/RV'] = signal
            f['rv/Flag'] = np.where(t < 36., 1, 2)
            f['rv/eRV'] = np.ones_like(t)
            f['rv/variance'] = np.full_like(t, 4.)
            f['rv/residuals'] = signal * (1 - .9*k)
            f['rv/model'] = signal * .9*k
            if not light:
                chain = np.zeros((6, 4, len(meta['free_names'])))
                chain[:, :, 0] = 4.231 + .00001*np.arange(6)[:, None]
                if k:
                    chain[:, :, 1] = np.arange(4)
                f['cold/chain'] = chain
                f['history/betas'] = np.array([[1., 1.], [0., 0.]])
        return folder.parent

    def test_run_and_target_export(self):
        self.model(10, 0)
        model = self.model(10, 1)
        self.model(2, 0, light=True)
        result = emp.restore(model.parent, k=1)
        output = result.report(posterior_samples=100, theme='dark')
        self.assertEqual(output, model.parent / 'report.html')
        page = payload(output)
        html = output.read_text()
        self.assertIn('class="brand"', html)
        self.assertIn('aria-label="EMPEROR · Ecliptic"', html)
        self.assertNotIn('docs/img/', html)
        self.assertEqual(page['selected'], ['run_10', 1])
        self.assertEqual(page['theme'], 'dark')
        self.assertEqual(len(page['runs']), 1)
        self.assertEqual(len(page['spectra']), 1)
        saved = page['runs'][0]['models'][1]
        self.assertEqual(saved['posterior']['count'], 8)
        self.assertIn('band', saved['rv']['components'][0])
        rv = saved['rv']
        np.testing.assert_array_equal(rv['sigma'], np.full(60, 2.))
        offset, packed = rv['components'][0]['continuum']
        curve = offset + np.frombuffer(base64.b64decode(packed), dtype='<f4').astype(float)
        grid = np.linspace(*rv['bounds'], len(curve))
        np.testing.assert_allclose(curve, np.cos(2*np.pi*grid/4.231), atol=1e-6)
        self.assertEqual(saved['estimator'], 'ss')
        self.assertEqual({s['group'] for s in saved['rv']['spectra']}, {'All', 'A', 'B'})
        self.assertIn('activity', {s['source'] for s in saved['rv']['spectra']})
        target = result.report(include_previous_runs=True, posterior_samples=0)
        self.assertEqual(target, self.root / 'report.html')
        self.assertEqual([r['name'] for r in payload(target)['runs']], ['run_2','run_10'])
        self.assertEqual(payload(target)['runs'][0]['models'][0]['posterior'], {})
        sim = emp.Simulation()
        sim.saveplace = str(model)
        self.assertFalse(sim.report_config['enabled'])
        self.assertEqual(sim.report_config['theme'], 'monokai')
        self.assertEqual(payload(target)['theme'], 'monokai')
        self.assertIn('<option value="monokai">Monokai</option>', target.read_text())
        self.assertEqual(sim.report(posterior_samples=0), target)
        with patch('astroemperor.target_report._payload', side_effect=ValueError):
            original = target.read_bytes()
            with self.assertRaises(ValueError):
                sim.report()
            self.assertEqual(target.read_bytes(), original)

    def test_parameter_summary_selector_and_old_snapshot_intervals(self):
        folder = self.model(1, 1)
        with h5py.File(folder / 'restore/results.h5', 'r+') as f:
            metadata = json.loads(f['metadata'][()].tobytes())
            p = metadata['parameters'][0]
            # A joint maximum outside the shortest marginal interval is legitimate.
            p.update(value_max=25., value_max_lk=19., value_median=4.5,
                     value_mean=7., sigma=8., value_low1=3., value_high1=4.)
            del f['metadata']
            _write_json(f, 'metadata', metadata)
            f['cold/chain'][3, :, 0] = [1., 2., 3., 4.]
            f['cold/chain'][5, :, 0] = [5., 6., 10., 25.]
        for mode in ('median', 'mean', 'max'):
            page = payload(emp.report(folder, parameter_summary=mode, posterior_samples=0))
            self.assertEqual(page['parameterSummary'], mode)
            model = page['runs'][0]['models'][0]
            self.assertEqual(model['interval_draws'], 8)
            p = model['parameters'][0]
            self.assertEqual(p['value_max'], 25.)
            self.assertEqual(p['hdi68'], [1., 6.])
            np.testing.assert_allclose(p['q16_q84'], np.percentile([1,2,3,4,5,6,10,25], [16,84]))
            self.assertEqual(p['value_mean'], 7.)
        with self.assertRaisesRegex(ValueError, 'parameter_summary'):
            emp.report(folder, parameter_summary='unknown')

    def test_light_summary_uses_original_bounds_without_a_chain(self):
        folder = self.model(1, 1, light=True)
        with h5py.File(folder / 'restore/results.h5', 'r+') as f:
            metadata = json.loads(f['metadata'][()].tobytes())
            metadata['parameters'][0].update(value_max=12., q16_q84=[3., 9.], hdi68=[2., 7.])
            del f['metadata']
            _write_json(f, 'metadata', metadata)
        page = payload(emp.report(folder))
        self.assertEqual(page['parameterSummary'], 'median')
        model = page['runs'][0]['models'][0]
        self.assertEqual(model['interval_draws'], 0)
        self.assertEqual(model['parameters'][0]['hdi68'], [2., 7.])
        self.assertEqual(model['parameters'][0]['q16_q84'], [3., 9.])
        self.assertNotIn('hdi68', model['parameters'][1])

    def test_canvas_images_are_local_optional_and_model_specific(self):
        from matplotlib.image import imsave
        folder = self.model(1, 0, light=True)
        self.model(1, 1, light=True)
        for group, name in [('models', 'KeplerianModel'), ('betas', 'rates')]:
            directory = folder / 'plots' / group
            directory.mkdir(parents=True)
            imsave(directory / (name + '.png'), np.ones((2, 2)))
            (directory / 'other.svg').write_text('<svg/>')
        (folder / 'plots/models/outside.png').symlink_to(folder / 'restore/results.h5')
        (folder / 'plots/models/external.png').symlink_to(self.root / 'secret.png')
        (self.root / 'secret.png').write_bytes(b'not part of this model')
        page = payload(emp.report(folder))
        first, second = page['runs'][0]['models']
        self.assertEqual(second['canvas'], [])
        self.assertEqual([v['name'] for v in first['canvas']], ['KeplerianModel', 'rates'])
        for fig in first['canvas']:
            self.assertEqual(base64.b64decode(fig['src'].split(',')[1]),
                             (folder / 'plots' / fig['group'] / (fig['name'] + '.png')).read_bytes())
        self.assertNotIn('canvas', payload(emp.report(folder, canvas=False))['runs'][0]['models'][0])

    def test_legacy_zero_to_five_and_incomplete_runs(self):
        for k in range(6):
            folder = self.root / 'run_4' / f'k{k}' / 'tables'
            folder.mkdir(parents=True)
            (folder / 'stats.dat').write_text(f'logZ\t{k}.00 +- 0.1\n')
        (self.root / 'run_5' / 'k0').mkdir(parents=True)
        output = emp.report(self.root)
        page = payload(output)
        self.assertEqual([m['k'] for m in page['runs'][0]['models']], list(range(6)))
        self.assertEqual(len(page['runs']), 1)
        self.assertIn('Visible models', output.read_text())

    def test_posterior_figures_include_only_cold_scatter_and_corner(self):
        from matplotlib.image import imsave
        folder = self.model(1, 1, light=True)
        for name in ('arviz/corner Offset.png', 'arviz/traces/Offset.png',
                     'posteriors/scatter/0_temp/Offset.png',
                     'posteriors/scatter/1_temp/Hot.png',
                     'posteriors/hexbin/0_temp/Ignore.png'):
            file = folder / 'plots' / name
            file.parent.mkdir(parents=True, exist_ok=True)
            imsave(file, np.ones((2, 2)))
        page = payload(emp.report(folder, posterior_samples=0))
        model = page['runs'][0]['models'][0]
        self.assertFalse(model['posterior'])
        self.assertEqual([(f['group'], f['name']) for f in model['canvas']],
                         [('corner', 'Offset'), ('scatter', 'Offset')])

    def test_security_and_options(self):
        target = 'x</script><script>alert(1)</script>'
        folder = self.model(1, 0, target=target, light=True)
        report = emp.report(folder, output=self.root / 'exports' / 'preview.html')
        html = report.read_text()
        self.assertNotIn(target, html)
        self.assertEqual(payload(report)['target'], target)
        # Only the bundled favicon may appear in a link; never fetch external assets.
        svg = Path(__file__).resolve().parents[1] / 'docs/img/favicon.svg'
        icon = base64.b64encode(svg.read_bytes()).decode('ascii')
        tag = f'<link rel="icon" type="image/svg+xml" href="data:image/svg+xml;base64,{icon}">'
        self.assertEqual(html.count(tag), 1)
        self.assertNotRegex(html.replace(tag, ''), r'<script[^>]*\bsrc=|<link[^>]*\bhref=|\bfetch\(')
        for options in [dict(theme='invalid'), dict(posterior_samples=-1), dict(output='bad.h5')]:
            with self.assertRaises(ValueError):
                emp.report(folder, **options)
        self.model(1, 1, target='Another star')
        with self.assertRaisesRegex(ValueError, 'different targets'):
            emp.report(self.root)

    def test_activity_capture_uses_diagnostic_clock_not_scaled_columns(self):
        from types import SimpleNamespace
        entry = dict(original_label='S-index', skipped_reason=None,
                     errors_provided=False, values=np.arange(6))
        data = dict(instrument=1, time=np.arange(6)+2451000., indices=[entry])
        sim = SimpleNamespace(data_wrapper={'RV': {'diagnostics': [data]}}, my_data_common_t=2451000.)
        captured = _activity_inputs(sim)
        np.testing.assert_array_equal(captured[0]['time'], np.arange(6))
        self.assertEqual(captured[0]['name'], 'S-index')
