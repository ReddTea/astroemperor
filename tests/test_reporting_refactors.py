"""Output and failure-handling contracts for shared reporting/run helpers."""

import csv
import io
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np

from astroemperor.emp import emp_counsil, emp_painter, emp_scribe
from astroemperor.qol_utils import load_generated_module
from astroemperor.reporting import assign_parameter_summary


class ReportingTests(unittest.TestCase):
    def test_parameter_summary_preserves_estimates_and_clips_display_range(self):
        parameter = SimpleNamespace(limits=[2., 3.])
        summary = dict(value_max=2.5, value_mean=2.4, value_median=2.45,
                       value_max_lk=2.6, value_low1=2.7, value_high1=2.3)
        assign_parameter_summary(parameter, 2.4, .8, summary)
        self.assertEqual(parameter.value, 2.4)
        self.assertEqual(parameter.value_mean, 2.4)
        self.assertEqual(parameter.value_range, [2., 3.])

    def test_chain_summary_keeps_public_columns_and_derived_parameter_order(self):
        def parameter(name, value):
            return SimpleNamespace(
                name=name, has_posterior=True, value_max_lk=value, value_max=value,
                value_mean=value, sigma=.1, value_median=value,
                value_range=[value - .1, value + .1],
                **{f'value_{side}{level}': value
                   for side in ('low', 'high') for level in (1, 2, 3)})

        class Block(list):
            pass

        first, second = Block([parameter('first', 1.)]), Block([parameter('second', 2.)])
        first.additional_parameters = [parameter('derived first', 3.)]
        second.additional_parameters = [parameter('ignored', 4.)]
        second.additional_parameters[0].has_posterior = False
        result = emp_counsil()
        result.model = [first, second]
        with tempfile.TemporaryDirectory() as directory:
            result.saveplace = directory
            (Path(directory) / 'tables').mkdir()
            result._save_chain_summary()
            with open(Path(directory) / 'tables/chain_summary.dat') as stream:
                rows = list(csv.reader(stream, delimiter='\t'))
            result.rounder_math = 2
            result._save_latex()
            with open(Path(directory) / 'tables/param_minimal.dat') as stream:
                minimal_rows = list(csv.reader(stream, delimiter='\t'))
        self.assertEqual([cell.strip() for cell in rows[0]], [
            'Parameter', 'MaxLogl', 'MaxPost', 'Mean', 'Std', '00.27',
            '04.55', '31.73', 'Median', '68.26', '95.44', '99.73'])
        self.assertEqual([row[0].strip() for row in rows[1:]],
                         ['first', 'second', 'derived first'])
        self.assertEqual([row[0] for row in minimal_rows[1:]],
                         ['first', 'second', 'derived first'])


class RunHelperTests(unittest.TestCase):
    def test_disabled_plot_options_need_no_renderer_metadata(self):
        class Painter(emp_painter):
            @property
            def plot_all_list(self):
                return self.plots

            def _plot_routines_check(self):
                pass

            def _plot_is_enabled(self, options):
                return options.get('plot', False)

        painter = Painter()
        painter.plots = [{'name': 'plot_keplerian_model', 'plot': False},
                         {'name': 'plot_periodogram'}]
        painter.model = SimpleNamespace(get_attr_param=lambda *args, **kwargs: [])
        painter.engine__ = SimpleNamespace(__name__='dynesty')
        painter.sampler = None
        painter.chain = painter.posts = painter.likes = [np.zeros(1)]
        painter.fit_max = np.zeros(1)
        painter.run_config = {}
        painter.cores__ = 1
        painter.evidence = (0., 0.)
        painter.plot_gaussian_mixtures = {'plot': False}
        painter.run_plot_routines()

    def test_failed_generated_reload_restores_previous_module(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / 'generated.py'
            source.write_text('value = 7\n')
            original = load_generated_module(source)
            self.addCleanup(sys.modules.pop, original.__name__, None)
            source.write_text("value = 9\nraise ValueError('failed reload')\n")
            with self.assertRaisesRegex(ValueError, 'failed reload'):
                load_generated_module(source)
            self.assertIs(sys.modules[original.__name__], original)
            self.assertEqual(original.value, 7)

    def test_evidence_fallback_attempts_each_method_once(self):
        calls = []

        def selected(**options):
            calls.append(('selected', options))
            raise ValueError('short chain')

        def ti(**options):
            calls.append(('ti', options))
            return (-np.inf, 1.) if options.get('pchip', True) else (4., .2)

        result = emp_counsil()
        result.evidence_method = 'selected'
        result.reddemcee_discard = 3
        result.sampler = SimpleNamespace(get_evidence_selected=selected, get_evidence_ti=ti)
        self.assertEqual(result._estimate_evidence(), (4., .2))
        self.assertEqual(calls, [
            ('selected', {'discard': 3}), ('ti', {'discard': 3}),
            ('ti', {'discard': 3, 'pchip': False})])

    def test_unexpected_evidence_error_propagates(self):
        def broken(**options):
            raise TypeError('programming error')

        result = emp_counsil()
        result.evidence_method = 'broken'
        result.reddemcee_discard = 0
        result.sampler = SimpleNamespace(get_evidence_broken=broken)
        with self.assertRaisesRegex(TypeError, 'programming error'):
            result._estimate_evidence()

    def test_unexpected_autocorrelation_error_propagates(self):
        def broken(**options):
            raise TypeError('invalid sampler state')

        result = emp_counsil()
        result.reddemcee_discard = 0
        result.reddemcee_thin = 1
        result.sampler = SimpleNamespace(get_autocorr_time=broken)
        with self.assertRaisesRegex(TypeError, 'invalid sampler state'):
            result._postprocess_setup_reddemcee()

    def test_generated_sampler_uses_shared_options(self):
        result = emp_scribe()
        result.engine_config = dict(vectorise=True, tsw_history=False, smd_history=True,
                                    adapt_tau=100., adapt_nu=1.5, adapt_mode='SAR',
                                    batch_temperatures=True, jit=True, seed=1234)
        result._set_sampler_D_ = lambda stream: None
        stream = io.StringIO()
        result._set_sampler_reddemcee(stream)
        runtime = dict(reddemcee=SimpleNamespace(PTSampler=lambda *args, **kwargs: kwargs),
                       nwalkers=4, ndim=2, ntemps=1, my_likelihood=None,
                       my_prior=None, mypool=None, my_backend=None, betas=[1.])
        exec(stream.getvalue(), runtime)
        expected = result._reddemcee_sampler_options()
        self.assertTrue(expected['vectorise'])
        self.assertTrue(expected['batch_temperatures'])
        self.assertTrue(expected['jit'])
        self.assertEqual(expected['seed'], 1234)
        self.assertNotIn('vectorize', expected)
        self.assertNotIn('vectorised', expected)
        for key, value in expected.items():
            self.assertEqual(runtime['sampler'][key], value)


if __name__ == '__main__':
    unittest.main()
