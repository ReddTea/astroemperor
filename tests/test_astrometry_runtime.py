"""Generated likelihood checks for independently enabled astrometry sources.

The stationary source is deliberate: its prediction is zero. The Hip2 input
receives the fixed BMB23 offset and dispersion, so its expected likelihood can
be checked independently of the orbital implementation.
No Gaia reduction solution is invented for the real GDR4 fixture here.
"""

import io
import itertools
import json
from pathlib import Path
import sys
import tempfile
import unittest

import kepler
import numpy as np
import pandas as pd

from astroemperor import Simulation
from astroemperor.block_repo import (
    AstrometryJitterBlock,
    AstrometryKeplerianBlock,
    AstrometryOffsetBlock,
    JitterBlock,
    OffsetBlock,
)
from astroemperor.emp_model import ReddModel
from astroemperor.qol_utils import DataWrapper
from astroemperor.astrometry.joint_hipparcos import HIP2_HEADER


FIELDS = ('ra', 'dec', 'parallax', 'pmra', 'pmdec')
EPOCHS = {'HIPP2': 2448348.75, 'GDR2': 2457206.0,
          'GDR3': 2457388.5, 'GDR4': 2457936.875}


def stationary_reference(name):
    return {'ref_epoch': EPOCHS[name], 'ra': 70.0, 'dec': -30.0,
            'parallax': 20.0, 'pmra': 0.0, 'pmdec': 0.0,
            'radial_velocity': 0.0}


class IndependentAstrometryRuntimeTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.base = Path(self.temporary.name)
        self.input_dir = self.base / 'datafiles' / 'target' / 'AM'
        self.input_dir.mkdir(parents=True)
        self.output_number = 0
        self.references = {name: stationary_reference(name) for name in EPOCHS}

    def write_iad(self, name):
        n = 9 if name == 'HIPP2' else 13
        years = np.linspace(-0.8, 0.8, n)
        angles = np.linspace(0.15, 3.1, n)
        frame = pd.DataFrame({
            'BJD': EPOCHS[name] + 365.25 * years,
            'IORB': np.arange(n, dtype=np.int64) + 24802890040890569,
            'EPOCH': years, 'PARF': np.sin(angles * 1.7),
            'CPSI': np.cos(angles), 'SPSI': np.sin(angles),
            'RES': np.zeros(n), 'SRES': np.full(n, 0.2),
        })
        suffix = 'hip2' if name == 'HIPP2' else 'gdr4'
        path = self.input_dir / ('target_' + suffix + '.abs')
        with path.open('w') as stream:
            if name == 'HIPP2':
                native = dict(self.references[name], frame='Hipparcos-2', solution_type=5)
                loader = dict(reference=native, source='known original synthetic Hip2 measurements',
                              time_scale='tcb', input_state='original', published_error_scale=1.0)
                stream.write(HIP2_HEADER + json.dumps(dict(version=1, kind='raw', loader=loader)) + '\n')
            frame.to_csv(stream, sep=' ', index=False)
        return frame

    def write_catalogues(self, names):
        rows = []
        for name in names:
            row = dict(self.references[name], catalog=name)
            row.update({key + '_error': 0.2 for key in FIELDS})
            row.update({a + '_' + b + '_cov': 0.0
                        for a, b in itertools.combinations(FIELDS, 2)})
            rows.append(row)
        pd.DataFrame(rows).to_csv(self.input_dir / 'target_hipgaia.hg123',
                                  sep=' ', index=False)
        angles = np.linspace(0.0, 30.0, 240)
        pd.DataFrame({
            'BJD': np.linspace(2456900.0, 2457850.0, len(angles)),
            'psi': angles, 'parf': np.sin(angles * 1.7),
            'parx': np.cos(angles * 1.7),
        }).to_csv(self.input_dir / 'target_gost.csv', index=False)

    def load(self, hipp=True, gdr4=False, catalogues=(), with_rv=False):
        if hipp:
            self.write_iad('HIPP2')
        if gdr4:
            self.write_iad('GDR4')
        if catalogues:
            self.write_catalogues(catalogues)
        if with_rv:
            directory = self.input_dir.parent / 'RV'
            directory.mkdir(exist_ok=True)
            np.savetxt(directory / 'target.vels', np.column_stack([
                np.arange(2457000.0, 2457004.0), [1., -1., 2., -2.],
                np.ones(4),
            ]))
        wrapper = DataWrapper(
            'target', read_loc=str(self.base) + '/',
            include=['RV', 'AM'] if with_rv else ['AM'],
            astrometry_data={'hipp2_iad': hipp, 'gdr4_iad': gdr4,
                             'catalogues': catalogues},
            astrometry_solutions=self.references,
        )
        rv = wrapper.get_data__() if with_rv else None
        return wrapper, rv

    def generate(self, wrapper, rv=None, fixed_ra=None, jitter_first=False,
                 include_orbit=False):
        am = wrapper['AM']
        jitter_sources = tuple(
            name for name, enabled in (
                ('HIPP2', 'HIPP2' in am['iad_sources']),
                ('CATALOGUES', bool(am['catalog_sources'])),
                ('GDR4', 'GDR4' in am['iad_sources'])) if enabled)
        offsets = AstrometryOffsetBlock(5)
        if fixed_ra is not None:
            offsets[0].fixed = fixed_ra
            offsets.refresh_block()
        jitter = AstrometryJitterBlock(sources=jitter_sources)
        blocks = [jitter, offsets] if jitter_first else [offsets, jitter]
        if include_orbit:
            blocks.insert(0, AstrometryKeplerianBlock(0, 1, False))
        if rv is not None:
            blocks = [OffsetBlock(1), JitterBlock(1)] + blocks
        start = 0
        values = []
        fixed_indices = []
        for block in blocks:
            block.slice = slice(start, start + len(block))
            for index, parameter in enumerate(block):
                if parameter.fixed is not None:
                    value = parameter.fixed
                    fixed_indices.append(start + index)
                elif block.type_ == 'Keplerian':
                    value = (1000., 30., .4, .1, .7, 1.2, 2.3)[index]
                elif block.type_ == 'AstrometryJitter':
                    value = 1.2 if block.jitter_sources[index] == 'CATALOGUES' else 0.1
                elif block.type_ == 'Jitter':
                    value = 0.3
                else:
                    value = 0.0
                values.append(value)
            start += len(block)
        model = ReddModel(blocks, data_RV=rv, data_AM=am)
        model.nins__ = int(rv is not None)
        model.cornums = np.zeros(model.nins__, dtype=int)
        model.switch_AM = True
        self.output_number += 1
        output_dir = self.base / ('generated_' + str(self.output_number))
        (output_dir / 'temp').mkdir(parents=True)
        script_path = Path(model.write_model(loc=str(output_dir)))
        constants = {'np': np, 'pd': pd, 'kepler': kepler,
                     'A_': np.array(fixed_indices, dtype=int),
                     'mod_fixed_': model.mod_fixed}
        exec(compile(script_path.read_text(), str(script_path), 'exec'), constants)
        full_values = np.array(values, dtype=float)
        free_values = np.delete(full_values, fixed_indices)
        return constants, free_values, model, script_path

    def test_all_fifteen_combinations_have_the_expected_gaussian_likelihood(self):
        for hipp, gdr4, cats in itertools.product(
                (False, True), (False, True),
                ((), ('GDR2',), ('GDR3',), ('GDR2', 'GDR3'))):
            if not (hipp or gdr4 or cats):
                continue
            with self.subTest(hipp=hipp, gdr4=gdr4, catalogues=cats):
                wrapper, rv = self.load(hipp, gdr4, cats)
                functions, theta, _, _ = self.generate(wrapper, rv)
                terms = functions['loglike_AM_components'](theta)
                expected_sources = (({'HIPP2'} if hipp else set()) |
                                    ({'GDR4'} if gdr4 else set()) | set(cats))
                self.assertEqual(set(terms), expected_sources)
                diagnostics = functions['loglike_AM_components'](
                    theta, return_diagnostics=True)
                expected_total = 0.0
                for name in expected_sources:
                    report = diagnostics[name]
                    residual = np.asarray(report['residuals'], dtype=float)
                    offset = 0.140 if name == 'HIPP2' else 0.0
                    np.testing.assert_allclose(residual, offset, atol=2e-6)
                    n = 9 if name == 'HIPP2' else 13 if name == 'GDR4' else 5
                    variance = (0.05 + 2.25**2 if name == 'HIPP2' else
                                0.05 if name == 'GDR4' else 0.04 * 1.2**2)
                    expected_chi2 = n * offset**2 / variance
                    expected = -0.5 * (expected_chi2 + n * np.log(2 * np.pi * variance))
                    self.assertEqual(report['ndata'], n)
                    self.assertAlmostEqual(float(report['chi2']), expected_chi2, delta=1e-8)
                    self.assertAlmostEqual(float(terms[name]), expected, delta=1e-6)
                    expected_total += expected
                self.assertAlmostEqual(float(functions['loglike_AM'](theta)),
                                       expected_total, delta=1e-6)
                self.assertAlmostEqual(float(functions['loglike_AM'](theta)),
                                       sum(float(value) for value in terms.values()))

    def test_hipp_gdr4_predictions_use_distinct_epoch_slices_without_gost(self):
        wrapper, rv = self.load(hipp=True, gdr4=True)
        functions, _, model, script_path = self.generate(wrapper, rv)
        slices = functions['SOURCE_SLICES']
        self.assertEqual(set(slices), {'HIPP2', 'GDR4'})
        for name, source in wrapper['AM']['iad_sources'].items():
            np.testing.assert_array_equal(
                functions['time_iad_all'][slices[name]],
                source['data']['BJD'].to_numpy())
        self.assertEqual(functions['N_IAD'], 22)
        self.assertEqual(set(functions['CATALOG_SOURCES']), set())
        self.assertFalse(list(script_path.parent.glob('temp_gost*.csv')))
        self.assertEqual(model.bloques[-1].jitter_sources, ('HIPP2', 'GDR4'))

    def test_angular_jitters_and_catalogue_scalar_use_distinct_definitions_and_indices(self):
        wrapper, rv = self.load(hipp=True, gdr4=True, catalogues=('GDR2', 'GDR3'))
        functions, theta, model, _ = self.generate(wrapper, rv)
        block = next(block for block in model if block.type_ == 'AstrometryJitter')
        self.assertEqual([(p.name, p.unit, p.mininame, p.texname) for p in block], [
            ('Jitter Hipp', 'mas', 'J⁽ᴴ⁾', r'J_{\rm Hipp}'),
            ('Jitter Scalar Gaia', '', 'S⁽ᴳ⁾', r'S_{\rm Gaia}'),
            ('Jitter Gaia', 'mas', 'J⁽ᴳ⁾', r'J_{\rm Gaia}'),
        ])
        self.assertEqual(set(functions['AM_JITTER_INDICES']), {'HIPP2', 'GDR4'})
        self.assertEqual(set(functions['AM_SCALAR_INDICES']), {'CATALOGUES'})
        before = functions['loglike_AM_components'](theta, return_diagnostics=True)
        changed = theta.copy()
        changed[functions['AM_JITTER_INDICES']['HIPP2']] = .7
        changed[functions['AM_JITTER_INDICES']['GDR4']] = .4
        changed[functions['AM_SCALAR_INDICES']['CATALOGUES']] = 2.3
        after = functions['loglike_AM_components'](changed, return_diagnostics=True)
        np.testing.assert_allclose(after['HIPP2']['variance'] - before['HIPP2']['variance'], .7**2 - .1**2)
        np.testing.assert_allclose(after['GDR4']['variance'] - before['GDR4']['variance'], .4**2 - .1**2)
        for name in ('GDR2', 'GDR3'):
            self.assertAlmostEqual(after[name]['variance_scale'], 2.3**2)
            np.testing.assert_allclose(after[name]['residuals'], before[name]['residuals'])

    def test_gdr4_residuals_contribute_to_the_likelihood(self):
        wrapper, rv = self.load(hipp=True, gdr4=True)
        functions, theta, _, _ = self.generate(wrapper, rv)
        original = functions['loglike_AM_components'](theta)
        wrapper['AM']['iad_sources']['GDR4']['data'].loc[0, 'RES'] = 1.0
        changed_functions, changed_theta, _, _ = self.generate(wrapper, rv)
        changed = changed_functions['loglike_AM_components'](changed_theta)
        self.assertAlmostEqual(float(changed['HIPP2']), float(original['HIPP2']))
        self.assertAlmostEqual(float(changed['GDR4'] - original['GDR4']),
                               -0.5 / 0.05, delta=1e-5)
        self.assertEqual(set(changed), {'HIPP2', 'GDR4'})

    def test_each_iad_uses_its_own_reduction_solution(self):
        self.write_iad('HIPP2')
        frame = self.write_iad('GDR4')
        gdr4_reference = dict(self.references['GDR4'])
        gdr4_reference.update(
            ra=70.0 + 2.0 / (3.6e6 * np.cos(np.deg2rad(-30.0))),
            dec=-30.0 + 0.4 / 3.6e6,
            parallax=21.0, pmra=0.2, pmdec=-0.1,
        )
        frame['RES'] = (
            frame['CPSI'] * (-2.0 - 0.2 * frame['EPOCH'])
            + frame['SPSI'] * (-0.4 + 0.1 * frame['EPOCH'])
            - frame['PARF']
        )
        frame.to_csv(self.input_dir / 'target_gdr4.abs', sep=' ', index=False)
        wrapper = DataWrapper(
            'target', read_loc=str(self.base) + '/', include=['AM'],
            astrometry_data={'hipp2_iad': True, 'gdr4_iad': True},
            astrometry_reference='HIPP2',
            astrometry_solutions={'HIPP2': self.references['HIPP2'],
                                  'GDR4': gdr4_reference},
        )
        functions, theta, _, _ = self.generate(wrapper)
        reports = functions['loglike_AM_components'](theta, return_diagnostics=True)
        self.assertEqual(set(reports), {'HIPP2', 'GDR4'})
        for name, report in reports.items():
            np.testing.assert_allclose(report['residuals'], .140 if name == 'HIPP2' else 0., atol=2e-6)

    def test_absolute_gdr4_positions_need_no_reduction_solution(self):
        frame = self.write_iad('GDR4')
        frame['RES'] = frame['PARF'] * 20.0
        destination = self.input_dir / 'target_gdr4.abs'
        frame.to_csv(destination, sep=' ', index=False)
        options = {'GDR4': {'observation_kind': 'along_scan_position',
                            'ra0': 70.0, 'dec0': -30.0, 'time_scale': 'tcb'}}

        def load_absolute():
            return DataWrapper(
                'target', read_loc=str(self.base) + '/', include=['AM'],
                astrometry_data={'gdr4_iad': True},
                astrometry_reference='GDR3',
                astrometry_solutions={'GDR3': self.references['GDR3']},
                astrometry_iad_options=options,
            )

        wrapper = load_absolute()
        functions, theta, _, _ = self.generate(wrapper)
        report = functions['loglike_AM_components'](
            theta, return_diagnostics=True)['GDR4']
        np.testing.assert_allclose(report['residuals'], 0, atol=2e-6)
        # EPOCH is auxiliary bookkeeping for these positions. Evaluation times
        # are BJD, and no five-parameter IAD reduction solution is subtracted.
        frame['EPOCH'] += 123.0
        frame.to_csv(destination, sep=' ', index=False)
        changed_functions, changed_theta, _, _ = self.generate(load_absolute())
        changed_report = changed_functions['loglike_AM_components'](
            changed_theta, return_diagnostics=True)['GDR4']
        np.testing.assert_allclose(changed_report['residuals'], report['residuals'],
                                   atol=1e-12)

        options['GDR4']['ra0'] += 1.0 / (3.6e6 * np.cos(np.deg2rad(-30.0)))
        shifted_functions, shifted_theta, _, _ = self.generate(load_absolute())
        shifted_report = shifted_functions['loglike_AM_components'](
            shifted_theta, return_diagnostics=True)['GDR4']
        expected_chi2 = np.sum(frame['CPSI'].to_numpy()**2) / 0.05
        self.assertAlmostEqual(float(shifted_report['chi2']), expected_chi2,
                               delta=1e-4)

    def test_catalogue_terms_do_not_change_when_a_direct_iad_stream_is_added(self):
        wrapper, rv = self.load(hipp=True, gdr4=False,
                                catalogues=('GDR2', 'GDR3'))
        functions, theta, _, _ = self.generate(wrapper, rv, include_orbit=True)
        original = functions['loglike_AM_components'](theta)
        wrapper, rv = self.load(hipp=True, gdr4=True,
                                catalogues=('GDR2', 'GDR3'))
        combined_functions, combined_theta, _, _ = self.generate(
            wrapper, rv, include_orbit=True)
        combined = combined_functions['loglike_AM_components'](combined_theta)
        for name in ('HIPP2', 'GDR2', 'GDR3'):
            self.assertAlmostEqual(float(original[name]), float(combined[name]),
                                   delta=1e-6)

    def test_fixed_parameters_are_inserted_once(self):
        wrapper, rv = self.load(hipp=True, gdr4=True)
        fixed_functions, fixed_theta, _, _ = self.generate(wrapper, rv, fixed_ra=0.5)
        functions, theta, _, _ = self.generate(wrapper, rv)
        theta[0] = 0.5
        self.assertEqual(len(theta), len(fixed_theta) + 1)
        self.assertAlmostEqual(float(fixed_functions['loglike_AM'](fixed_theta)),
                               float(functions['loglike_AM'](theta)), delta=1e-8)

    def test_likelihood_generation_does_not_depend_on_jitter_block_order(self):
        wrapper, rv = self.load(hipp=True, gdr4=True)
        functions, theta, _, _ = self.generate(wrapper, rv)
        reordered, reordered_theta, _, _ = self.generate(wrapper, rv, jitter_first=True)
        self.assertAlmostEqual(float(functions['loglike_AM'](theta)),
                               float(reordered['loglike_AM'](reordered_theta)), delta=1e-8)

    def test_top_level_likelihood_supports_astrometry_with_and_without_rv(self):
        for with_rv in (False, True):
            with self.subTest(with_rv=with_rv):
                wrapper, rv = self.load(hipp=True, gdr4=True, with_rv=with_rv)
                functions, theta, _, _ = self.generate(wrapper, rv)
                simulation = Simulation()
                simulation.switch_AM = True
                simulation.switch_RV = with_rv
                simulation.switch_celerite = False
                simulation.kplanets__ = 0
                stream = io.StringIO()
                simulation._write_likelihood(stream)
                exec(compile(stream.getvalue(), '<combined likelihood>', 'exec'), functions)
                expected = float(functions['loglike_AM'](theta))
                if with_rv:
                    prediction, variance = functions['my_model'](theta)
                    residual = functions['Y_'] - prediction
                    expected -= 0.5 * np.sum(
                        residual**2 / variance + np.log(variance) + np.log(2 * np.pi))
                self.assertAlmostEqual(float(functions['my_likelihood'](theta)),
                                       float(expected), delta=1e-8)

    def test_no_rv_setup_creates_an_orbit_and_only_active_error_parameters(self):
        self.write_iad('HIPP2')
        self.write_iad('GDR4')
        simulation = Simulation()
        simulation.read_loc = str(self.base) + '/'
        simulation.include_data = ['AM']
        simulation.astrometry_data = {'hipp2_iad': True, 'gdr4_iad': True}
        simulation.astrometry_solutions = self.references
        simulation.add_condition(['Amplitude 1', 'limits', [2.0, 10.0]])
        simulation.load_data('target')
        simulation.k_start = 1
        simulation._autorun_add_blocks()
        self.assertFalse(simulation.switch_RV)
        orbits = [block for block in simulation.blocks__ if block.type_ == 'Keplerian']
        self.assertEqual(len(orbits), 1)
        self.assertTrue(orbits[0].astrometry_bool)
        amplitude = next(parameter for parameter in orbits[0]
                         if parameter.name == 'Amplitude 1')
        self.assertEqual(amplitude.limits, [2.0, 10.0])
        errors = next(block for block in simulation.blocks__
                      if block.type_ == 'AstrometryJitter')
        self.assertEqual(errors.jitter_sources, ('HIPP2', 'GDR4'))
        self.assertEqual([parameter.name for parameter in errors],
                         ['Jitter Hipp', 'Jitter Gaia'])
        self.assertFalse(any(block.type_ in ('Offset', 'Jitter')
                             for block in simulation.blocks__))

    def test_loading_a_second_case_preserves_the_first_cases_likelihood_globals(self):
        simulations = []
        original_sys_path = list(sys.path)
        for case, value in (('catalogues', 1.0), ('gdr4', 2.0)):
            output_dir = self.base / case
            script_dir = output_dir / 'temp'
            script_dir.mkdir(parents=True)
            # Both outputs intentionally share the basename used by repeated
            # runs of the same target. Functions must retain their own globals.
            script = script_dir / 'temp_script_target_run_1.py'
            code = (
                'VALUE = ' + repr(value) + '\n'
                'def my_likelihood(theta):\n    return VALUE\n'
                'def my_prior(theta):\n    return -VALUE\n'
                'def loglike_AM_components(theta, return_diagnostics=False):\n'
                '    return {"case": VALUE}\n'
            )
            if case == 'catalogues':
                code += 'def my_model(theta):\n    return VALUE\n'
            script.write_text(code)
            simulation = Simulation()
            simulation.saveplace = str(output_dir)
            simulation.temp_script = script.name
            simulation.switch_RV = case == 'catalogues'
            simulation._load_script_models()
            self.addCleanup(sys.modules.pop,
                            simulation.temp_like_func.__module__, None)
            simulations.append(simulation)

        first, second = simulations
        self.assertEqual(first.temp_like_func([]), 1.0)
        self.assertEqual(second.temp_like_func([]), 2.0)
        self.assertEqual(first.temp_prior_func([]), -1.0)
        self.assertEqual(second.temp_prior_func([]), -2.0)
        self.assertEqual(first.temp_model_func([]), 1.0)
        self.assertIsNone(second.temp_model_func)
        self.assertEqual(first.temp_am_components_func([]), {'case': 1.0})
        self.assertEqual(second.temp_am_components_func([]), {'case': 2.0})
        self.assertIsNot(first.temp_like_func.__globals__,
                         second.temp_like_func.__globals__)
        self.assertEqual(sys.path, original_sys_path)

    def test_loading_a_pure_astrometry_script_needs_no_rv_model_function(self):
        script_dir = self.base / 'am_only' / 'temp'
        script_dir.mkdir(parents=True)
        script = script_dir / 'temp_script_no_rv.py'
        script.write_text(
            'def my_likelihood(theta):\n    return 3.0\n'
            'def my_prior(theta):\n    return 0.0\n'
        )
        simulation = Simulation()
        simulation.saveplace = str(script_dir.parent)
        simulation.temp_script = script.name
        simulation.switch_RV = False
        simulation._load_script_models()
        self.addCleanup(sys.modules.pop,
                        simulation.temp_like_func.__module__, None)
        self.assertEqual(simulation.temp_like_func([]), 3.0)
        self.assertIsNone(simulation.temp_model_func)
        self.assertIsNone(simulation.temp_am_components_func)


if __name__ == '__main__':
    unittest.main()
