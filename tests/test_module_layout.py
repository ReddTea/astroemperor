"""Canonical module locations, historical pickle paths and lazy import contracts."""

import importlib
import os
from pathlib import Path
import pickle
import subprocess
import sys
import textwrap
import unittest

import numpy as np

import astroemperor
from astroemperor import globals as constants, param_repo


ASTROMETRY_MODULES = (
    'gaia_iad', 'joint_astrometry', 'joint_gaia', 'joint_hipparcos',
    'astrometry_geometry', 'astrometry_inputs', 'astrometry_plotting',
)
CLOAK_MODULES = (
    'activity', 'search', 'activity_inputs', 'activity_workflow',
    'stellar_catalogues', 'stellar_enrichment', 'stellar_simbad',
)
LEGACY_EXPORTS = (
    ('parameter_layout', 'param_repo', 'ParameterLayout'),
    ('parameter_formats', 'param_repo', 'format_mixture_posterior'),
    ('units', 'globals', 'MAS_PER_DEG_LONG'),
    ('gaia_iad', 'astrometry.gaia_iad', 'read_gaia_epoch_csv'),
    ('joint_astrometry', 'astrometry.joint_astrometry', 'EpochAstrometry'),
    ('joint_gaia', 'astrometry.joint_gaia', 'load_gaia_dr4'),
    ('joint_hipparcos', 'astrometry.joint_hipparcos', 'load_hip2_iad'),
    ('astrometry_geometry', 'astrometry.astrometry_geometry', 'tangent_plane'),
    ('astrometry_inputs', 'astrometry.astrometry_inputs', 'resolve_joint_inputs'),
    ('astrometry_plotting', 'astrometry.astrometry_plotting', 'plot_joint'),
    ('activity', 'cloak.activity', 'analyze'),
    ('activity_controller', 'cloak.search', 'suggest_models'),
    ('activity_inputs', 'cloak.activity_inputs', 'stellar_information'),
    ('activity_workflow', 'cloak.activity_workflow', 'ActivityWorkflow'),
    ('stellar_catalogues', 'cloak.stellar_catalogues', 'read_local_stellar_metadata'),
    ('stellar_enrichment', 'cloak.stellar_enrichment', 'enrich_stellar_information'),
    ('stellar_simbad', 'cloak.stellar_simbad', 'query_simbad_metadata'),
)
LEGACY_EXPORTS += tuple(('controller.' + old, new, attribute)
                        for old, new, attribute in LEGACY_EXPORTS
                        if new.startswith('cloak.'))


class ModuleLayoutTests(unittest.TestCase):
    def test_canonical_locations_replace_the_old_source_files(self):
        package = Path(astroemperor.__file__).resolve().parent
        for directory, names in (('astrometry', ASTROMETRY_MODULES),
                                 ('cloak', CLOAK_MODULES)):
            for name in names:
                with self.subTest(module=name):
                    module = importlib.import_module('astroemperor.' + directory + '.' + name)
                    self.assertEqual(Path(module.__file__).resolve(), package / directory / (name + '.py'))
                    self.assertFalse((package / (name + '.py')).exists())
        for name in ('parameter_layout', 'parameter_formats', 'units'):
            with self.subTest(module=name):
                self.assertFalse((package / (name + '.py')).exists())
        self.assertFalse((package / 'controller').exists())

    def test_controller_package_is_a_cloak_alias(self):
        cloak = importlib.import_module('astroemperor.cloak')
        historical = importlib.import_module('astroemperor.controller')
        self.assertIs(historical, cloak)
        self.assertIs(astroemperor.controller, cloak)

    def test_fresh_historical_controller_import_resolves_to_cloak(self):
        script = textwrap.dedent('''
            import importlib
            import pickle
            import sys
            import astroemperor

            assert 'astroemperor.cloak.search' not in sys.modules
            old = importlib.import_module('astroemperor.controller.activity_controller')
            assert 'astroemperor.cloak.search' not in sys.modules
            planner = old.plan_model_search
            canonical = importlib.import_module('astroemperor.cloak.search')
            assert planner is canonical.plan_model_search
            assert planner.__module__ == 'astroemperor.cloak.search'
            assert importlib.import_module('astroemperor.controller.activity_controller') is canonical
            assert astroemperor.controller is astroemperor.cloak
            historical = b'castroemperor.controller.activity_workflow\\nActivityWorkflow\\n.'
            workflow = importlib.import_module('astroemperor.cloak.activity_workflow')
            assert pickle.loads(historical) is workflow.ActivityWorkflow
        ''')
        environment = os.environ.copy()
        source_root = str(Path(astroemperor.__file__).resolve().parent.parent)
        environment['PYTHONPATH'] = os.pathsep.join(
            filter(None, (source_root, environment.get('PYTHONPATH'))))
        result = subprocess.run([sys.executable, '-c', script], env=environment,
                                capture_output=True, text=True, timeout=60)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_merged_parameter_and_unit_apis_keep_their_contracts(self):
        layout = param_repo.ParameterLayout([2., None, -3., None])
        np.testing.assert_array_equal(layout.expand([7., 8.]), [2., 7., -3., 8.])
        self.assertEqual(param_repo.ParameterLayout.__module__, 'astroemperor.param_repo')
        self.assertTrue(callable(param_repo.format_mixture_prior))
        self.assertTrue(callable(param_repo.format_mixture_posterior))
        self.assertEqual(param_repo.SUBSCRIPT_NUMBERS[2], '₂')
        self.assertEqual(constants.DAYS_PER_YEAR, 365.25)
        self.assertEqual(constants.AU_METRES, 149597870700.)
        self.assertIsInstance(constants.MAS_PER_DEG_LONG, np.longdouble)
        self.assertEqual(constants.MAS_PER_DEG_LONG, np.longdouble(constants.MAS_PER_DEG))
        self.assertEqual(constants.LEGACY_AUYR_KMS, 4.74047)
        self.assertEqual(constants.LEGACY_PC_TO_AU, 206265)
        self.assertNotEqual(constants.AUYR_KMS, constants.LEGACY_AUYR_KMS)

    def test_legacy_import_attributes_are_the_canonical_objects(self):
        for old_name, new_name, attribute in LEGACY_EXPORTS:
            with self.subTest(module=old_name):
                old = importlib.import_module('astroemperor.' + old_name)
                canonical = importlib.import_module('astroemperor.' + new_name)
                self.assertIs(getattr(old, attribute), getattr(canonical, attribute))
                self.assertIs(sys.modules['astroemperor.' + old_name], canonical)

    def test_historical_global_pickle_references_resolve_to_canonical_classes(self):
        references = [('parameter_layout', 'param_repo', 'ParameterLayout'),
                      ('activity_workflow', 'cloak.activity_workflow', 'ActivityWorkflow'),
                      ('controller.activity_workflow', 'cloak.activity_workflow', 'ActivityWorkflow')]
        references.extend(('joint_astrometry', 'astrometry.joint_astrometry', name)
                          for name in ('FrameCalibration', 'EpochAstrometry',
                                       'CatalogueAstrometry', 'JointAstrometry', '_AstrometricTerm'))
        for old_name, new_name, attribute in references:
            with self.subTest(class_name=attribute):
                canonical = getattr(importlib.import_module('astroemperor.' + new_name), attribute)
                # Protocol 0 GLOBAL records are the module/class references in old pickles.
                historical = ('castroemperor.' + old_name + '\n' + attribute + '\n.').encode('ascii')
                self.assertIs(pickle.loads(historical), canonical)
                current = pickle.dumps(canonical, protocol=0)
                self.assertIn(('astroemperor.' + new_name).encode('ascii'), current)
                self.assertIs(pickle.loads(current), canonical)

    def test_fresh_import_keeps_optional_aliases_lazy_before_astropy_imports(self):
        script = textwrap.dedent('''
            import importlib
            import sys
            import astroemperor

            optional = {
                'joint_gaia': 'load_gaia_dr4',
                'joint_hipparcos': 'load_hip2_iad',
                'astrometry_plotting': 'plot_joint',
            }
            for name in optional:
                canonical = 'astroemperor.astrometry.' + name
                assert canonical not in sys.modules, canonical
                alias = importlib.import_module('astroemperor.' + name)
                for probe in ('__file__', '__path__', '__wrapped__'):
                    getattr(alias, probe, None)
                assert canonical not in sys.modules, canonical

            # Astropy inspects imported modules while initializing optional integrations.
            from astropy.time import Time
            from astropy.io.votable import parse_single_table
            assert Time(2451545., format='jd', scale='tcb').tcb.jd == 2451545.
            for name in optional:
                assert 'astroemperor.astrometry.' + name not in sys.modules, name
            for name, attribute in optional.items():
                alias = importlib.import_module('astroemperor.' + name)
                exported = getattr(alias, attribute)
                canonical = importlib.import_module('astroemperor.astrometry.' + name)
                assert exported is getattr(canonical, attribute)
                assert sys.modules['astroemperor.' + name] is canonical
            assert 'htof' not in sys.modules
            assert 'gaiasupdate' not in sys.modules
            print('lazy aliases and Astropy imports succeeded')
        ''')
        environment = os.environ.copy()
        source_root = str(Path(astroemperor.__file__).resolve().parent.parent)
        environment['PYTHONPATH'] = os.pathsep.join(
            filter(None, (source_root, environment.get('PYTHONPATH'))))
        result = subprocess.run([sys.executable, '-c', script], env=environment,
                                capture_output=True, text=True, timeout=60)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn('lazy aliases and Astropy imports succeeded', result.stdout)


if __name__ == '__main__':
    unittest.main()
