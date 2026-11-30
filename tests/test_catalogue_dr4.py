"""GDR4 catalogue default, release identity, and generated-reference regressions."""

import unittest

import numpy as np
import pandas as pd

from astroemperor.astrometry.astrometry_inputs import _reference, require_gost_files
from astroemperor.astrometry.catalogue_inputs import (
    find_catalogue_table, gaia_reference_id, read_catalogue_table,
)
from astroemperor.qol_utils import DataWrapper
import test_astrometry_inputs as inputs
import test_astrometry_runtime as runtime
import test_astrometry_modes as modes
import test_joint_gaia as gaia
import test_joint_astrometry as joint


class DR4CatalogueInputTests(unittest.TestCase):
    setUp = inputs.AstrometryInputTests.setUp
    write_iad = inputs.AstrometryInputTests.write_iad
    write_catalogues = inputs.AstrometryInputTests.write_catalogues
    write_gost = inputs.AstrometryInputTests.write_gost
    load = inputs.AstrometryInputTests.load
    def write_preferred(self, names=('HIPP2', 'GDR2', 'GDR3', 'GDR4'), frame=None):
        if frame is None:
            frame = inputs.catalogue_frame(names)
            frame['source_catalog'] = [
                'Hipparcos-2' if name == 'HIPP2' else 'Gaia_DR' + name[-1] for name in names]
            frame['ID'] = [str(3937211745905473025 + index) for index in range(len(frame))]
            frame['source_id'] = frame['ID']
        frame = frame.copy()
        frame['astro_pipeline'] = 3
        frame['unreliable_astrometry'] = False
        path = self.am_directory / 'target_catalogue.hg234'
        frame.to_csv(path, sep=' ', index=False, na_rep='nan')
        return path

    def test_hg234_is_preferred_and_anchors_at_dr4_without_adding_likelihood(self):
        self.write_iad('HIPP2')
        self.write_catalogues()
        self.write_preferred()
        self.write_gost()
        am = self.load({'hipp2_iad': True, 'catalogues': ('GDR3',)})['AM']
        self.assertEqual(am['fit_reference_name'], 'GDR4')
        self.assertEqual(am['fit_reference']['ref_epoch'], inputs.REFERENCE_EPOCHS['GDR4'])
        self.assertEqual(am['AM_iref_'], 3)
        self.assertEqual(set(am['catalog_sources']), {'GDR3'})
        self.assertEqual(set(am['iad_sources']), {'HIPP2'})
        self.assertEqual(am['fit_reference']['source_id'], '3937211745905473028')
        np.testing.assert_allclose(am['catalog_sources']['GDR3']['covariance'], np.eye(5) * .04)

    def test_explicit_reference_still_overrides_preferred_default(self):
        self.write_iad('HIPP2')
        self.write_preferred()
        am = self.load({'hipp2_iad': True}, reference='GDR3')['AM']
        self.assertEqual(am['fit_reference_name'], 'GDR3')

    def test_hg234_requires_labels_and_dr4_and_never_falls_back(self):
        self.write_iad('HIPP2')
        self.write_catalogues()
        bad = [inputs.catalogue_frame(('HIPP2', 'GDR2', 'GDR3')),
               inputs.catalogue_frame(('HIPP2', 'GDR2', 'GDR4'), labelled=False),
               inputs.catalogue_frame(('HIPP2', 'GDR4', 'GDR4'))]
        for frame in bad:
            with self.subTest(columns=list(frame)):
                self.write_preferred(frame=frame)
                with self.assertRaises(ValueError):
                    self.load({'hipp2_iad': True})

    def test_partial_named_table_needs_no_hipparcos_or_gost(self):
        self.write_iad('GDR4')
        self.write_preferred(names=('GDR4',))
        am = self.load()['AM']
        self.assertEqual(am['fit_reference_name'], 'GDR4')
        self.assertEqual(am['catalog_rows'], {'GDR4': 0})
        self.assertEqual(set(am['iad_sources']), {'GDR4'})
        self.assertEqual(am['catalog_sources'], {})

    def test_ambiguous_preferred_files_do_not_choose_arbitrarily(self):
        self.write_iad('HIPP2')
        path = self.write_preferred()
        (self.am_directory / 'other_catalogue.hg234').write_bytes(path.read_bytes())
        with self.assertRaises(ValueError):
            self.load({'hipp2_iad': True})
        with self.assertRaises(ValueError):
            find_catalogue_table(self.am_directory)

    def test_joint_reference_defaults_to_dr4_and_rejects_bad_preferred(self):
        self.write_catalogues()
        self.write_preferred(names=('GDR3', 'GDR4'))
        reference = _reference(self.am_directory, {}, None, None, 'none')
        self.assertEqual(reference['catalog'], 'GDR4')
        self.assertEqual(reference['ref_epoch'], inputs.REFERENCE_EPOCHS['GDR4'])
        self.assertEqual(gaia_reference_id(reference), 3937211745905473026)
        (self.am_directory / 'target_catalogue.hg234').write_text('malformed\n')
        with self.assertRaises(ValueError):
            _reference(self.am_directory, {}, None, None, 'none')

    def test_source_catalog_aliases_are_explicit_and_conflicts_rejected(self):
        frame = inputs.catalogue_frame(('GDR4',)).drop(columns='catalog')
        frame['source_catalog'] = 'Gaia_DR4'
        path = self.write_preferred(frame=frame)
        self.assertEqual(read_catalogue_table(path)[1], ['GDR4'])
        frame['catalog'] = 'GDR3'
        self.write_preferred(frame=frame)
        with self.assertRaises(ValueError):
            read_catalogue_table(path)

    def test_gost_preset_accepts_preferred_catalogue(self):
        self.write_iad('HIPP2')
        self.write_gost()
        self.write_preferred()
        require_gost_files(self.am_directory)

    def test_new_catalogue_uses_dr4_tangent_declination_and_native_covariance(self):
        self.write_gost()
        frame = inputs.catalogue_frame(('GDR2', 'GDR3', 'GDR4'))
        frame.loc[frame['catalog'] == 'GDR2', 'dec'] = -31.
        self.write_preferred(frame=frame)
        am = self.load({'catalogues': ('GDR2', 'GDR3')})['AM']
        self.assertEqual(am['projection_reference']['tangent_dec'], -30.)
        np.testing.assert_allclose(am['catalog_sources']['GDR2']['covariance'], np.eye(5) * .04)

    def test_preferred_dr4_epoch_tags_must_describe_jd_tcb(self):
        for key, value in [('ref_epoch_format', 'jyear'), ('ref_epoch_timescale', 'utc')]:
            frame = inputs.catalogue_frame(('GDR4',))
            frame[key] = value
            path = self.write_preferred(frame=frame)
            with self.assertRaisesRegex(ValueError, key):
                read_catalogue_table(path)

    def test_preferred_dr4_requires_native_pipeline_and_explicit_reliability(self):
        invalid = [('astro_pipeline', None), ('astro_pipeline', 2), ('astro_pipeline', 4),
                   ('unreliable_astrometry', None), ('unreliable_astrometry', True),
                   ('unreliable_astrometry', 'unknown')]
        for key, value in invalid:
            path = self.write_preferred(names=('GDR4',))
            frame = pd.read_csv(path, sep=r'\s+', dtype={'ID': str, 'source_id': str})
            if value is None:
                frame = frame.drop(columns=key)
            else:
                frame[key] = value
            frame.to_csv(path, sep=' ', index=False)
            with self.subTest(key=key, value=value):
                with self.assertRaisesRegex(ValueError, key):
                    read_catalogue_table(path)

    def test_reliability_false_values_and_unrestricted_quality_flag(self):
        for value in ('false', 'f', '0', False):
            path = self.write_preferred(names=('GDR4',))
            frame = pd.read_csv(path, sep=r'\s+', dtype={'ID': str, 'source_id': str})
            frame['unreliable_astrometry'] = value
            frame['quality_flag'] = 1  # This broader flag is not the astrometry reliability gate.
            frame.to_csv(path, sep=' ', index=False)
            with self.subTest(value=value):
                self.assertEqual(read_catalogue_table(path)[1], ['GDR4'])

    def test_cross_release_ids_require_an_explicit_dr4_association(self):
        for name in ('GDR2', 'GDR3'):
            with self.subTest(name=name):
                row = dict(catalog=name, source_id='3937211745905473025')
                with self.assertRaisesRegex(ValueError, 'DR4 identity'):
                    gaia_reference_id(row)
                row['gdr4_source_id'] = '3937211745905473026'
                self.assertEqual(gaia_reference_id(row), 3937211745905473026)
        with self.assertRaises(ValueError):
            gaia_reference_id(dict(catalog='GDR4', source_id=float(3937211745905473025)))



class DR4CatalogueRuntimeTests(unittest.TestCase):
    def test_joint_runtime_and_parameter_centres_follow_discovered_dr4(self):
        fixture = modes.AstrometryModesTests()
        fixture.setUp()
        self.addCleanup(fixture.doCleanups)
        fixture.manifest = {}
        fixture.write_manifest()
        rows = pd.DataFrame([
            dict(joint.ANCHOR, catalog='GDR3', ra=198., dec=17.5,
                 source_id=str(gaia.SOURCE_ID + 1), ref_epoch=2457388.5),
            dict(joint.ANCHOR, catalog='GDR4', ra=198., dec=17.5,
                 source_id=str(gaia.SOURCE_ID), parallax=31.5),
        ])
        rows['astro_pipeline'] = 3
        rows['unreliable_astrometry'] = False
        rows['radial_velocity_error'] = np.nan  # Unknown sigma is not an invented prior.
        path = fixture.am / 'target_catalogue.hg234'
        rows.to_csv(path, sep=' ', index=False)
        sim = fixture.simulation('none')
        sim.load_data('target')
        self.assertEqual(sim.astrometry_reference['catalog'], 'GDR4')
        self.assertEqual(sim.astrometry_reference['parallax'], 31.5)
        model = sim.prepare_joint_model(0)
        self.assertEqual(sim._joint_settings['reference_metadata']['ref_epoch'], 2457936.875)
        offsets = next(block for block in model if block.type_ == 'AstrometryOffset')
        self.assertAlmostEqual(offsets[2].limits[1], 31.5)
        self.assertEqual(set(sim._joint_settings['datasets']), {'Gaia DR4'})
        rows.loc[rows['catalog'] == 'GDR4', 'source_id'] = str(gaia.SOURCE_ID + 128)
        rows.to_csv(path, sep=' ', index=False)
        with self.assertRaisesRegex(ValueError, 'source ID'):
            fixture.simulation('none').load_data('target')

    def test_generated_model_uses_dr4_epoch_and_parallax_reference(self):
        fixture = runtime.IndependentAstrometryRuntimeTests()
        fixture.setUp()
        self.addCleanup(fixture.doCleanups)
        fixture.write_iad('GDR4')
        rows = pd.DataFrame([dict(fixture.references[name], catalog=name)
                             for name in ('GDR3', 'GDR4')])
        rows['astro_pipeline'] = 3
        rows['unreliable_astrometry'] = False
        rows.loc[rows['catalog'] == 'GDR4', 'parallax'] = 31.5
        rows.to_csv(fixture.input_dir / 'target_catalogue.hg234', sep=' ', index=False)
        wrapper = DataWrapper('target', read_loc=str(fixture.base) + '/', include=['AM'])
        generated, theta, _, _ = fixture.generate(wrapper)
        self.assertEqual(generated['AM_ref_epoch_'], runtime.EPOCHS['GDR4'])
        self.assertEqual(generated['AM_PLX_ref'], 31.5)
        self.assertEqual(generated['AM_catalogs_obs_ref'][2], 31.5)
        self.assertEqual(generated['AM_METADATA']['reference_names'][generated['AM_iref_']], 'GDR4')
        self.assertEqual(set(generated['IAD_SOURCES']), {'GDR4'})
        self.assertEqual(generated['CATALOG_SOURCES'], {})
        self.assertTrue(np.isfinite(generated['loglike_AM'](theta)))


if __name__ == '__main__':
    unittest.main()
