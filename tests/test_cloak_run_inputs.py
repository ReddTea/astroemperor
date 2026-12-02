"""CLOAK modeling defaults use local GDR4 evidence and loaded RV read order."""

from hashlib import sha256
import json
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest

from astroemperor.cloak.run_inputs import apply_run_inputs


class CloakRunInputsTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.am = self.root / 'datafiles' / 'HIP123' / 'AM'
        self.am.mkdir(parents=True)
        self.sim = SimpleNamespace(
            read_loc=str(self.root), starname='HIP123', starmass=1., starmass_err=0.,
            _explicit_starmass=False, _explicit_starmass_err=False,
            data_wrapper={'RV': {'filenames': ['z_LICK.vels', 'a_KECK04.vels']},
                          'AM': {'PATH': str(self.am)}},
            stellar_info={'stellar_mass': {'value': 9., 'uncertainty': 2.,
                                          'source': 'diagnostic stellar patch'}})

    def write(self, name, data):
        path = self.am / name
        path.write_text(data if isinstance(data, str) else json.dumps(data))
        return path

    def test_filename_stems_follow_actual_loaded_order(self):
        audit = apply_run_inputs(self.sim)
        self.assertEqual(self.sim.instrument_names_RV, ['z_LICK', 'a_KECK04'])
        self.assertEqual(audit['rv_instruments']['read_order'], [
            {'instrument': 1, 'filename': 'z_LICK.vels', 'name': 'z_LICK'},
            {'instrument': 2, 'filename': 'a_KECK04.vels', 'name': 'a_KECK04'}])
        self.assertEqual(self.sim._cloak_run_inputs, audit)

    def test_empress_groups_are_mapped_by_exact_filename_not_manifest_order(self):
        record = {'rv_datasets': [{'filename': 'a_KECK04.vels', 'group': 'KECK04'},
                                  {'filename': 'z_LICK.vels', 'group': 'LICK'}]}
        audit = apply_run_inputs(self.sim, record)
        self.assertEqual(self.sim.instrument_names_RV, ['LICK', 'KECK04'])
        self.assertIn('exact filename', audit['rv_instruments']['source'])
        self.assertEqual(audit['rv_instruments']['read_order'], [
            {'instrument': 1, 'filename': 'z_LICK.vels', 'name': 'LICK'},
            {'instrument': 2, 'filename': 'a_KECK04.vels', 'name': 'KECK04'}])

    def test_empress_display_names_follow_loaded_order_and_preserve_groups(self):
        self.sim.data_wrapper['RV']['filenames'] = ['HIP123_9_K04-CLS.vels',
                                                   'HIP123_3_LICK-CLS.vels']
        record = {'rv_datasets': [
            {'filename': 'HIP123_3_LICK-CLS.vels', 'group': 'CLS_LICK',
             'instrument_order': 3, 'display_name': 'LICK-CLS'},
            {'filename': 'HIP123_9_K04-CLS.vels', 'group': 'CLS_KECK04',
             'instrument_order': 9, 'display_name': 'K04-CLS'}]}
        audit = apply_run_inputs(self.sim, record)
        self.assertEqual(self.sim.instrument_names_RV, ['K04-CLS', 'LICK-CLS'])
        self.assertEqual(audit['rv_instruments']['read_order'], [
            {'instrument': 1, 'filename': 'HIP123_9_K04-CLS.vels', 'name': 'K04-CLS',
             'group': 'CLS_KECK04'},
            {'instrument': 2, 'filename': 'HIP123_3_LICK-CLS.vels', 'name': 'LICK-CLS',
             'group': 'CLS_LICK'}])

    def test_empress_display_names_are_optional_per_dataset(self):
        record = {'rv_datasets': [
            {'filename': 'a_KECK04.vels', 'group': 'CLS_KECK04', 'display_name': 'K04-CLS'},
            {'filename': 'z_LICK.vels', 'group': 'CLS_LICK'}]}
        audit = apply_run_inputs(self.sim, record)
        self.assertEqual(self.sim.instrument_names_RV, ['CLS_LICK', 'K04-CLS'])
        self.assertNotIn('group', audit['rv_instruments']['read_order'][0])
        self.assertEqual(audit['rv_instruments']['read_order'][1]['group'], 'CLS_KECK04')

    def test_empress_explicit_display_names_must_be_nonempty_strings(self):
        for display_name in (None, '', ' \t ', 1, [], {}):
            record = {'rv_datasets': [
                {'filename': 'a_KECK04.vels', 'group': 'CLS_KECK04',
                 'display_name': display_name},
                {'filename': 'z_LICK.vels', 'group': 'CLS_LICK'}]}
            with self.subTest(display_name=display_name), self.assertRaisesRegex(
                    ValueError, 'nonempty display name'):
                apply_run_inputs(self.sim, record)

    def test_local_instrument_convention_strips_exact_target_then_optional_ordinal(self):
        self.sim.data_wrapper['RV']['filenames'] = [
            'HIP123_2_LICK.vels', 'HIP123_1_KECK04.vels', 'HIP123_TERRA_select.vels',
            'HIP123_3_TERRA2_select.vels', 'HIP1234_1_HARPS.vels', 'a_KECK04.vels',
            '1_LICK.vels', 'hip123_1_HARPS.vels']
        audit = apply_run_inputs(self.sim)
        self.assertEqual(self.sim.instrument_names_RV, [
            'LICK', 'KECK04', 'TERRA_select', 'TERRA2_select', 'HIP1234_1_HARPS',
            'a_KECK04', '1_LICK', 'hip123_1_HARPS'])
        self.assertEqual([row['filename'] for row in audit['rv_instruments']['read_order']],
                         self.sim.data_wrapper['RV']['filenames'])

    def test_local_short_tags_strip_instrument_order_and_keep_reduction_and_mask(self):
        self.sim.data_wrapper['RV']['filenames'] = [
            'HIP123_1_CARDR1.vels', 'HIP123_1_CARVIS.vels',
            'HIP123_4_COR-07DAC-G2.vels', 'HIP123_7_NEID-HR-E8-M2.vels',
            'HIP123_9_K04-HIR.vels']
        audit = apply_run_inputs(self.sim)
        self.assertEqual(self.sim.instrument_names_RV,
                         ['CARDR1', 'CARVIS', 'COR-07DAC-G2', 'NEID-HR-E8-M2', 'K04-HIR'])
        self.assertEqual(audit['rv_instruments']['filenames'],
                         self.sim.data_wrapper['RV']['filenames'])

    def test_empress_group_takes_precedence_over_local_filename_convention(self):
        self.sim.data_wrapper['RV']['filenames'] = ['HIP123_1_KECK04.vels']
        apply_run_inputs(self.sim, {'rv_datasets': [
            {'filename': 'HIP123_1_KECK04.vels', 'group': 'EMPRESS_KECK'}]})
        self.assertEqual(self.sim.instrument_names_RV, ['EMPRESS_KECK'])

    def test_empress_filenames_must_match_one_to_one(self):
        variants = [
            [{'filename': 'a_KECK04.vels', 'group': 'KECK04'}],
            [{'filename': 'a_KECK04.vels', 'group': 'KECK04'},
             {'filename': 'z_LICK.vels', 'group': 'LICK'},
             {'filename': 'extra.vels', 'group': 'EXTRA'}],
            [{'filename': 'a_KECK04.vels', 'group': 'KECK04'},
             {'filename': 'a_KECK04.vels', 'group': 'LICK'}],
            [{'filename': 'a_KECK04.VELS', 'group': 'KECK04'},
             {'filename': 'z_LICK.vels', 'group': 'LICK'}],
        ]
        for datasets in variants:
            with self.subTest(datasets=datasets), self.assertRaises(ValueError):
                apply_run_inputs(self.sim, {'rv_datasets': datasets})

    def test_bound_manifest_resolves_groups_and_checks_hash(self):
        record = {'folder': 'HIP123', 'rv_datasets': [
            {'filename': 'a_KECK04.vels', 'group': 'KECK04'},
            {'filename': 'z_LICK.vels', 'group': 'LICK'}]}
        manifest = self.root / 'manifest.json'
        manifest.write_text(json.dumps({'targets': {'HIP123': record}}))
        self.sim._empress_input = {'export_root': str(self.root), 'target': 'HIP123',
                                  'folder': 'HIP123',
                                  'manifest_sha256': sha256(manifest.read_bytes()).hexdigest()}
        apply_run_inputs(self.sim)
        self.assertEqual(self.sim.instrument_names_RV, ['LICK', 'KECK04'])
        manifest.write_text(manifest.read_text() + '\n')
        with self.assertRaisesRegex(ValueError, 'manifest changed'):
            apply_run_inputs(self.sim)

    def test_explicit_gdr4_mass_and_uncertainty_fill_model_with_provenance(self):
        path = self.write('local.csv', 'HIP,catalog,mass_flame,mass_flame_error\n'
                          '123,GDR4,.83,.07\n')
        audit = apply_run_inputs(self.sim)
        self.assertEqual((self.sim.starmass, self.sim.starmass_err), (.83, .07))
        self.assertFalse(self.sim._explicit_starmass)
        self.assertFalse(self.sim._explicit_starmass_err)
        source = audit['stellar_mass']['source']
        self.assertEqual(source['provenance']['file'], str(path.resolve()))
        self.assertEqual(source['provenance']['release_evidence'], {'catalog': 'GDR4'})
        self.assertEqual(source['provenance']['columns'], ['mass_flame', 'mass_flame_error'])
        self.assertEqual(self.sim._cloak_stellar_mass_source, source)

    def test_inferred_mass_file_and_exact_read_hash_are_bound_to_activity_inputs(self):
        path = self.write('gaia_dr4.csv', 'HIP,mass,e_mass\n123,.83,.07\n')
        rv_source = {'path': str(self.root / 'rv.vels'), 'sha256': 'existing-rv-hash'}
        self.sim.activity_input_files = [dict(rv_source)]
        audit = apply_run_inputs(self.sim)
        expected_hash = sha256(path.read_bytes()).hexdigest()
        self.assertEqual(audit['stellar_mass']['source']['provenance']['sha256'], expected_hash)
        self.assertEqual(self.sim.activity_input_files, [rv_source,
                         {'path': str(path.resolve()), 'sha256': expected_hash}])
        apply_run_inputs(self.sim)
        self.assertEqual(len(self.sim.activity_input_files), 2)
        path.write_text('HIP,mass,e_mass\n123,.93,.08\n')
        apply_run_inputs(self.sim)
        self.assertEqual(self.sim.activity_input_files[1],
                         {'path': str(path.resolve()), 'sha256': sha256(path.read_bytes()).hexdigest()})
        self.assertEqual(len(self.sim.activity_input_files), 2)

    def test_unused_catalogue_mass_is_not_added_to_activity_input_files(self):
        path = self.write('gaia_dr4.csv', 'HIP,mass,e_mass\n123,.83,.07\n')
        self.sim.starmass = 1.1
        self.sim._explicit_starmass = True
        self.sim.activity_input_files = []
        audit = apply_run_inputs(self.sim)
        self.assertEqual(self.sim.activity_input_files, [])
        self.assertEqual(audit['stellar_mass']['source']['provenance']['sha256'],
                         sha256(path.read_bytes()).hexdigest())

    def test_release_bearing_filename_is_explicit_evidence(self):
        self.write('gaia_dr4.csv', 'HIP,mass,e_mass\n123,.83,.07\n')
        apply_run_inputs(self.sim)
        self.assertEqual((self.sim.starmass, self.sim.starmass_err), (.83, .07))

    def test_common_stellar_mass_and_uncertainty_column_aliases(self):
        for value_column, error_column in (
                ('mass', 'mass_err'), ('mass', 'mass_error'), ('mass', 'e_mass'),
                ('starmass', 'starmass_err'), ('mass_flame', 'mass_flame_error'),
                ('stellar_mass', 'stellar_mass_error')):
            with self.subTest(value=value_column, uncertainty=error_column):
                self.write('gaia_dr4.csv',
                           f'HIP,{value_column},{error_column}\n123,.83,.07\n')
                apply_run_inputs(self.sim)
                self.assertEqual((self.sim.starmass, self.sim.starmass_err), (.83, .07))

    def test_old_release_unknown_release_and_epoch_guess_never_fill_mass(self):
        self.write('gaia_dr3.csv', 'HIP,mass,e_mass\n123,.8,.1\n')
        self.write('local.json', {'HIP': '123', 'stellar_mass': 1.2})
        self.write('HIP123_hipgaia.hg123', 'ref_epoch mass mass_error ID\n'
                   '2457936.875 .9 .02 9007199254740993\n')
        apply_run_inputs(self.sim)
        self.assertIsNone(self.sim.starmass)
        self.assertIsNone(self.sim.starmass_err)
        self.assertIsNone(self.sim._cloak_stellar_mass_source)

    def test_old_row_is_not_promoted_by_gdr4_filename(self):
        self.write('gaia_dr4.csv', 'HIP,catalog,mass,e_mass\n123,GDR3,.8,.1\n')
        apply_run_inputs(self.sim)
        self.assertIsNone(self.sim.starmass)

    def test_gdr4_catalogue_table_allows_release_specific_source_ids(self):
        self.write('HIP123_hipgaia.catalogues',
                   'catalog ref_epoch mass mass_err ID\n'
                   'HIPP2 2448348.75 nan nan 123\n'
                   'GDR2 2457206 .6 .03 9007199254740991\n'
                   'GDR3 2457388.5 .7 .04 9007199254740992\n'
                   'GDR4 2457936.875 .8 .05 9007199254740993\n')
        apply_run_inputs(self.sim)
        self.assertEqual((self.sim.starmass, self.sim.starmass_err), (.8, .05))

    def test_mass_reference_to_older_release_is_not_promoted_by_row_release(self):
        self.write('gaia_dr4.csv', 'HIP,catalog,mass,e_mass,mass_reference\n'
                   '123,GDR4,.83,.07,FLAME_DR3\n')
        apply_run_inputs(self.sim)
        self.assertIsNone(self.sim.starmass)

    def test_catalogue_bounds_do_not_become_gaussian_error_or_inherit_old_sigma(self):
        self.write('gaia_dr3.csv', 'HIP,mass,mass_error\n123,.8,.1\n')
        self.write('gaia_dr4.csv', 'HIP,mass,mass_lower,mass_upper\n123,.9,.8,1.1\n')
        audit = apply_run_inputs(self.sim)
        self.assertEqual(self.sim.starmass, .9)
        self.assertIsNone(self.sim.starmass_err)
        self.assertEqual(audit['stellar_mass']['source']['uncertainty_lower_bound'], .8)
        self.assertEqual(audit['stellar_mass']['source']['uncertainty_upper_bound'], 1.1)

    def test_explicit_model_mass_is_authoritative(self):
        self.write('gaia_dr4.csv', 'HIP,mass,e_mass\n123,.83,.07\n')
        self.sim.starmass, self.sim.starmass_err = 1.1, .2
        self.sim._explicit_starmass = self.sim._explicit_starmass_err = True
        audit = apply_run_inputs(self.sim)
        self.assertEqual((self.sim.starmass, self.sim.starmass_err), (1.1, .2))
        self.assertEqual(audit['stellar_mass']['assignment'], 'explicit Simulation.starmass preserved')

    def test_explicit_uncertainty_is_preserved_independently_of_catalogue_mass(self):
        self.write('gaia_dr4.csv', 'HIP,mass,e_mass\n123,.83,.07\n')
        for uncertainty in (.2, None):
            with self.subTest(uncertainty=uncertainty):
                self.sim.starmass_err = uncertainty
                self.sim._explicit_starmass_err = True
                audit = apply_run_inputs(self.sim)
                self.assertEqual(self.sim.starmass, .83)
                self.assertEqual(self.sim.starmass_err, uncertainty)
                self.assertFalse(self.sim._explicit_starmass)
                self.assertTrue(self.sim._explicit_starmass_err)
                mass = audit['stellar_mass']
                self.assertEqual(mass['uncertainty'], .07)
                self.assertEqual(mass['assigned_uncertainty'], uncertainty)
                self.assertEqual(mass['assigned_uncertainty_source'], 'Simulation.starmass_err')
                self.assertEqual(mass['uncertainty_assignment'],
                                 'explicit Simulation.starmass_err preserved')

    def test_explicit_uncertainty_is_preserved_when_catalogue_mass_is_unavailable(self):
        self.sim.starmass_err = .2
        self.sim._explicit_starmass_err = True
        audit = apply_run_inputs(self.sim)
        self.assertIsNone(self.sim.starmass)
        self.assertEqual(self.sim.starmass_err, .2)
        self.assertTrue(self.sim._explicit_starmass_err)
        self.assertEqual(audit['stellar_mass']['assignment'], 'unavailable')
        self.assertEqual(audit['stellar_mass']['assigned_uncertainty'], .2)
        self.assertEqual(audit['stellar_mass']['assigned_uncertainty_source'], 'Simulation.starmass_err')

    def test_conflicting_gdr4_measurements_are_unavailable(self):
        self.write('gaia_dr4_a.csv', 'HIP,mass,e_mass\n123,.83,.07\n')
        self.write('gaia_dr4_b.csv', 'HIP,mass,e_mass\n123,.93,.07\n')
        audit = apply_run_inputs(self.sim)
        self.assertIsNone(self.sim.starmass)
        self.assertEqual(audit['stellar_mass']['reason'], 'conflicting_GDR4_stellar_mass_measurements')

    def test_equal_gdr4_mass_values_prefer_source_with_available_sigma(self):
        self.write('HIP123_catalogue.hg234', 'catalog mass ID\nGDR4 .9 123\n')
        complete = self.write('stellar.csv', 'HIP,catalog,mass,e_mass\n123,GDR4,.9,.03\n')
        self.sim.activity_input_files = []
        audit = apply_run_inputs(self.sim)
        self.assertEqual((self.sim.starmass, self.sim.starmass_err), (.9, .03))
        self.assertEqual(audit['stellar_mass']['matching_sources'], 2)
        provenance = audit['stellar_mass']['source']['provenance']
        self.assertEqual(provenance['file'], str(complete.resolve()))
        self.assertEqual(provenance['sha256'], sha256(complete.read_bytes()).hexdigest())
        self.assertEqual(self.sim.activity_input_files,
                         [{'path': str(complete.resolve()), 'sha256': provenance['sha256']}])

    def test_equal_gdr4_mass_with_different_known_sigmas_remains_conflict(self):
        self.write('gaia_dr4_a.csv', 'HIP,mass,e_mass\n123,.9,.03\n')
        self.write('gaia_dr4_b.csv', 'HIP,mass,e_mass\n123,.9,.04\n')
        audit = apply_run_inputs(self.sim)
        self.assertIsNone(self.sim.starmass)
        self.assertIsNone(self.sim.starmass_err)
        self.assertEqual(audit['stellar_mass']['reason'], 'conflicting_GDR4_stellar_mass_measurements')

    def test_mass_is_unavailable_for_a_different_target(self):
        self.write('gaia_dr4.csv', 'HIP,mass,e_mass\n124,.83,.07\n')
        apply_run_inputs(self.sim)
        self.assertIsNone(self.sim.starmass)

    def test_repeated_application_does_not_make_catalogue_mass_explicit(self):
        self.write('gaia_dr4.csv', 'HIP,mass,e_mass\n123,.83,.07\n')
        apply_run_inputs(self.sim)
        self.write('gaia_dr4.csv', 'HIP,mass,e_mass\n123,.93,.08\n')
        apply_run_inputs(self.sim)
        self.assertEqual((self.sim.starmass, self.sim.starmass_err), (.93, .08))
        self.assertFalse(self.sim._explicit_starmass)

    def test_am_path_falls_back_when_only_rv_data_were_loaded(self):
        del self.sim.data_wrapper['AM']
        self.write('gaia_dr4.csv', 'HIP,mass,e_mass\n123,.83,.07\n')
        apply_run_inputs(self.sim)
        self.assertEqual(self.sim.starmass, .83)

    def test_bound_raw_target_is_used_for_catalogue_row_selection(self):
        self.sim.starname = 'HD%20123'
        self.sim._empress_input = {'target': 'HD 123'}
        self.write('gaia_dr4.csv', 'target,mass,e_mass\nHD_123,.83,.07\n')
        # A supplied, already-verified record avoids unrelated manifest access.
        record = {'rv_datasets': [{'filename': 'a_KECK04.vels', 'group': 'KECK04'},
                                  {'filename': 'z_LICK.vels', 'group': 'LICK'}]}
        apply_run_inputs(self.sim, record)
        self.assertEqual(self.sim.starmass, .83)


if __name__ == '__main__':
    unittest.main()
