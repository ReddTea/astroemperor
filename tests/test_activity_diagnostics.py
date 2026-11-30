"""Focused advisory numerical checks; no plotting, catalogue, or sampler required."""
import csv
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from astroemperor.controller.activity import (
    analyze, periodogram, save_results, sinusoidal_fit, spectral_window, suspect_periods,
)


class ActivityNumericalTests(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(341)
        self.t = np.sort(self.rng.uniform(0., 250., 180))
        self.y = 8.*np.sin(2.*np.pi*self.t/17.3 + .4)
        self.e = np.full(len(self.t), .3)
        self.config = dict(period_min=1.1, period_max=1000., samples_per_peak=10.,
                           max_frequencies=6000, max_window_frequencies=6000,
                           alias_max_comparisons=8, seed=82)

    def record(self, y=None, indices=None):
        return dict(instrument=1,label='test',time=self.t,rv=self.y if y is None else y,
                    rv_error=self.e,indices=indices or [])

    def test_irregular_injection_recovered_with_conditional_fap(self):
        result = periodogram(self.t,self.y+self.rng.normal(0,.3,len(self.t)),self.e,
                             config=self.config)
        peak = result['candidates'][0]
        self.assertLess(abs(1./peak['period']-1./17.3),1./np.ptp(self.t))
        self.assertTrue(peak['significant'])
        self.assertIn('known_gaussian',result['fap_method'])
        self.assertIn('never probability',result['fap_null_assumptions'])
        spacing = np.diff(result['frequencies'])
        np.testing.assert_allclose(spacing,spacing[0],rtol=1.e-9)

    def test_instrument_offsets_equal_direct_joint_least_squares(self):
        groups = np.repeat([1,2],len(self.t)//2)
        y = self.y + np.where(groups==1,1000.,-300.)
        frequencies = np.array([1./17.3,1./23.,1./80.])
        got = periodogram(self.t,y,self.e,groups,self.config,frequencies=frequencies)
        null = np.column_stack([groups==1,groups==2]).astype(float)
        nulfit = np.linalg.lstsq(null/self.e[:,None],y/self.e,rcond=None)[0]
        chi0 = np.sum(((y-null@nulfit)/self.e)**2)
        for freq,power in zip(frequencies,got['powers']):
            angle = 2.*np.pi*(self.t-self.t.min())*freq
            design = np.column_stack([null,np.sin(angle),np.cos(angle)])
            fit = np.linalg.lstsq(design/self.e[:,None],y/self.e,rcond=None)[0]
            expected = 1.-np.sum(((y-design@fit)/self.e)**2)/chi0
            self.assertAlmostEqual(power,expected,places=10)
        fit = sinusoidal_fit(self.t,y,self.e,17.3,groups)
        self.assertAlmostEqual(fit['amplitude'],8.,places=8)
        self.assertAlmostEqual(fit['offsets']['1'],1000.,places=8)
        self.assertAlmostEqual(fit['offsets']['2'],-300.,places=8)

    def test_missing_errors_do_not_invent_fap_and_constants_skip(self):
        no_errors = periodogram(self.t,self.y,config=self.config)
        self.assertIsNone(no_errors['fap_method'])
        self.assertTrue(all(p['fap'] is None for p in no_errors['candidates']))
        self.assertEqual(periodogram(self.t,np.ones(len(self.t)),self.e)['skipped_reason'],
                         'constant_within_instruments')
        self.assertEqual(periodogram(self.t[:3],self.y[:3],self.e[:3])['skipped_reason'],
                         'insufficient_valid_observations')
        values = self.y.copy(); values[::3] = np.nan
        errors = self.e.copy(); errors[1::3] = np.nan
        result = periodogram(self.t,values,errors,config=self.config)
        self.assertEqual(result['observation_count'],len(self.t)//3)
        self.assertEqual(result['excluded_count'],len(self.t)*2//3)

    def test_daily_sampling_aliases_and_exact_window_anchors(self):
        time = np.sort(self.rng.choice(np.arange(350),160,replace=False)) + self.rng.normal(0,.015,160)
        rv = 10.*np.sin(2.*np.pi*.12*time+.3)
        record = dict(instrument=1,label='daily',time=time,rv=rv,rv_error=np.full(160,.2),indices=[])
        result = analyze([record],config=self.config)
        window = next(w for w in result['windows'] if w['instrument']=='combined')
        self.assertIn(1.,window['frequencies']); self.assertIn(2.,window['frequencies'])
        self.assertTrue(any(abs(p['frequency']-1.)<1./np.ptp(time) for p in window['candidates']))
        aliases = [r for r in result['suspects'] if r['Origin']=='sampling_alias']
        self.assertTrue(any(abs(r['frequency']-.88)<2./np.ptp(time) for r in aliases))
        self.assertTrue(all(r['FAP'] is None for r in aliases))
        self.assertLessEqual(len(result['alias_diagnostics']),self.config['alias_max_comparisons'])
        self.assertTrue(result['alias_diagnostics'])
        self.assertEqual(result['alias_diagnostics'][0]['instrument'],'combined')
        self.assertTrue(any(row['Matches RV'] for row in aliases))
        main_lobe=[p for p in window['candidates'] if p['main_lobe']]
        self.assertTrue(main_lobe)
        self.assertTrue(all(p['poorly_resolved'] and not p['alias_eligible'] for p in main_lobe))
        self.assertTrue(all(row['window_frequency']>=1./window['baseline_days'] for row in aliases if row['instrument']=='combined'))
        self.assertTrue(all(row['window_frequency']>=1./window['baseline_days'] for row in result['alias_diagnostics'] if row['instrument']=='combined'))
        main_rows=[row for row in result['suspects'] if row['Origin']=='sampling_window' and row.get('main_lobe')]
        self.assertTrue(all(row['resolution_limitations'] for row in main_rows))

    def test_stellar_associations_and_partial_cycle_flags(self):
        index = dict(id='ha',canonical_name='Halpha',original_label='H_alpha',
                     values=self.y,errors=self.e,available=np.ones(len(self.t),bool))
        result = analyze([self.record(indices=[index])],stellar={'fields':{
            'rotation_period':{'value':17.3,'uncertainty':.2},
            'magnetic_cycle_period':{'value':900.,'uncertainty':None}}},config=self.config)
        rotation = [r for r in result['suspects'] if r['Origin']=='stellar_rotation_harmonic_1'][0]
        self.assertTrue(rotation['Matches RV']); self.assertIsNone(rotation['FAP'])
        self.assertEqual(rotation['fundamental_period'],17.3)
        activity = [r for r in result['suspects'] if r['Origin']=='activity_index']
        self.assertTrue(any(r['classification']=='possible_rotation' for r in activity))
        long = periodogram(self.t,self.t*.01+self.rng.normal(0,.01,len(self.t)),self.e,config=self.config)
        self.assertTrue(long['candidates'][0]['poorly_resolved'])

    def test_raw_missing_values_residual_types_and_strict_serialization(self):
        values=self.y.copy(); values[0]=np.nan
        index=dict(id='u1',canonical_name='unknown',original_label='mystery',values=values,
                   errors=None,available=np.isfinite(values))
        record=self.record(indices=[index]); residual=self.rng.normal(0,.3,len(self.t))
        result=analyze([record],config=self.config,rv_override={1:residual},stage='deterministic_residual')
        self.assertIsNone(result['inputs'][0]['indices'][0]['values'][0])
        self.assertFalse(result['inputs'][0]['indices'][0]['available'][0])
        self.assertTrue(all(p['residual_type']=='deterministic_residual' for p in result['periodograms'] if p['kind']=='residual'))
        self.assertEqual(result['rv_override']['1'],residual.tolist())
        with tempfile.TemporaryDirectory() as folder:
            paths=save_results(result,folder)
            loaded=json.loads(Path(paths['diagnostics']).read_text())
            self.assertIsNone(loaded['inputs'][0]['indices'][0]['values'][0])
            with open(paths['suspect_periods']) as handle:
                self.assertEqual(next(csv.reader(handle))[:4],['Period','Origin','FAP','Matches RV'])

    def test_correlations_bootstrap_bounds_lags_and_season_boundaries(self):
        index=dict(id='bis',canonical_name='BIS',original_label='BIS',values=self.y,
                   errors=self.e,available=np.ones(len(self.t),bool))
        config=dict(self.config,correlation_bootstraps=500,max_bootstraps=11,
                    correlation_block_length=4,lag_enabled=True,lag_max_pairs=150,
                    lag_min_pairs=10,season_boundaries=[125.])
        result=analyze([self.record(indices=[index])],config=config)
        rows=result['correlations']
        self.assertTrue(all(r['resampling']['replicates']<=11 for r in rows if 'resampling' in r))
        self.assertTrue(any(r['pvalue'] is not None for r in rows))
        self.assertEqual({r['season'] for r in rows},{'all','season_0','season_1'})
        self.assertTrue(all(r['pair_count']<=150 for r in result['lag_diagnostics']))
        self.assertTrue(all(r['pvalue'] is None for r in result['lag_diagnostics']))
        repeated=analyze([self.record(indices=[index])],config=config)
        self.assertEqual(rows,repeated['correlations'])

    def test_rv_availability_applies_to_correlation_and_periodogram(self):
        index=dict(id='ha',canonical_name='Halpha',original_label='HA',values=self.y,
                   errors=None,available=np.ones(len(self.t),bool))
        record=self.record(indices=[index]); available=np.ones(len(self.t),bool)
        available[:10]=False; record['rv_available']=available
        result=analyze([record],config=self.config)
        self.assertTrue(all(p['observation_count']==170 for p in result['periodograms'] if p['kind']=='rv'))
        self.assertTrue(all(r['sample_count']==170 for r in result['correlations']))
        self.assertTrue(all(w['observation_count']==170 for w in result['windows']))

    def test_short_instrument_matching_uses_its_own_resolution(self):
        def pg(instrument,baseline,frequency,name):
            return dict(kind='rv',instrument=instrument,baseline_days=baseline,candidates=[dict(
                id=name,rank=1,period=1./frequency,frequency=frequency,power=.8,
                frequency_resolution=1./baseline,poorly_resolved=False)])
        result=suspect_periods([pg(1,20.,.1,'short'),pg('combined',1000.,.2,'combined')],[],
                              stellar={'rotation_period':{'value':1./.12}},
                              config=dict(self.config,alias_max_comparisons=0))
        fundamental=next(r for r in result if r['Origin']=='stellar_rotation_harmonic_1')
        self.assertIn('short',fundamental['matched_rv_candidate_ids'])
        short_match=next(m for m in fundamental['matches'] if m['rv_candidate_id']=='short')
        self.assertAlmostEqual(short_match['frequency_tolerance'],.05)

    def test_predicted_alias_preserves_parent_without_claiming_frequency_match(self):
        parent=dict(id='rv:parent',rank=1,period=10.,frequency=.1,power=.9,
                    frequency_resolution=.01,poorly_resolved=False)
        pg=dict(kind='rv',instrument='combined',baseline_days=100.,candidates=[parent])
        dc=dict(id='window:dc',period=20000.,frequency=.00005,power=1.,
                frequency_resolution=.01,main_lobe=True,poorly_resolved=True,alias_eligible=False,
                resolution_limitation='Unresolved main lobe.')
        daily=dict(id='window:daily',period=1.,frequency=1.,power=.8,
                   frequency_resolution=.01,main_lobe=False,poorly_resolved=False,alias_eligible=True)
        window=dict(instrument='combined',baseline_days=100.,candidates=[dc,daily])
        result=suspect_periods([pg],[window],config=self.config)
        aliases=[row for row in result if row['Origin']=='sampling_alias']
        self.assertEqual(len(aliases),2)
        self.assertTrue(all(row['window_frequency']==1. for row in aliases))
        self.assertTrue(all(row['parent_signal_id']=='rv:parent' and row['parent_period']==10. for row in aliases))
        self.assertTrue(all(not row['Matches RV'] and row['matched_rv_candidate_ids']==[] for row in aliases))
        self.assertTrue(all(row['FAP'] is None for row in aliases))


if __name__=='__main__':
    unittest.main()
