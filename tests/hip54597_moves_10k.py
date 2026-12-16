"""HIP54597 blind GDR4_ONLY move and temperature comparison.

Run with the EMPEROR environment: python hip54597_moves_10k.py [output_directory]
For the parameterisation-1 SAR screen: python hip54597_moves_10k.py --p1 [trial ...]
Each completed directory is self-contained for analysis. Choose a fresh root
to repeat the experiment. Existing complete trials with identical settings
are skipped on resume. No edits to the source notebook or existing runs.
"""
import os
for name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS',
             'VECLIB_MAXIMUM_THREADS', 'NUMBA_NUM_THREADS'):
    os.environ[name] = '1'

import contextlib
import hashlib
import importlib
import io
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
import numpy as np

BASE = Path(__file__).resolve().parent
DEFAULT = BASE / 'datalogs/HIP54597/moves_10k_GDR4_ONLY'
P1_ROOT = BASE / 'datalogs/HIP54597/sar_p1_10k_GDR4_ONLY'
NOTEBOOK = BASE / 'perf_test_hip54597.ipynb'
SETUP = [12, 256, 10_000, 1]
SEED = 1234
WORKERS = 8


def cases():
    # name, weights (Stretch, DE, snooker), adaptation, tau, nu, freeze after
    tri = (.4, .5, .1)
    return [
        ('linear', (1., 0., 0.), 'SAR', 1000, 1., None),
        ('stretch', (1., 0., 0.), 'SAR', 300, 1., None),
        ('de', (0., 1., 0.), 'SAR', 300, 1., None),
        ('stretch_de', (.4, .6, 0.), 'SAR', 300, 1., None),
        ('snooker10', tri, 'SAR', 300, 1., None),
        ('snooker30', (.4, .3, .3), 'SAR', 300, 1., None),
        ('short_sar', tri, 'SAR', 50, 1., None),
        ('freeze', tri, 'SAR', 300, 1., 5000),
        ('fixed', tri, 'NONE', 300, 1., None),
        ('etl', tri, 'ETL', 50, 10., None),
    ]


def p1_cases():
    """Hold the initial ladder and Stretch scale fixed across comparisons."""
    tri = (.4, .5, .1)
    return [
        ('mix10', tri, 'SAR', 300, 1., None),
        ('mix00', (.4, .6, 0.), 'SAR', 300, 1., None),
        ('mix30', (.4, .3, .3), 'SAR', 300, 1., None),
        ('tau100', tri, 'SAR', 100, 1., None),
        ('nu2', tri, 'SAR', 300, 2., None),
        ('tau1000', tri, 'SAR', 1000, 1., None),
        ('nu15', tri, 'SAR', 300, 1.5, None),
        ('de70', (.2, .7, .1), 'SAR', 300, 2., None),
        # Paired Stretch / DESnooker trials (no standalone DE).
        ('sn40a', (.6, 0., .4), 'SAR', 300, 1., None),
        ('sn60a', (.4, 0., .6), 'SAR', 300, 1., None),
        ('sn40b', (.6, 0., .4), 'SAR', 300, 2.56, None),
        ('sn60b', (.4, 0., .6), 'SAR', 300, 2.56, None),
        ('sn40c', (.6, 0., .4), 'SAR', 1000, 2.56, None),
        ('sn60c', (.4, 0., .6), 'SAR', 1000, 2.56, None),
        # Restore standalone DE at fixed nu = 2.56.
        ('de50b', tri, 'SAR', 300, 2.56, None),
        ('de40b', (.4, .4, .2), 'SAR', 300, 2.56, None),
        ('de50c', tri, 'SAR', 1000, 2.56, None),
        ('de40c', (.4, .4, .2), 'SAR', 1000, 2.56, None),
    ]


def model_context():
    cells = {c['id']: ''.join(c['source']) for c in json.loads(NOTEBOOK.read_text())['cells']}
    env = {}
    for key in ('3fbc9b3b', 'load-fixtures', 'f24f80e4', 'sar-config'):
        exec(compile(cells[key], str(NOTEBOOK), 'exec'), env)
    return env


def sample(script, folder):
    from reddemcee import _ckernels
    assert hasattr(_ckernels, 'de_snooker')
    info = json.loads((folder / 'configuration.json').read_text())
    cfg = info['engine_config']
    sys.path.insert(0, str(script.parent))
    model = importlib.import_module(script.stem)
    s = model.sampler
    assert s.vectorise_workers == WORKERS and s.batch_temperatures and not s.jit
    assert s.config_adaptation_mode == cfg['adapt_mode']
    np.testing.assert_allclose(s._weights, [m['weight'] for m in cfg['moves']])
    nt, nw, n, _ = cfg['setup']
    start_path = folder.parent / 'initial.npy'
    if not start_path.exists():
        np.save(start_path, model.p1)
    p0 = np.load(start_path)
    np.testing.assert_array_equal(p0, model.p1)
    info['start_sha256'] = hashlib.sha256(p0.tobytes()).hexdigest()
    beta = np.empty((nt, n))
    swaps = np.empty((n, nt-1))
    smd = np.empty_like(swaps)
    elapsed = np.empty(n)
    # Full cold period, amplitude, eccentricity and lnL; all-parameter
    # ensemble means and a thin cold snapshot for distribution checks.
    cold = np.empty((n, nw, 4))
    means = np.empty((n, p0.shape[2]))
    thin = np.empty((n//25, nw, p0.shape[2]))
    start = time.perf_counter()
    for i, state in enumerate(s.sample(p0, nsweeps=n, nsteps=1, store=False)):
        beta[:, i] = state.betas
        swaps[i], smd[i] = s.ts_accepted, s.smd
        x = state[0].coords
        cold[i, :, :2] = x[:, :2]
        cold[i, :, 2] = (x[:, 3]**2 + x[:, 4]**2
                         if info.get('keplerian_parameterisation') == 1 else x[:, 3])
        cold[i, :, 3] = state[0].log_like
        means[i] = x.mean(axis=0)
        if (i+1) % 25 == 0:
            thin[i//25] = x
        elapsed[i] = time.perf_counter() - start
        if i+1 == info['freeze_after']:
            s.select_adjustment('NONE')
        if (i+1) % 2500 == 0:
            print(f'{folder.name} {i+1:5d}: {elapsed[i]:.1f}s, cold median lnL '
                  f'{np.median(cold[i-99:i+1, :, 3]):.2f}, median P '
                  f'{np.median(cold[i-99:i+1, :, 0]):.2f}', flush=True)
    assert np.all(np.isfinite(cold)) and np.all(np.isfinite(beta))
    assert np.all(np.diff(beta, axis=0)<0) and np.all(beta[0]==1) and np.all(beta[-1]==0)
    assert np.all((swaps >= 0.) & (swaps <= 1.)) and np.isfinite(smd).all()
    np.savez_compressed(folder / 'history.npz', beta=beta, swaps=swaps, smd=smd,
                        logl=np.median(cold[:, :, 3], axis=1), elapsed=elapsed, seconds=elapsed[-1])
    np.save(folder / 'cold.npy', cold)
    np.savez(folder / 'diagnostics.npz', means=means, thin=thin)
    (folder / 'settings.json').write_text(json.dumps(info, indent=2))


def run(root, *, parameterisation=0, trials=None):
    root.mkdir(exist_ok=True, parents=True)
    env = model_context()
    target = env['TARGET']
    schedule = p1_cases() if parameterisation == 1 else cases()
    if trials:
        unknown = set(trials) - {case[0] for case in schedule}
        if unknown:
            raise ValueError(f'Unknown trials: {sorted(unknown)}')
        schedule = [case for case in schedule if case[0] in trials]
    for label, weights, mode, tau, nu, freeze in schedule:
        folder = root / label
        folder.mkdir(exist_ok=True)
        ladder = 'linear' if label == 'linear' else 'pilot'
        options = [dict(name='stretch', a=2. if label=='linear' else 1.6),
                   dict(name='de'), dict(name='snooker', gammas=1.7)]
        moves = [dict(m, weight=w) for m, w in zip(options, weights) if w]
        cfg = dict(setup=SETUP, seed=SEED, progress=False, vectorise=True, vectorise_workers=WORKERS,
                   batch_temperatures=True, jit=False, adapt_mode=mode, adapt_tau=tau, adapt_nu=nu,
                   betas=env['SAR_LADDERS'][ladder], moves=moves, smd_history=True, tsw_history=True)
        spec = dict(trial=label, target=target, mode='GDR4_ONLY', engine_config=cfg, burnin=.5,
                    ladder=ladder, freeze_after=freeze, window=100, planet_limits=env['PLANET_LIMITS'])
        if parameterisation == 1:
            spec['keplerian_parameterisation'] = 1
        if (folder/'settings.json').exists():
            saved = json.loads((folder/'settings.json').read_text())
            assert all(saved[k] == v for k,v in spec.items()), 'Choose a new directory for changed settings'
            continue
        print('Starting', label, flush=True)
        with tempfile.TemporaryDirectory(prefix='hip10k-') as tmp, contextlib.chdir(tmp):
            shutil.copytree(BASE/'datafiles'/target, Path('datafiles')/target)
            with contextlib.redirect_stdout(io.StringIO()):
                sim = env['make_simulation']('GDR4_ONLY')
                sim.keplerian_parameterisation = parameterisation
                sim.save_loc = tmp + '/'
                sim.engine_config.update(cfg)
                sim.prepare_joint_model(1)
                sim._prepare_run()
                sim.write_script()
            spec['parameters'] = [p.name for block in sim.model for p in block if p.fixed is None]
            expected = (['Ecc_sin 1', 'Ecc_cos 1'] if parameterisation == 1
                        else ['Eccentricity 1', 'Longitude 1'])
            assert spec['parameters'][:5] == ['Period 1', 'Amplitude 1', 'Phase 1', *expected]
            (folder/'configuration.json').write_text(json.dumps(spec, indent=2))
            subprocess.run([sys.executable, str(Path(__file__).resolve()), '--sample',
                            str(sim._temp_script_path().resolve()), str(folder)], check=True)


if __name__ == '__main__':
    if sys.argv[1:2] == ['--sample']:
        sample(Path(sys.argv[2]), Path(sys.argv[3]))
    elif sys.argv[1:2] == ['--p1']:
        run(P1_ROOT, parameterisation=1, trials=sys.argv[2:])
    else:
        run(Path(sys.argv[1]).resolve() if len(sys.argv)>1 else DEFAULT)
