"""Measure HIP54597 RAM and HDF5 sampling plus HDF5 postprocessing on macOS.

Run HIP_BENCHMARK=trial1 python hip54597_memory_10k.py. Each label resumes
completed cases; change the label to rerun. Inputs are from the 10k notebook.
The RAM case does not time the optional export; postprocessing uses the HDF5
case once both samplers have stored their full histories. No plots or evidence.
"""
from hip54597_moves_10k import BASE, model_context, SETUP, SEED, WORKERS
import ctypes
import contextlib
import hashlib
import importlib
import io
import json
import os
from pathlib import Path
import resource
import shutil
import subprocess
import sys
import tempfile
import threading
import time

import numpy as np
import psutil

OUT = BASE / 'datalogs/HIP54597/memory_p1_442_10k' / os.environ.get('HIP_BENCHMARK','optimised')
HERE = Path(__file__).resolve()


def measure(script, disk, output):
    sys.path.insert(0, str(script.parent))
    m = importlib.import_module(script.stem)
    s = m.sampler
    name = type(s.backend).__name__
    assert name == ('PTHDFBackend' if disk else 'PTBackend'), name
    assert s.backend.iteration == 0 and s.vectorise_workers == 8 and s.batch_temperatures
    np.testing.assert_allclose(s._weights, [.4,.4,.2])
    proc = psutil.Process()
    peak = dict(parent=0, tree=0, children=0, workers=0)
    lib = ctypes.CDLL('/usr/lib/libproc.dylib')
    def footprint(pid):
        # rusage_info_v2: 16-byte UUID then 8 uint64 fields through ri_phys_footprint.
        buf = (ctypes.c_uint64*128)()
        if lib.proc_pid_rusage(pid, 2, ctypes.byref(buf)) != 0:
            return 0
        return buf[9]
    footprints = dict(parent=0, tree=0, children=0)
    stop = threading.Event()
    samples = []
    def sample_memory():
        parent = proc.memory_info().rss
        main_fp = footprint(proc.pid)
        other_fp = 0
        other = count = 0
        for p in proc.children(recursive=True):
            try:
                other += p.memory_info().rss
                other_fp += footprint(p.pid)
                count += int('spawn_main' in ' '.join(p.cmdline()))
            except psutil.Error:
                pass
        for k, v in zip(('parent','tree','children','workers'), (parent,parent+other,other,count)):
            peak[k] = max(peak[k], v)
        for k, v in zip(('parent','tree','children'), (main_fp,main_fp+other_fp,other_fp)):
            footprints[k] = max(footprints[k],v)
        samples.append((time.perf_counter()-t0,parent,other,count,main_fp,other_fp))

    def monitor():
        report = 20
        while not stop.wait(.1):
            sample_memory()
            if time.perf_counter()-t0 > report:
                print(name,report,'s', 'peak tree GiB',round(peak['tree']/2**30,3), 'footprint GiB',round(footprints['tree']/2**30,3),flush=True)
                report += 20
    before = proc.memory_info().rss
    initial_fp = footprint(proc.pid)
    initial = hashlib.sha256(np.asarray(m.p1).tobytes()).hexdigest()
    print(name,'starting',np.shape(m.p1),s._weights,initial[:12],flush=True)
    t0 = time.perf_counter()
    thread = threading.Thread(target=monitor,daemon=True)
    thread.start()
    start = time.perf_counter()
    try:
        s.run_mcmc(m.p1, nsweeps=10000, nsteps=1, progress=False, store=True)
        elapsed = time.perf_counter()-start
    finally:
        stop.set()
        thread.join()
    sample_memory()
    highwater = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if sys.platform != 'darwin':
        highwater *= 1024
    assert s.backend.iteration == 10000 and peak['workers']==8
    files = list(Path.cwd().rglob('*.h5'))
    result = dict(backend=name, seconds=elapsed, peak_rss_bytes=peak, peak_footprint_bytes=footprints,
                  initial_footprint_bytes=initial_fp, initial_rss_bytes=before,
                  parent_high_water_bytes=highwater, sweeps=int(s.backend.iteration), start_hash=initial,
                  hdf_files=len(files), hdf_bytes=sum(f.stat().st_size for f in files))
    print('Finished sampling:', result,flush=True)
    np.save(output.with_suffix('.npy'),np.asarray(samples))
    # Verify all stored chains one temperature at a time, outside timing and RSS sampling.
    h = hashlib.sha256()
    for b in s.backend:
        assert b.iteration==10000
        for get in [b.get_chain,b.get_log_like,b.get_log_prob]:
            values=get()
            h.update(np.ascontiguousarray(values).view(np.uint8))
            del values
    for values in (s.get_betas(),s.get_tsw(),s.get_smd()):
        h.update(np.ascontiguousarray(values).view(np.uint8))
    result['history_hash'] = h.hexdigest()
    output.write_text(json.dumps(result,indent=2))
    print('Verified',name,h.hexdigest(),flush=True)


def run():
    env = model_context()
    assert SETUP == [12,256,10000,1] and SEED==1234 and WORKERS==8
    cfg = dict(setup=SETUP, seed=SEED, vectorise_workers=WORKERS, vectorise=True,
               batch_temperatures=True, jit=False, adapt_mode='SAR', adapt_tau=300, adapt_nu=1.,
               betas=env['SAR_LADDERS']['pilot'], smd_history=True, tsw_history=True, progress=False,
               moves=[dict(name='stretch',weight=.4,a=1.6),dict(name='de',weight=.4),
                      dict(name='snooker',weight=.2,gammas=1.7)])
    OUT.mkdir(parents=True,exist_ok=True)
    settings = dict(engine_config=cfg, keplerian_parameterisation=1, mode='GDR4_ONLY',
                    planet_limits=env['PLANET_LIMITS'], target=env['TARGET'])
    config_path=OUT/'settings.json'
    if config_path.exists():
        assert json.loads(config_path.read_text())==settings
    else:
        config_path.write_text(json.dumps(settings,indent=2))
    both=[]
    for disk in (False, True):
        output=OUT/('hdf.json' if disk else 'ram.json')
        if not output.exists() or (disk and not (OUT/'post.json').exists()):
            with tempfile.TemporaryDirectory(prefix='hip-backend-') as tmp, contextlib.chdir(tmp):
                target=env['TARGET']
                shutil.copytree(BASE/'datafiles'/target,Path('datafiles')/target)
                with contextlib.redirect_stdout(io.StringIO()):
                    sim=env['make_simulation']('GDR4_ONLY')
                    sim.keplerian_parameterisation=1
                    sim.backend_bool=disk
                    sim.save_loc=tmp+'/'
                    sim.engine_config.update(cfg)
                    sim.prepare_joint_model(1)
                    sim._prepare_run()
                    sim.write_script()
                names=[p.name for block in sim.model for p in block if p.fixed is None]
                assert names[3:5]==['Ecc_sin 1','Ecc_cos 1']
                subprocess.run([sys.executable,str(HERE),'--sample',str(sim._temp_script_path().resolve()),
                                str(int(disk)),str(output)],check=True)
                if disk:
                    sim._load_sampler()
                    proc = psutil.Process()
                    lib = ctypes.CDLL('/usr/lib/libproc.dylib')
                    def mem():
                        buf = (ctypes.c_uint64*128)()
                        assert lib.proc_pid_rusage(proc.pid,2,ctypes.byref(buf))==0
                        return buf[9]
                    readings = [mem()]
                    stop = threading.Event()
                    def monitor():
                        while not stop.wait(.05):
                            readings.append(mem())
                    thread = threading.Thread(target=monitor,daemon=True)
                    thread.start()
                    start = time.perf_counter()
                    try:
                        with contextlib.redirect_stdout(io.StringIO()):
                            sim.postprocess()
                    finally:
                        stop.set()
                        thread.join()
                    sec = time.perf_counter()-start
                    readings.append(mem())
                    summary = dict(seconds=sec, before=readings[0], peak=max(readings), end=readings[-1],
                                   best_like=float(sim.like_max),best_post=float(sim.post_max))
                    print('postprocess',summary,flush=True)
                    (OUT/'post.json').write_text(json.dumps(summary,indent=2))
                    np.savez(OUT/'fit.npz', acf=sim.autocorr_time, med=sim.fit_median,
                             mean=sim.fit_mean, sigmas=sim.sigmas, best=sim.fit_max)
        both.append(json.loads(output.read_text()))
    for key in ('start_hash','history_hash'):
        assert both[0][key]==both[1][key], key
    print('Same starting points and complete histories.',flush=True)


if __name__=='__main__':
    if sys.argv[1:2]==['--sample']:
        measure(Path(sys.argv[2]),bool(int(sys.argv[3])),Path(sys.argv[4]))
    else:
        run()
