"""Run-scoped script and kernel generation, execution and reload."""

import contextlib
import io
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import matplotlib.pyplot as plt

from astroemperor import canvas
from astroemperor.emp import emp_scribe
from astroemperor.qol_utils import get_run_temp_directory, load_generated_module
from gp_3sho_case import simulation, working_directory
from test_vectorised import peg_simulation


class RunTempFilesTests(unittest.TestCase):
    def test_scalar_and_vectorised_scripts_sample_and_reload_from_run_temp(self):
        with tempfile.TemporaryDirectory(prefix='emperor output ') as directory:
            for vectorised in (False, True):
                with self.subTest(vectorised=vectorised):
                    sim = peg_simulation(vectorised)
                    sim.save_loc = directory + '/'
                    sim.engine_config['setup'] = [2, 32, 1, 2]
                    sim.engine_config['betas'] = [1., 0.]
                    sim.multiprocess_method = 0
                    with working_directory(directory), contextlib.redirect_stdout(io.StringIO()):
                        sim.run()
                    script = (Path(sim.saveplace).parent / 'temp' / sim.temp_script).resolve()
                    self.assertTrue(script.is_file())
                    self.assertIn(f"'vectorise': {vectorised}", script.read_text())
                    self.assertNotIn("'vectorize':", script.read_text())
                    self.assertEqual(Path(sim._temp_model_module.__file__), script.resolve())
                    self.assertFalse((Path(directory) / sim.temp_script).exists())
                    self.assertEqual(sim.sampler.vectorise, vectorised)
                    self.assertTrue(np.isfinite(sim.sampler.get_log_like()).all())
                    self.assertFalse((Path(sim.saveplace) / 'temp').exists())
                    self.assertTrue((script.parent / 'temp_data_k1.csv').is_file())
                    self.assertFalse(list(Path(directory).glob('*.h5')))
                    self.assertTrue((Path(sim.saveplace) / 'restore/backends' /
                                     (sim.backend_name + '.h5')).is_file())

    def test_gp_script_and_kernels_sample_and_reload_from_run_temp(self):
        with tempfile.TemporaryDirectory(prefix='emperor gp ') as directory:
            sim = simulation(directory)
            sim.save_loc = directory + '/'
            sim.engine_config['setup'] = [2, 64, 1, 2]
            sim.engine_config['betas'] = [1., 0.]
            sim.engine_config['progress'] = False
            sim.engine_config['vectorise'] = True
            with working_directory(directory), contextlib.redirect_stdout(io.StringIO()):
                sim.run()
            directory = (Path(sim.saveplace).parent / 'temp').resolve()
            self.assertEqual(sim._temp_script_path().parent, directory)
            for path in sim.temp_kernels:
                self.assertEqual(path.parent, directory)
                self.assertTrue(path.is_file())
                self.assertTrue(path.name.startswith(
                    f'temp_kernel_{sim.starname}_{sim.saveplace_run}_'))
            self.assertTrue(np.isfinite(sim.sampler.get_log_like()).all())

    def test_general_and_special_kernels_use_target_and_run_names(self):
        with tempfile.TemporaryDirectory(prefix='emperor kernels ') as directory:
            for special in (False, True):
                with self.subTest(special=special):
                    scribe = emp_scribe()
                    scribe.starname = '51Peg'
                    scribe.model = SimpleNamespace()
                    scribe.my_kernel = {
                        'terms': ['GonzRotationTerm' if special else 'SHOTerm'],
                        'params': [{'S0': None, 'rho': 4., 'tau': None}],
                    }
                    output = Path(directory) / 'datalogs/51Peg/run_3/k1'
                    scribe._write_kernels(output)
                    expected = tuple((output.parent / 'temp' / name).resolve() for name in (
                        'temp_kernel_51Peg_run_3_00', 'temp_kernel_51Peg_run_3_01'))
                    self.assertEqual(scribe.temp_kernels, expected)
                    self.assertEqual(scribe.model.temp_kernels, expected)
                    self.assertIn('kernel = cterms.SHOTerm', expected[0].read_text())
                    self.assertIn('gp_.kernel = kernel', expected[1].read_text())
                    self.assertFalse((output / 'temp').exists())

    def test_failed_sampler_keeps_generated_script_in_run_temp(self):
        with tempfile.TemporaryDirectory() as directory:
            sim = peg_simulation()
            sim.save_loc = directory + '/'
            with contextlib.redirect_stdout(io.StringIO()):
                sim._prepare_run()
            failure = subprocess.CalledProcessError(1, 'sampler')
            for joint in (False, True):
                with self.subTest(joint=joint):
                    with patch.object(sim, '_joint_settings', joint), patch(
                            'astroemperor.emp.run_subprocess', side_effect=failure) as run:
                        with self.assertRaises(subprocess.CalledProcessError):
                            sim._run_engine_dynesty()
                    script = (Path(sim.saveplace).parent / 'temp' / sim.temp_script).resolve()
                    run.assert_called_once_with(
                        [sys.executable if joint else 'ipython', str(script)], check=True)
                    self.assertTrue(script.is_file())

    def test_model_stages_share_temp_without_overwriting_data_and_load_from_another_cwd(self):
        with tempfile.TemporaryDirectory(prefix="emperor's output ") as directory:
            root = Path(directory)
            run = root / 'datalogs/51Peg/run_4'
            scripts = []
            for planets in (0, 1):
                sim = peg_simulation(planets=planets)
                source = io.StringIO('import numpy as np\nimport pandas as pd\n')
                source.seek(0, 2)
                sim._set_dependencies_constants(source)
                model_script = Path(sim.model.write_model(run / f'k{planets}'))
                source.write(model_script.read_text())
                script = model_script.with_name(f'temp_loader_k{planets}.py')
                script.write_text(source.getvalue())
                scripts.append(script)
            work = root / 'unrelated'
            work.mkdir()
            with working_directory(work):
                runtimes = [load_generated_module(script) for script in scripts]
                for module, theta in zip(runtimes, ([0., 1.], [4.23, 55., 1., .05, .8, 0., 1.])):
                    prediction, variance = module.my_model(theta)
                    self.assertTrue(np.isfinite(prediction).all())
                    self.assertTrue((variance > 0).all())
            temporary = get_run_temp_directory(run)
            for planets in (0, 1):
                self.assertTrue((temporary / f'temp_data_k{planets}.csv').is_file())
                self.assertFalse((run / f'k{planets}' / 'temp').exists())
            self.assertFalse(list(work.iterdir()))

    def test_rv_plot_helpers_stay_in_run_temp_and_preserve_sys_path(self):
        self.addCleanup(plt.close, 'all')
        with tempfile.TemporaryDirectory(prefix='emperor plot ') as directory:
            root = Path(directory)
            output = root / 'datalogs/51Peg/run_4/k1'
            (output / 'plots/models').mkdir(parents=True)
            work = root / 'unrelated'
            work.mkdir()
            sim = peg_simulation()
            for parameter, value in zip(
                    [p for block in sim.model for p in block],
                    [4.23, 55., 1., .05, .8, 0., 1.]):
                parameter.value = value
            options = {**sim.plot_all, **sim.plot_keplerian_model,
                       'saveloc': str(output), 'common_t': sim.my_data_common_t}
            original_path = list(sys.path)
            with working_directory(work):
                canvas.plot_KeplerianModel(sim.model, options=options)
            self.assertEqual(sys.path, original_path)
            temporary = get_run_temp_directory(output)
            self.assertTrue((temporary / 'temp_k1_full_model.py').is_file())
            self.assertTrue((temporary / 'temp_data_k1full_model.csv').is_file())
            self.assertTrue((output / 'plots/models/KeplerianModel.png').is_file())
            self.assertFalse((output / 'temp').exists())
            self.assertFalse(list(work.iterdir()))

    def test_default_model_output_uses_the_targets_datalogs(self):
        with tempfile.TemporaryDirectory() as directory:
            sim = peg_simulation()
            with working_directory(directory):
                script = Path(sim.model.write_model())
            expected = (Path(directory) / 'datalogs' / sim.starname / 'run_1/temp').resolve()
            self.assertEqual(script.parent, expected)
            self.assertTrue(script.is_file())
            self.assertFalse((Path(directory) / 'temp').exists())


if __name__ == '__main__':
    unittest.main()
