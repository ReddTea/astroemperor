"""Load the GJ699 notebook's actual 3SHO configuration without running autorun."""

import ast
import contextlib
import importlib.util
import io
import json
import os
from pathlib import Path
import sys

import numpy as np

import astroemperor as emp


NOTEBOOK = Path(__file__).resolve().parents[1] / 'docs/tutorials/03_GJ699_modeling.ipynb'
NTEMPS, NWALKERS, NSWEEPS, NSTEPS = 11, 128, 500, 1
SETUP = [NTEMPS, NWALKERS, NSWEEPS, NSTEPS]
SEED = 699


@contextlib.contextmanager
def working_directory(path):
    previous = Path.cwd()
    os.chdir(path)
    try:
        yield
    finally:
        os.chdir(previous)


def simulation(directory):
    """Reuse notebook bounds, kernel, data and adaptation; suppress its autorun."""
    cells = [''.join(cell['source']) for cell in json.loads(NOTEBOOK.read_text())['cells']
             if cell['cell_type'] == 'code']
    namespace = dict(np=np, emp=emp, ntemps=NTEMPS, nwalkers=NWALKERS,
                     nsweeps=NSWEEPS, nsteps=NSTEPS)
    exec(next(source for source in cells if 'def add_bounds(' in source), namespace)
    tree = ast.parse(next(source for source in cells if "run_IDs = ['3sho'" in source))
    loop = next(node for node in tree.body if isinstance(node, ast.For))
    loop.iter = ast.List(elts=[ast.Constant('3sho')], ctx=ast.Load())
    body = []
    for node in loop.body:
        call = node.value if isinstance(node, ast.Expr) and isinstance(node.value, ast.Call) else None
        if call and isinstance(call.func, ast.Attribute):
            if call.func.attr == 'autorun':
                continue
            if call.func.attr == 'load_data':
                body.extend(ast.parse(f'sim.read_loc = {str(NOTEBOOK.parent) + "/"!r}').body)
        body.append(node)
    loop.body = body
    tree.body = [loop]
    with working_directory(directory), contextlib.redirect_stdout(io.StringIO()):
        exec(compile(ast.fix_missing_locations(tree), str(NOTEBOOK), 'exec'), namespace)
        sim = namespace['sim']
        sim.k_start = 1
        sim._autorun_add_blocks()
        sim.apply_conditions()
        sim.update_model()
    if sim.conds:
        raise AssertionError(f'Unmatched tutorial conditions: {sim.conds}')
    return sim


def generated_module(sim, directory, vectorised):
    directory = Path(directory).resolve()
    (directory / 'temp').mkdir(exist_ok=True)
    sim.engine_config.update(vectorise=vectorised, batch_temperatures=vectorised)
    code = io.StringIO('import numpy as np\nimport pandas as pd\n')
    code.seek(0, 2)
    with working_directory(directory):
        sim._write_kernels(directory)
        sim._set_dependencies_constants(code)
        code.write(Path(sim.model.write_model(str(directory))).read_text())
        sim._write_likelihood(code)
        sim._write_prior(code)
    name = 'gj699_3sho_' + ('batch' if vectorised else 'scalar')
    path = directory / (name + '.py')
    path.write_text(code.getvalue())
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def starting_positions(sim, module):
    code = io.StringIO()
    sim.temp_script = 'gj699_3sho_test'
    sim.debug.debugging = False
    sim._set_pos0(code)
    namespace = dict(vars(module), ntemps=NTEMPS, nwalkers=NWALKERS, ndim=sim.model.ndim__)
    np.random.seed(SEED)
    exec(code.getvalue(), namespace)
    return namespace['set_init']()
