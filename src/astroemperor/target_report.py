"""Render one portable offline EMPEROR target report."""
import base64
import json
import os
from pathlib import Path
import re
from tempfile import NamedTemporaryFile
import warnings

from .report_data import model_data
from .result_storage import _plain
from .results import Results, _completed, _discover, _index

_ASSETS = Path(__file__).parent / 'support' / 'report'


def _runs(path, previous):
    if path.is_file() or path.name == 'restore' or _completed(path):
        path = next(iter(_discover(path).values())).parent
    if re.fullmatch(r'run_\d+', path.name) or any(_completed(p) for p in path.glob('k*')):
        if not previous:
            return path, [path]
        path = path.parent
    runs = [p for p in path.glob('run_*') if re.fullmatch(r'run_\d+', p.name)
            and any(_completed(m) for m in p.glob('k*'))]
    if not runs:
        raise ValueError(f'Choose one target or a completed run under {path}')
    return path, sorted(runs, key=lambda p: int(p.name[4:]))


def _canvas_plots(folder):
    """Embed Canvas figures, including only the cold posterior diagnostics."""
    formats = {'.png': 'png', '.jpg': 'jpeg', '.jpeg': 'jpeg', '.webp': 'webp'}
    figures = []
    sources = [('models', 'models', '*'), ('betas', 'betas', '*'),
               ('corner', 'arviz', 'corner *'), ('scatter', 'posteriors/scatter/0_temp', '*')]
    for group, subdir, pattern in sources:
        directory = folder.resolve() / 'plots' / subdir
        if directory.resolve() != directory:
            continue
        for path in sorted(directory.glob(pattern)):
            kind = formats.get(path.suffix.lower())
            if not kind or path.is_symlink() or not path.is_file():
                continue
            image = base64.b64encode(path.read_bytes()).decode('ascii')
            name = path.stem.removeprefix('corner ') if group == 'corner' else path.stem
            figures.append(dict(name=name, group=group, src=f'data:image/{kind};base64,{image}'))
    return figures


def _payload(runs, selected, count, seed, burnin, thin, theme, diagnostics=True, independent_runs=None,
             canvas=True):
    from matplotlib.colors import to_hex
    from .plotting_utils import temperature_colors
    from .sampling_diagnostics import compare_replicates, sampling_diagnostics
    spectra, entries = {}, []
    targets = set()
    for run in runs:
        models = []
        for k, folder in sorted(_discover(run).items()):
            with warnings.catch_warnings():
                warnings.filterwarnings('ignore', message='Legacy chain: burn-in.*')
                result = Results(folder)
            if selected is not None and folder == selected.saveplace:
                result.burnin, result.thin = selected.burnin, selected.thin
            if burnin is not None:
                result.burnin = burnin
            if thin is not None:
                result.thin = thin
            model = model_data(result, count, seed, spectra)
            if canvas:
                model['canvas'] = _canvas_plots(folder)
            if diagnostics:
                model['sampling'] = sampling_diagnostics(
                    result, replicas=bool(independent_runs and int(run.name[4:]) in independent_runs))
                ladder = model['sampling'].get('ladder')
                if ladder:
                    ladder['colors'] = [to_hex(c) for c in temperature_colors(len(ladder['beta']))]
            targets.add(model['target'])
            models.append(model)
        entries.append(dict(name=run.name, models=models))
    if len(targets) != 1:
        raise ValueError('Cannot combine different targets in one report')
    if independent_runs:
        compare_replicates(entries, independent_runs)
    return dict(schema='astroemperor.target-report.v1', target=targets.pop(), runs=entries,
                spectra=spectra, theme=theme,
                selected=None if selected is None else [selected.saveplace.parent.name, selected.k])


def report(path, output=None, *, include_previous_runs=False, posterior_samples=10_000,
           seed=0, burnin=None, thin=None, theme='monokai', diagnostics=True, independent_runs=None,
           canvas=True, parameter_summary='median'):
    """Write a portable report. parameter_summary selects the initial Overview display."""
    if parameter_summary not in ('mean', 'median', 'max'):
        raise ValueError('parameter_summary must be mean, median or max')
    count = _index(posterior_samples, 'posterior_samples')
    if theme not in ('monokai', 'auto', 'light', 'dark'):
        raise ValueError('theme must be monokai, auto, light or dark')
    selected = path if isinstance(path, Results) else None
    source = selected.saveplace if selected is not None else Path(path).expanduser().resolve(strict=True)
    directory, runs = _runs(source, include_previous_runs)
    destination = directory / 'report.html' if output is None else Path(output).expanduser().absolute()
    if destination.suffix.lower() not in ('.html', '.htm'):
        raise ValueError('Report output must be an HTML file')
    if independent_runs is not None:
        independent_runs = [_index(i, 'independent run') for i in independent_runs]
        if not diagnostics:
            raise ValueError('independent_runs requires diagnostics=True')
    payload = _payload(runs, selected, count, seed, burnin, thin, theme, diagnostics, independent_runs,
                       canvas)
    payload['parameterSummary'] = parameter_summary
    # A target or instrument may contain arbitrary markup, even a closing script tag.
    data = json.dumps(_plain(payload), allow_nan=False, separators=(',', ':')).replace('<', r'\u003c')
    html = (_ASSETS / 'index.html').read_text(encoding='utf8')
    for key, filename in [('STYLE', 'style.css'), ('SCRIPT', 'report.js')]:
        html = html.replace('<!--' + key + '-->', (_ASSETS / filename).read_text(encoding='utf8'))
    html = html.replace('/* SAMPLING */', (_ASSETS / 'sampling.js').read_text(encoding='utf8'))
    html = html.replace('<!--DATA-->', data)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=destination.parent, delete=False) as tmp:
        pending = Path(tmp.name)
    try:
        pending.write_text(html, encoding='utf8')
        os.replace(pending, destination)
    finally:
        pending.unlink(missing_ok=True)
    return destination
