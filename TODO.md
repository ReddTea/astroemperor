# Astroemperor TODO

Repository improvements beyond the test runner, ordered by priority.

## 1. Audit statistical correctness

- [ ] Compute `like_max` from the maximum-likelihood sample (`best_loc_like`) and verify downstream AIC/BIC calculations.
- [ ] Evaluate Gaussian-mixture BIC on the posterior samples rather than component means.
- [ ] Audit posterior summaries, evidence, and model-comparison calculations across supported samplers, including weighted Dynesty samples.

## 2. Validate inputs and configuration

- [ ] Validate data shape, required columns, finite measurements, and positive uncertainties before preprocessing.
- [ ] Handle single-row files and constant activity columns explicitly.
- [ ] Reject missing measurements instead of silently replacing them with zero; distinguish these from absent activity columns when combining instruments.
- [ ] Validate prior bounds, distribution arguments, and sampler settings before generating scripts or starting a run.

## 3. Make run execution reliable

- [ ] Replace unchecked shell execution with checked subprocess calls using the active Python interpreter.
- [ ] Replace shell `mv` and `rm` commands with portable filesystem operations that handle paths containing spaces.
- [ ] Stop cleanly on sampling failures and report the original error before attempting to move or load output files.

## 4. Make runs reproducible and resumable

- [ ] Add a run-level seed and propagate it to sampling subprocesses, workers, Gaussian-mixture fitting, and derived-parameter calculations.
- [ ] Save a machine-readable run manifest containing configuration, priors, dependency versions, and input-data hashes.
- [ ] Add a public checkpoint/resume API that preserves existing backend state instead of resetting it.
- [ ] Document an executable restart example and the configuration required to resume safely.

## 5. Fix the installation contract

- [ ] Declare directly used NumPy and SciPy dependencies, and resolve the undeclared IPython runtime requirement as part of the execution changes.
- [ ] Define optional dependency groups for supported optional samplers, plotting tools, and multiprocessing backends.
- [ ] Set an accurate minimum Python version and document supported Python/platform combinations.
- [ ] Include nested `support/models/clib/` templates in wheels and source distributions so `use_c=True` has its required installed templates.
- [ ] Document dependency compatibility bounds and how pinned development environments are regenerated.

## 6. Define and enforce sampler capabilities

- [ ] Publish a capability matrix covering supported engines, priors, model components, and input combinations.
- [ ] Complete the missing `emcee` and `pymc3` run handlers, or reject those engine selections explicitly.
- [ ] Implement Dynesty Beta-prior generation, or reject it before generating invalid Python.
- [ ] Reconcile documented adaptation and convergence settings with the behavior of generated run scripts.
- [ ] Raise actionable errors immediately for unsupported configurations.

## 7. Document the public API and data format

- [ ] Add public-method docstrings covering arguments, defaults, required state, return values, and exceptions.
- [ ] Specify input columns, units, time standards, headers, missing-value rules, and per-instrument file layout.
- [ ] Explain automatic RV centering, activity normalization, and timestamp shifting.
- [ ] Synchronize examples and installation instructions with the current repository, including obsolete `test_basic.py` references.
- [ ] Introduce a structured results object for downstream analysis.

## 8. Establish contributor and release workflows

- [ ] Add contributor instructions with development setup and standard maintenance commands.
- [ ] Configure formatting and linting.
- [ ] Add CI for package builds, documentation builds, and clean installation checks across supported environments.
- [ ] Automate checks that wheel and source distributions contain required runtime resources.
- [ ] Add a changelog and a versioning/publishing checklist.
