"""Shared parameter summaries and column definitions for existing reports."""

import numpy as np


CONFIDENCE_MASSES = (0.36, 0.90, 0.95)
CHAIN_SUMMARY_COLUMNS = (
    ('name', 'Parameter'),
    ('value_max_lk', 'MaxLogl  '),
    ('value_max', 'MaxPost  '),
    ('value_mean', 'Mean     '),
    ('sigma', 'Std      '),
    ('value_low3', '00.27    '),
    ('value_low2', '04.55    '),
    ('value_low1', '31.73    '),
    ('value_median', 'Median   '),
    ('value_high1', '68.26    '),
    ('value_high2', '95.44    '),
    ('value_high3', '99.73    '),
)

STATISTIC_LABELS = {
    'evidence': {'console': 'Evidence   ln(Z)        : ', 'data': 'logZ', 'latex': r'$\log{Z}$'},
    'post_max': {'console': 'Posterior  ln(P) (max)  : ', 'data': 'logP', 'latex': r'$\log{P}$'},
    'like_max': {'console': 'Likelihood ln(L) (max)  : ', 'data': 'logL', 'latex': r'$\log{L}$'},
    'BIC': {'console': 'BIC                     : ', 'data': 'BIC ', 'latex': 'BIC '},
    'AIC': {'console': 'AIC                     : ', 'data': 'AIC '},
    'DIC': {'console': 'DIC                     : '},
    'HQIC': {'console': 'HQIC                    : '},
    'chi2': {'console': 'χ²                      : ', 'data': 'X²  '},
    'chi2_red': {'console': 'Reduced χ²              : ', 'data': 'X²v ', 'latex': r'$chi^{2}_{\nu}$'},
    'RMSE': {'console': 'RMSE                    : ', 'data': 'RMSE', 'latex': 'RMSE'},
    'RMSi': {'console': 'RMSi                    : ', 'data': 'RMSi'},
    'Weights': {'console': 'Weights (RMS)           : ', 'data': 'Weights'},
    'BayesFactor': {'console': 'Bayes Factor            : '},
}
CONSOLE_STATISTICS = ('post_max', 'like_max', 'BIC', 'AIC', 'DIC', 'HQIC',
                      'chi2', 'chi2_red', 'RMSE', 'RMSi', 'Weights')
DATA_STATISTICS = ('evidence', 'post_max', 'like_max', 'BIC', 'AIC',
                   'chi2', 'chi2_red', 'RMSE', 'RMSi', 'Weights')
LATEX_STATISTICS = ('evidence', 'post_max', 'like_max', 'BIC', 'chi2_red', 'RMSE')


def iter_report_parameters(model, include_additional=True):
    """Keep ordinary parameters first, followed by derived posterior parameters."""
    for block in model:
        yield from block
    if include_additional:
        for block in model:
            for parameter in block.additional_parameters:
                if parameter.has_posterior:
                    yield parameter


def parameter_columns(parameters, attributes):
    parameters = list(parameters)
    return [[getattr(parameter, attribute) for parameter in parameters]
            for attribute in attributes]


def statistic_rows(result, attributes, output='console'):
    rows = []
    for attribute in attributes:
        value = getattr(result, attribute)
        if attribute == 'evidence':
            separator = r' \pm ' if output == 'latex' else ' +- '
            formatted = f'{value[0]:.3f}{separator}{value[1]:.3f}'
        elif attribute in ('RMSi', 'Weights'):
            formatted = str(np.round(value, 3))
        else:
            formatted = f'{value:.3f}'
        rows.append([STATISTIC_LABELS[attribute][output], formatted])
    return rows


def bounded_summary_range(maximum, sigma, interval, limits):
    low = interval[0] if interval[0] < maximum else maximum - sigma
    high = interval[1] if interval[1] > maximum else maximum + sigma
    if low < limits[0]:
        low = limits[0]
    if high > limits[1]:
        high = limits[1]
    return [low, high]


def assign_parameter_summary(parameter, value, sigma, summary):
    parameter.value = value
    parameter.sigma = sigma
    parameter.sigma_frac_mean = 0
    for attribute, estimate in summary.items():
        setattr(parameter, attribute, estimate)
    parameter.value_range = bounded_summary_range(
        parameter.value_max, sigma,
        (parameter.value_low1, parameter.value_high1), parameter.limits)
