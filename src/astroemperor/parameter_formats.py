"""Display conventions shared by parameter priors and posterior summaries."""

import numpy as np


SUBSCRIPT_NUMBERS = ['', '₁', '₂', '₃', '₄', '₅', '₆', '₇', '₈', '₉']


def format_mixture_prior(mixture, digits=3):
    means = list(np.round(mixture.means, digits))
    sigmas = list(np.round(mixture.sigmas, digits))
    count = SUBSCRIPT_NUMBERS[mixture.n_components]
    return f'𝛴{count}~𝓝 ({means}, {sigmas})'


def format_mixture_posterior(mixture, digits=3):
    if mixture.n_components < 1:
        return None
    mean = np.round(mixture.mixture_mean, digits)
    sigma = np.round(mixture.mixture_sigma, digits)
    if mixture.n_components == 1:
        return f'~𝓝 ({mean}, {sigma})'
    count = SUBSCRIPT_NUMBERS[mixture.n_components]
    return f'𝛴{count}~~𝓝 ({mean}, {sigma})'
