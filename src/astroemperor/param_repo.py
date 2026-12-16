# @auto-fold regex /^\s*if/ /^\s*else/ /^\s*def/
#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# version 1.0

# my coding convention
# **EVAL : evaluate the performance of this method
# **RED  : redo this
# **DEB  : debugging needed in this part
# **DEL  : DELETE AT SOME POINT
# **FIN  : Finish this

from copy import deepcopy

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


def physical_orbit_parameters(theta, transforms):
    """Convert expanded astrometric orbits to (P, K, phase, e, omega, i, node).

    Keep the sampled coordinates intact for priors and reporting. Each transform
    applies to the final axis of either one parameter vector or a walker batch.
    """
    if not transforms:
        return theta
    result = np.array(theta, dtype=float, copy=True)
    for indices, code in transforms:
        if code not in range(8):
            raise ValueError(f'Unsupported astrometric orbit transform: {code}')
        orbit = result[..., indices]
        if code in (2, 6, 7):
            orbit[..., 0] = np.exp(orbit[..., 0])
        if code == 2:
            sine, cosine = orbit[..., 1], orbit[..., 2]
            amplitude = sine**2 + cosine**2
            phase = np.arctan2(sine, cosine) % (2 * np.pi)
            orbit[..., 1] = amplitude
            orbit[..., 2] = np.where(amplitude == 0, 0., phase)
        if code in (1, 2, 4, 7):
            sine, cosine = orbit[..., 3], orbit[..., 4]
            ecc = sine**2 + cosine**2
            omega = np.arctan2(sine, cosine) % (2 * np.pi)
            orbit[..., 3] = ecc
            threshold = 1e-5 if code in (2, 4) else 1e-6
            orbit[..., 4] = np.where(ecc < threshold, 0., omega)
        if code in (3, 4):
            # T_0 is measured in days relative to the orbital epoch.
            with np.errstate(divide='ignore', invalid='ignore'):
                orbit[..., 2] = -2 * np.pi * orbit[..., 2] / orbit[..., 0]
    return result


class ParameterLayout:
    """Restore fixed values along the last axis of a parameter vector or batch."""

    def __init__(self, fixed):
        self.fixed = np.asarray(fixed, dtype=object)
        if self.fixed.ndim != 1:
            raise ValueError('Fixed parameters must be a one-dimensional sequence')
        self.free_mask = self.fixed == None
        self.free_indices = np.flatnonzero(self.free_mask)
        self.fixed_indices = np.flatnonzero(~self.free_mask)
        self.fixed_values = self.fixed[~self.free_mask].astype(float)
        self.nfree = len(self.free_indices)
        self.nfull = len(self.fixed)

    def expand(self, theta, allow_full=True, dtype=float):
        """Accept free parameters, optionally also accepting an already full vector.

        Empty batches retain their parameter axis. Already full inputs are
        returned as arrays without replacing their fixed entries, matching the
        model evaluators' existing full-vector contract. ``dtype=None`` retains
        the input dtype for scalar paths that historically used ``np.insert``.
        """
        theta = np.asarray(theta, dtype=dtype)
        if theta.ndim not in (1, 2):
            raise ValueError('Expected (ndim,) or (npoints, ndim) parameters')
        if allow_full and theta.shape[-1] == self.nfull:
            return theta
        if theta.shape[-1] != self.nfree:
            raise ValueError(f'Expected {self.nfree} free parameters')
        if self.nfree == self.nfull:
            return theta
        full = np.empty(theta.shape[:-1] + (self.nfull,), dtype=theta.dtype)
        full[..., self.free_mask] = theta
        fixed_values = self.fixed_values if dtype is not None else self.fixed[~self.free_mask]
        full[..., ~self.free_mask] = fixed_values
        return full


VELOCITY_UNIT = r'($\frac{m}{s}$)'
SQRT_VELOCITY_UNIT = r'($\sqrt{\mathrm{m/s}}$)'
DAYS_UNIT = '(Days)'
RADIANS_UNIT = '(rad)'


def parameter_spec(definition):
    """Define parameter metadata, overriding the common non-angular defaults."""
    return {'is_circular': False, 'is_hou': False, **definition}


def make_parameter(target):
    return deepcopy({**dEmpty, **target})

dEmpty = { 'prior':'Uniform',
          'limits':[None, None],
          'init_pos':[None, None],
          'value':-np.inf,
          'value_max':-np.inf,
          'value_mean':-np.inf,
          'value_median':-np.inf,
          'value_range':[None, None],

          'fixed':None,
          'prargs':None,
          'type':None,
          'ptformargs':None,
          'sigma':None,
          'GM_parameter':None,
          'posterior':None,
          'std':None,
          'sigma_frac_mean':None,

          'display_prior':'',
          'display_posterior':'',
          }


dPeriod = parameter_spec({'name':'Period',
            'unit':DAYS_UNIT,
            'mininame':'P',
            'texname':r'P',
            })

dAmplitude = parameter_spec({'name':'Amplitude',
            'unit':VELOCITY_UNIT,
            'mininame':'K',
            'texname':r'K',
            })

dPhase = parameter_spec({'name':'Phase',
            'unit':RADIANS_UNIT,
            'is_circular':True,
            'mininame':'M₀',
            'texname':r'M_0',
            })

dEccentricity = parameter_spec({'name':'Eccentricity',
            'unit':'',
            'mininame':'e',
            'texname':r'e',
            })

dLongitude = parameter_spec({'name':'Longitude',
            'unit':RADIANS_UNIT,
            'is_circular':True,
            'mininame':'ω',
            'texname':r'\omega',
            })

######

dlPeriod = parameter_spec({'name':'lPeriod',
            'unit':'',
            'mininame':r'\ln_P',
            'texname':r'\ln P',
            })

dAmp_sin = parameter_spec({'name':'Amp_sin',
            'unit':SQRT_VELOCITY_UNIT,
            'is_hou':True,
            'mininame':'Kₛᵢₙ',
            'texname':r'K_{\sin}',
            })


dAmp_cos = parameter_spec({'name':'Amp_cos',
            'unit':SQRT_VELOCITY_UNIT,
            'is_hou':True,
            'mininame':'Kₖₒₛ',
            'texname':r'K_{\cos}',
            })

dEcc_sin = parameter_spec({'name':'Ecc_sin',
            'unit':'',
            'is_hou':True,
            'mininame':'eₛᵢₙ',
            'texname':r'e_{\sin}',
            })

dEcc_cos = parameter_spec({'name':'Ecc_cos',
            'unit':'',
            'is_hou':True,
            'mininame':'eₖₒₛ',
            'texname':r'e_{\cos}',
            })

#######

dT_0 = parameter_spec({'name':'T_0',
            'unit':DAYS_UNIT,
            'mininame':'T₀',
            'texname':r'T_0',
            })

dM0 = parameter_spec({'name':'M0',
       'unit':RADIANS_UNIT,
       'is_circular':True,
       'mininame':'M₀',
       'texname':r'M_0',
       })

#######

dSMA = parameter_spec({'name':'Semi-Major Axis',
        'unit':'(AU)',
        'mininame':r'a',
        'texname':r'a',
        })

dMinM = parameter_spec({'name':'Minimum Mass',
         'unit':'(Mj)',
         'mininame':'Mₘᵢₙ',
         'texname':r'M_{\text{min}}',
         })

#######

dOffset = parameter_spec({'name':'Offset',
           'unit':VELOCITY_UNIT,
           'mininame':'γ₀',
           'texname':r'\gamma_0',
            })

dJitter = parameter_spec({'name':'Jitter',
           'unit':VELOCITY_UNIT,
           'mininame':'J',
           'texname':r'J',
            })

dMACoefficient = parameter_spec({'name':'MACoefficient',
           'unit':VELOCITY_UNIT,
           'mininame':'Φ',
           'texname':r'\Phi',
            })

dMATimescale = parameter_spec({'name':'MATimescale',
           'unit':DAYS_UNIT,
           'mininame':'τ',
           'texname':r'\tau',
            })

dStaract = parameter_spec({'name':'Staract',
           'unit':VELOCITY_UNIT,
           'mininame':r'𝓐',
           'texname':r'\mathcal{A}',
            })

#######

dAcceleration = parameter_spec({'name':'Acceleration Order',
                 'unit':r'($\frac{m}{s day}$)',
                 'mininame':'γ⁽¹⁾',
                 'texname':r'\dot{\gamma}',
                })

#######

dCeleJitter = parameter_spec({'name':'Jitter Term',
            'unit':VELOCITY_UNIT,
            'mininame':r'',
             })

#######

dRealTerm_a = parameter_spec({'name':'Real Term a',
            'unit':VELOCITY_UNIT,
            'mininame':'aᵣ',
            'texname':r'a_{\rm real}',
             })

dRealTerm_c = parameter_spec({'name':'Real Term c',
            'unit':'',
            'mininame':'cᵣ',
            'texname':r'c_{\rm real}',
             })

########

dRotationTerm_sigma = parameter_spec({'name':'Rotation Term sigma',
            'unit':VELOCITY_UNIT,
            'mininame':'σᵣₒₜ',
            'texname':r'\sigma_{\rm rot}',
             })

dRotationTerm_period = parameter_spec({'name':'Rotation Term period',
            'unit':'(days)',
            'mininame':'Pᵣₒₜ',
            'texname':r'\P_{\rm rot}',
             })

dRotationTerm_Q0 = parameter_spec({'name':'Rotation Term Q0',
            'unit':r'',
            'mininame':'Q₀ᵣₒₜ',
            'texname':r'Q_{0,\rm rot}',
             })

dRotationTerm_dQ = parameter_spec({'name':'Rotation Term dQ',
            'unit':'',
            'mininame':'dQᵣₒₜ',
            'texname':r'dQ_{\rm rot}',
             })

dRotationTerm_f = parameter_spec({'name':'Rotation Term f',
            'unit':r'',
            'mininame':'fᵣₒₜ',
            'texname':r'f_{\rm rot}',
             })

########
dMatern32Term_sigma = parameter_spec({'name':'Matern32 Term sigma',
            'unit':VELOCITY_UNIT,
            'mininame':'σₘ₃₂',
            'texname':r'\sigma_{M(3/2)}',
             })

dMatern32Term_rho = parameter_spec({'name':'Matern32 Term rho',
            'unit':r'',
            'mininame':'ρₘ₃₂',
            'texname':r'\rho_{M(3/2)}',
             })

########

dSHOTerm_sigma = parameter_spec({'name':'SHO Term σ',
            'unit':VELOCITY_UNIT,
            'mininame':'σₛₕₒ',
            'texname':r'\sigma_{\rm SHO}',
             })

dSHOTerm_rho = parameter_spec({'name':'SHO Term ρ',
            'unit':r'(days)',
            'mininame':'ρₛₕₒ',
            'texname':r'\rho_{\rm SHO}',
             })

dSHOTerm_tau = parameter_spec({'name':'SHO Term τ',
            'unit':r'(days)',
            'mininame':'τₛₕₒ',
            'texname':r'\tau_{\rm SHO}',
             })

dSHOTerm_S0 = parameter_spec({'name':'SHO Term S0',
            'unit':VELOCITY_UNIT,
            'mininame':'S₀ₛₕₒ',
            'texname':r'S_{0,\rm SHO}',
             })

dSHOTerm_w0 = parameter_spec({'name':'SHO Term w0',
            'unit':r'',
            'mininame':'ω₀ₛₕₒ',
            'texname':r'\omega_{0,\rm SHO}',
             })

dSHOTerm_Q = parameter_spec({'name':'SHO Term Q',
            'unit':r'',
            'mininame':'Qₛₕₒ',
            'texname':r'Q_{\rm SHO}',
             })

########

dGonzRotationTerm_rho = parameter_spec({'name':'GRot Term rho',
            'unit':r'(days)',
            'mininame':r'',
            'texname':r'\rho_{\rm grot}',
             })

dGonzRotationTerm_tau = parameter_spec({'name':'GRot Term tau',
            'unit':r'(days)',
            'mininame':r'',
            'texname':r'\tau_{\rm grot}',
             })

dGonzRotationTerm_A1 = parameter_spec({'name':'GRot Term A1',
            'unit':VELOCITY_UNIT,
            'mininame':r'',
            'texname':r'A_{1,\rm grot}',
             })

dGonzRotationTerm_A2 = parameter_spec({'name':'GRot Term A2',
            'unit':VELOCITY_UNIT,
            'mininame':r'',
            'texname':r'A_{2,\rm grot}',
             })



########

# astrometry, orbital
dInclination = parameter_spec({'name':'Inclination',
            'unit':RADIANS_UNIT,
            'is_circular':True,
            'mininame':r'I',
            'texname':r'I',
            })

dOmega = parameter_spec({'name':'Omega',
          'unit':RADIANS_UNIT,
          'is_circular':True,
          'mininame':r'Ω',
          'texname':r'\Omega',
          })

dInc1 = parameter_spec({'name':'Inc1',
            'unit':RADIANS_UNIT,
            'is_circular':True,
            'mininame':r'I₁',
            })

dInc2 = parameter_spec({'name':'Inc2',
            'unit':RADIANS_UNIT,
            'is_circular':True,
            'mininame':r'I₂',
            })

dInc0 = parameter_spec({'name':'Inclination',
            'unit':RADIANS_UNIT,
            'is_circular':True,
            'mininame':r'I₀',
            })


dIncD = parameter_spec({'name':'Inclination',
            'unit':RADIANS_UNIT,
            'is_circular':True,
            'mininame':r'I',
            })

########

# astrometry, instrumental
dOffset_ra = parameter_spec({'name':'Offset RA*',
           'unit':'(mas)',
           'mininame':'Δα',
           'texname':r'\Delta \alpha_*',
            })

dOffset_de = parameter_spec({'name':'Offset DE',
           'unit':'(mas)',
           'mininame':'Δδ',
           'texname':r'\Delta \delta',
            })

dOffset_plx = parameter_spec({'name':'Offset PLX',
           'unit':'(mas)',
           'mininame':'Δω',
           'texname':r'\Delta \varpi',
            })


dOffset_pm_ra = parameter_spec({'name':'Offset pm RA*',
           'unit':'(mas)',
           'mininame':'Δµᵅ',
           'texname':r'\Delta \mu_{\alpha *}',
            })

dOffset_pm_de = parameter_spec({'name':'Offset pm DE',
           'unit':'(mas)',
           'mininame':'Δµᵟ',
           'texname':r'\Delta \mu_{\delta}',
            })


dJitterH = parameter_spec({'name':'Jitter Hipp',
           'unit':'mas',
           'mininame':r'J⁽ᴴ⁾',
           'texname':r'J_{\rm Hipp}',
            })

dJitterG = parameter_spec({'name':'Jitter Gaia',
           'unit':'mas',
           'mininame':r'J⁽ᴳ⁾',
           'texname':r'J_{\rm Gaia}',
            })

dJitterHs = parameter_spec({'name':'Jitter Scalar Hipp',
           'unit':r'',
           'mininame':r'S⁽ᴴ⁾',
           'texname':r'S_{\rm Hipp}',
            })

dJitterGs = parameter_spec({'name':'Jitter Scalar Gaia',
           'unit':r'',
           'mininame':r'S⁽ᴳ⁾',
           'texname':r'S_{\rm Gaia}',
            })

'''
free parameters in combined RV and astrometry:
    - orbital period (P)
    - RV semi-amplitude (K)
    - eccentricity (e),
    - argument of periastron (ω)
    - mean anomaly (M0) at t0, replazable with T0?

    - inclination (I)
    - longitude of ascending node (𝛺)


    - RV jitter (σJ)
    - time-scale (τ)
    - amplitude (𝜙) of the MA model

    - offset in α (𝛥α)
    - offset in δ (𝛥δ)
    - offset in μα (𝛥μα)
    - offset in μδ (𝛥μδ)

    - log jitter in Gaia (ln Jgaia)
    - log jitter in Hipp (ln Jhip)

    == Companion mass (mp), semimajor axis (a), and the epoch at the periastron (TP ) are derived.


    + GOST for smearing?
    + instrumental free parameters go in the logl?

    + model and likelihood in
    ++ mcmc_func.R -> RV.kepler
    ++ mcmc_func.R -> RV.kepler

    + orbit in
    ++ orbit.R -> kepler.classic
    ++ orbit.R -> kepler.PN


    def model():
        I: inclination
        Vkep = K * (angular_things)

        K = RV * np.sin(I)
        RV =
'''
