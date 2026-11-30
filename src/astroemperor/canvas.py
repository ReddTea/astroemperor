# type: ignore
# @auto-fold regex /^\s*if/ /^\s*else/ /^\s*def/
#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# sourcery skip

# my coding convention
# **EVAL : evaluate the performance of this method
# **RED  : redo this
# **DEB  : debugging needed in this part
# **DEL  : DELETE AT SOME POINT

import ast
import io
import os
import logging
from pathlib import Path
from copy import deepcopy

import gc
from multiprocessing import Pool

import matplotlib
import matplotlib.pyplot as pl
import matplotlib.colors as plc
import matplotlib.gridspec as gridspec
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd
from tqdm import tqdm

from .emp_model import ReddModel
from .globals import _PLATFORM_SYSTEM, _CORES
from .qol_utils import (create_directory_structure, fold_dataframe,
                        get_run_temp_directory, get_support, load_generated_module)
from .math_utils import running
from .plotting_utils import format_sky_axis, set_spine_width

from reddcolors import Palette

matplotlib.use('Agg')

rc = Palette()

cor_ = ['C0', 'C1', 'C2', 'C3', 'C4', 'C5', 'C6', 'C7', 'C8', 'C9']
Color_Cycler = np.array(cor_*5)


def _continuum_frame(times):
    """Construct the common model-evaluation frame used by RV plots."""
    grid = np.linspace(times.min(), times.max(), 5000)
    return pd.DataFrame({'BJD': grid, 'RV': np.zeros_like(grid),
                         'eRV': np.ones_like(grid), 'eRV_og': np.ones_like(grid),
                         'residuals': np.zeros_like(grid)})


def _rv_errorbars(axes, data, error_column, color, style, label=None):
    """Draw the same observation uncertainties on the RV and residual panels."""
    for axis, column in zip(axes, ('RV', 'residuals')):
        labels = {'label': label} if column == 'RV' and label is not None else {}
        axis.errorbar(data['BJD'], data[column], data[error_column],
                      c=color, **labels, **style)


def _histogram_bins(values):
    """Retain the historical count immediately before an empty bin appears."""
    count = 5
    while count < len(values):
        frequencies, _ = np.histogram(values, bins=count)
        if (frequencies == 0).any():
            break
        count += 1
    return count - 1


def _run_plot_batch(tasks, ncores):
    """Complete one bounded plotting batch and release its plotting resources."""
    if not tasks:
        return
    try:
        with Pool(ncores) as pool:
            for _ in tqdm(pool.imap_unordered(make_block_plot, tasks), total=len(tasks)):
                pass
    finally:
        pl.close('all')
        gc.collect()


def hex2rgb(hex):
    hex_cleaned = hex.lstrip('#')
    return tuple(int(hex_cleaned[i:i+2], 16) for i in (0, 2 ,4))


def mk_cmap(target_colors, ncolors=100, mode=0):
    # mode=0 adds rc.fg as last color
    bgfg = [rc.bg, rc.fg]
    for c in bgfg:
        if c[0] == '#':
            c = hex2rgb(c)
    res = [bgfg[0]]
    for tc in target_colors:
        res.append(tc)
    if mode==0:
        res.append(bgfg[1])
    return plc.LinearSegmentedColormap.from_list(f'mycmap_{tc}', res, N=ncolors)


def mk_bool_cmap(color):
    return plc.ListedColormap([rc.bg, color])


def mini_heatmap(x, y, s, bins=500):
    from scipy.ndimage import gaussian_filter
    xn = (x - min(x)) / (max(x)- min(x))
    yn = (y - min(y)) / (max(y)- min(y))

    heatmap, xedges, yedges = np.histogram2d(xn, yn, bins=(bins*4, bins))
    heatmap = gaussian_filter(heatmap, sigma=s)


    extent = [0.0, 4.0, 0.0, 1.0]
    return heatmap.T, extent


def plot_GM_Estimator(estimator, options=None):
    # sourcery skip: use-fstring-for-formatting
    if options is None:
        options = {}
    saveloc = options['saveloc']
    saveplace = saveloc + '/plots/GMEstimates/'

    plot_fmt = options['format']  # 'png'
    plot_nm = options['plot_name']  # ''
    plot_title = options['plot_title']  # None
    plot_ylabel = options['plot_ylabel'] # None
    fill_cor = options['fill_cor']  # 0

    sig_factor = options['sig_factor']

    if plot_title is None:
        plot_title = 'Optimal estimate with Gaussian Mixtures\n for '

    if plot_ylabel is None:
        plot_ylabel = 'Probability Density'


    n_components = estimator.n_components

    mu = estimator.mixture_mean
    var = estimator.mixture_variance
    sig = estimator.mixture_sigma

    xx, yy = [], []

    xticks = [mu]

    fig, ax = pl.subplots(figsize=(8, 4))
    for i in range(sig_factor):
        xx.append(np.array([np.linspace(mu-sig*(i+1),
                                        mu+sig*(i+1),
                                        1000)]).T)

        yy.append(np.exp(estimator.score_samples(xx[i])))

        xx[i] = np.append(np.append(xx[i][0], xx[i]), xx[i][-1])
        yy[i] = np.append(np.append(0, yy[i]), 0)
        ax.fill(xx[i], yy[i], c=Color_Cycler[fill_cor], alpha=1/sig_factor, zorder=2*(i+1)-1)

        vlines_kwargs = {'lw':[1.5, 1.5], 'ls':['--']}
        ax.vlines([xx[i][0], xx[i][-1]], ymin=[min(yy[i]), min(yy[i])],
                                         ymax=[yy[i][1], yy[i][-2]],
                                         colors=[rc.fg, rc.fg],
                                         zorder=2*(i+1),
                                         **vlines_kwargs)

        xticks.extend((xx[i][0], xx[i][-1]))
    ax.vlines(mu, ymin=[min(yy[0])],
                  ymax=[np.exp(estimator.score_samples([[mu]]))],
                  colors=[rc.fg],
                  lw=[2],
                  ls=['-'],
                  zorder=2*sig_factor)


    ax.plot(xx[-1], yy[-1], c=rc.fg, alpha=1, lw=2, zorder=9)

    mu_display = np.round(mu, 3)
    sig_display = np.round(sig, 3)

    # Dummy plots for labels
    ax.plot(
        np.median(xx[0]),
        np.median(yy[0]),
        alpha=0.0,
        label=rf'$\mu = {mu_display}$',
    )
    ax.plot(np.median(xx[0]), np.median(yy[0]), alpha=0., label=r'$\sigma = {}$'.format(sig_display))
    if n_components > 1:
        ax.plot(np.median(xx[0]), np.median(yy[-1]), alpha=0., label=r'$N = {}$'.format(n_components))

    # Set ticks, labels, title, etc
    xticks = np.sort(xticks)

    dif = xticks[-1] - xticks[0]
    nround = 2
    for i in range(4):
        nround = i + 2
        if np.round(dif, i) // 10**-i > 0:
            break

    xticks = np.round(xticks, nround)
    yticks = np.round(np.linspace(0, max(yy[0]), 5), 2)

    ax.tick_params(axis='x', labelrotation=45)
    ax.set_xticks(xticks, minor=False)
    ax.set_yticks(yticks, minor=False)
    ax.legend(framealpha=0.)
    ax.set_title(plot_title+'{}'.format(plot_nm[2:]))
    ax.set_xlabel('{} {}'.format(plot_nm[2:], estimator.unit))
    ax.set_ylabel(plot_ylabel)


    pl.savefig(saveplace+'{}.{}'.format(plot_nm, plot_fmt),
               bbox_inches='tight')

    pl.close('all')


def plot_trace(sampler=None, eng_name='', my_model=None, options={}):
    """Compatibility entry point for the archived trace implementation."""
    from .legacy_canvas import plot_trace as legacy_plot_trace
    return legacy_plot_trace(sampler, eng_name, my_model, options)


def plot_trace2(sampler=None, eng_name='', my_model=None, options={}):
    trace_modes = options['modes']
    saveplace = options['saveloc'] + '/plots/arviz/'
    fmt = options['format']
    burnin = options['burnin']
    thin = options['thin']


    if trace_modes is None:
        trace_modes = [0]
    # 0:trace, 1:norm_post, 2:dens_interv, 3:corner

    trace_mode_dic = {0:'Trace Plot',
                    1:'Normalised Posterior',
                    2:'Density Interval',
                    3:'Corner Plot'}


    vn = []
    for v in my_model.get_attr_param('name'):
        vn.extend(v)
    vn = np.array(vn)[my_model.C_]

    dothis = []
    for i in range(4):
        dothis.append(i in trace_modes)

    pbar = tqdm(total=len([1 for b in my_model]))

    if eng_name == 'reddemcee':
        import arviz as az
        arviz_data = az.from_emcee(sampler=sampler,
                                    var_names=vn).sel(draw=slice(burnin, None, thin))
        #arviz_data.sel(draw=slice(100, None))

        for b in my_model:
            if b.ndim_ == 0:
                pbar.update(1)
                break

            vn_b = np.array(b.get_attr('name'))[b.C_]
            circ_var_names = vn_b[np.array(b.get_attr('is_circular'))[b.C_]]

            color_b = [Color_Cycler[b.bnumber_-1]]

            # TRACES
            if dothis[0]:
                savefigname = saveplace + 'traces/' + f'{trace_mode_dic[0]} {b.name_}.{fmt}'

                az.plot_trace(arviz_data,
                              #compact=True,
                              figsize=(14, len(vn_b)*2.5),
                              var_names=vn_b,
                              circ_var_names=circ_var_names,
                              combined=False,
                              compact=True,
                              chain_prop={'color':[Color_Cycler[b.bnumber_-1] for _ in range(sampler.shape[0])],
                                          'alpha':[0.25 for _ in range(sampler.shape[0])],
                                          'lw':[2 for _ in range(sampler.shape[0])],
                                          },
                              #plot_kwargs={'color':rc.fg},
                              #trace_kwargs={'color':rc.fg},

                              )

                #pl.subplots_adjust(hspace=0.60)
                pl.tight_layout()
                pl.savefig(savefigname)
                pl.close()

            # DENSITY INTERVALS
            if dothis[2]:
                savefigname = saveplace + 'density_intervals/' + f'{trace_mode_dic[2]} {b.name_}.{fmt}'
                axes = az.plot_density(
                        [arviz_data],
                        var_names=vn_b,
                        shade=0.2,
                        colors=Color_Cycler[b.bnumber_-1],
                        #hdi_markers='v'
                        )
                fig = axes.flatten()[0].get_figure()
                fig.suptitle("94% High Density Intervals")
                pl.savefig(savefigname)
                pl.close()

            # CORNERPLOT
            if dothis[3] and b.ndim_ > 2:
                #pbar = tqdm(total=1)
                #cmap_ =
                savefigname = saveplace + 'cornerplots/' + f'{trace_mode_dic[3]} {b.name_}.{fmt}'

                az.plot_pair(arviz_data,
                            var_names=vn_b,
                            triangle='lower',
                            marginal={'color':'k'},
                            marginal_kind='kde',
                            visuals={'scatter':False,
                                    'contour':True,
                                    'contourf':{'cmap':mk_cmap(color_b, ncolors=100)},
                                    'dist':{'color':color_b[0], 'lw':2},
                                    },
                            figure_kwargs={'figsize':(3*len(vn_b), 3*len(vn_b)),},
                            )


                pl.tight_layout()
                pl.subplots_adjust(hspace=0)
                pl.subplots_adjust(wspace=0)
                pl.savefig(savefigname)
                pl.close()
                #pbar.update(1)
                #pbar.close()

            # NORMALISED POSTERIORS
            if dothis[1]:
                for p in b[b.C_]:
                    fig, ax = pl.subplots(1, 1)
                    savefigname = saveplace + 'normed_posteriors/'+ f'{trace_mode_dic[1]} {p.name}.{fmt}'
                    fig.suptitle(p.name)

                    az.plot_dist(arviz_data.posterior[p.name].values,
                                color=rc.fg,
                                rug=True,
                                )
                    #pl.ylabel('Probability Density')
                    pl.xlabel('Value')
                    pl.savefig(savefigname)
                    pl.close()

            pbar.update(1)
            gc.collect()
            pl.close('all')

    elif eng_name == 'dynesty':
        from dynesty import plotting as dyplot
        res2 = sampler
        os.rename(f'{saveplace}density_intervals', f'{saveplace}runplot')
        os.rename(f'{saveplace}normed_posteriors', f'{saveplace}boundplot')

        if dothis[1]:
            fig, axes = dyplot.runplot(res2,
                                        color=rc.fg)  # summary (run) plot
            savefigname = f'{saveplace}runplot/runplot.{fmt}'
            pl.savefig(savefigname)
            pl.close()

        for b in my_model:
            if b.ndim_ == 0:
                pbar.update(1)
                break

            vnb = np.array(b.get_attr('name'))[b.C_]
            vnb_mini = np.array(b.get_attr('mininame'))[b.C_]
            vnb_mini = [f'${mn}$' for mn in vnb_mini]
            if dothis[0]:
                try:
                    fig, axes = dyplot.traceplot(res2,
                                                labels=vnb_mini,
                                                dims=b.slice_true,
                                                post_color=Color_Cycler[b.bnumber_-1],
                                                show_titles=True
                                                )
                except (ValueError, RuntimeError) as error:
                    logging.getLogger(__name__).warning(
                        'Dynesty trace plot failed for block %s: %s', b.name_, error)
                else:
                    savefigname = f'{saveplace}traces/{trace_mode_dic[0]} {b.name_}.{fmt}'
                    pl.savefig(savefigname)


            if dothis[2]:
                # TODO: add bounding plots
                print('Bounding plots not implemented for dynesty yet')

            if dothis[3] and b.ndim_ > 2:
                fig, axes = dyplot.cornerplot(res2,
                                        color=Color_Cycler[b.bnumber_-1],
                                        dims=b.slice_true,
                                        labels=vnb_mini,
                                        show_titles=True,
                                        max_n_ticks=3,
                                        quantiles=[0.025, 0.5, 0.975])

                savefigname = f'{saveplace}cornerplots/corner {b.name_}.{fmt}'
                pl.savefig(savefigname)
                pl.close()

            pbar.update(1)
            gc.collect()
            pl.close('all')

    else:
        print(f'Method is not yet implemented for {eng_name}')
        return None

    pbar.close()
    pl.close('all')


def plot_corner_dfm(sampler=None, eng_name='', my_model=None, options={}):
    #az.rcParams['plot.max_subplots'] = 60
    import corner
    saveplace = options['saveloc'] + '/plots/arviz/'
    fmt = options['format']
    burnin = options['burnin']
    thin = options['thin']

    pbar = tqdm(total=len([1 for _ in my_model]))

    if eng_name == 'reddemcee':
        data_to_plot = sampler.get_chain(flat=True,
                                         discard=burnin,
                                         thin=thin)
        for b in my_model:
            if b.ndim_ == 0:
                pbar.update(1)
                break
            vn_b = np.array(b.get_attr('mininame'))[b.C_]
            savefigname = saveplace + f'corner {b.name_}.{fmt}'
            color_b = Color_Cycler[b.bnumber_]
            fig = corner.corner(data_to_plot[:, b.slice],
                                color=color_b,
                                labels=vn_b,
                                #truths=b.get_attr('value'),
                                label_kwargs={'fontsize':20},
                                )  # might be sim.ajuste
            for ax in fig.axes:
                set_spine_width((ax,), 2)
                ax.tick_params(labelsize=20)

            pl.tight_layout()
            pl.subplots_adjust(hspace=0)
            pl.subplots_adjust(wspace=0)
            pl.savefig(savefigname)
            pl.close()

            pbar.update(1)
            pl.close('all')
            gc.collect()
    else:
        print(f'Plot Corner DFM not yet built for {eng_name}')


def plot_KeplerianModel_old(my_data=None, my_model=None, res=[], common_t=0, options=None):
    """Compatibility entry point for the archived RV plotting implementation."""
    from .legacy_canvas import plot_KeplerianModel_old as legacy_plot_model
    return legacy_plot_model(my_data, my_model, res, common_t, options)


def plot_KeplerianModel(model_=None, options={}):
    labels_ = model_.instrument_names_RV
    common_t = int(options['common_t'])

    if len(options):
        saveplace = options['saveloc']
        saveloc = saveplace + '/plots/models/'

        plot_fmt = options['format']

        switch_histogram = options['hist']
        switch_uncertain = options['uncertain']
        switch_periodogram = options['periodogram']
        switch_errors = options['errors']


        axhline_kwargs = {'color':'gray', 'linewidth':2}
        errorbar_kwargs_light = {'marker':'o', 'ls':'', 'alpha':0.4,
                                        'lw':1.2,
                                        'markersize':8,
                                        'markeredgewidth':1,
                                        'markeredgecolor':'k',
                                        }
        errorbar_kwargs_dark = {'marker':'o', 'ls':'', 'alpha':0.8,
                                        'lw':1.2,
                                        'markersize':8,
                                        'markeredgewidth':1,
                                        'markeredgecolor':'k',
                                        }
        continuum_kwargs = {'ls':'-', 'color':rc.fg, 'lw':1}

        fm_figsize = (10, 8)
        # HIST
        fm_hist = {'lw':2}  # 1
        fm_hist_tick_fs = 0
        # LEGEND
        fm_legend_fs = 14 # 10

        # FM_FRAME
        fm_frame_lw = 3
        # FM TICKS
        fm_tick_xsize = 20
        fm_tick_ysize = 20
        # LABELS
        fm_label_fs = 22
        # title
        fm_title_fs = 24

    def mk_model(data, blocks):
        temp_model = ReddModel(blocks,
                               data_RV=data)
        temp_model.refresh__()
        return temp_model


    def retrieve_model_func(model, tail=''):
        model.model_script_no = 0
        temp_script_name = f'temp_{Path(saveplace).name}_{tail}.py'
        temp_script_loc = get_run_temp_directory(saveplace)

        dependencies = model.get_dependencies().tolist()
        constants = model.get_constants()

        with open(f'{temp_script_loc}/{temp_script_name}', 'w') as f:
            f.write(Path(get_support('init_reddemcee.scr')).read_text())
            for d in dependencies:
                f.write(f'''
{d}''')
            f.write('''
''')
            for c in constants:
                f.write(f'''{c} = {constants[c]}
''')

            model_script_name = model.write_model(loc=saveplace, tail=tail)
            f.write(Path(model_script_name).read_text())

        return load_generated_module(temp_script_loc / temp_script_name).my_model


    def mk_dual_plot(data, data_c, savename='', isfold=False):
        # make figure
        data1 = data
        fig = pl.figure(figsize=fm_figsize)
        gs = gridspec.GridSpec(3, 4)
        if switch_histogram:
            ax = fig.add_subplot(gs[:2, :-1])
            axr = fig.add_subplot(gs[2, :-1], sharex=ax)
            axh = fig.add_subplot(gs[:2, 3], sharey=ax)
            axrh = fig.add_subplot(gs[2, 3], sharey=axr)

        else:
            ax = fig.add_subplot(gs[:2, :])
            axr = fig.add_subplot(gs[2, :], sharex=ax)

        pl.subplots_adjust(hspace=0)
        ax.axhline(0, **axhline_kwargs)
        axr.axhline(0, **axhline_kwargs)

        pl.subplots_adjust(wspace=0.15)

        # plot data
        for n_ins in range(len(labels_)):
            mask = data1['Flag'] == (n_ins + 1)
            if switch_errors:
                instrument_data = data1[mask]
                _rv_errorbars((ax, axr), instrument_data, 'eRV',
                              Color_Cycler[n_ins], errorbar_kwargs_light)
                _rv_errorbars((ax, axr), instrument_data, 'eRV_og',
                              Color_Cycler[n_ins], errorbar_kwargs_dark,
                              label=labels_[n_ins])
            else:
                ax.plot(data1[mask]['BJD'],
                        data1[mask]['RV'],
                        f'{Color_Cycler[n_ins]}o',
                        label=labels_[n_ins])

                axr.plot(data1[mask]['BJD'],
                            data1[mask]['residuals'],
                            Color_Cycler[n_ins]+'o')


        # continuum
        ax.plot(data_c['BJD'],
                data_c['RV'],
                **continuum_kwargs)

        # histograms
        if switch_histogram:
            # Both panels historically use the residual series' bin count.
            nbins = _histogram_bins(data1['residuals'])

            # PLOT HISTOGRAMS
            axh.hist(data1['RV'],
                        bins=nbins, orientation='horizontal', ec=rc.fg, lw=fm_hist['lw'])
            axrh.hist(data1['residuals'],
                        bins=nbins, orientation='horizontal', ec=rc.fg, lw=fm_hist['lw'])
            # HIDE TICKS
            axh.tick_params(axis="x", labelbottom=False, labelsize=fm_tick_xsize)
            axh.tick_params(axis="y", labelleft=False)

            axrh.tick_params(axis="y", labelleft=False)
            axrh.tick_params(axis="x", labelsize=fm_tick_xsize)
            axrh.set_xlabel('Counts', fontsize=fm_label_fs)

        # Ticks and labels
        ax.tick_params(axis="x", labelbottom=False)
        ax.tick_params(axis="y", labelsize=fm_tick_ysize)

        axr.tick_params(axis="x", labelsize=fm_tick_xsize)
        axr.tick_params(axis="y", labelsize=fm_tick_ysize)

        #axr.xaxis.set_major_locator(MaxNLocator(5))

        #ax.set_title('Keplerian Model', fontsize=fm_title_fs)
        ax.set_ylabel(r'RVs ($\frac{m}{s}$)', fontsize=fm_label_fs)
        ax.legend(fontsize=fm_legend_fs)#, framealpha=0)

        if common_t and not isfold:
            xlabel_sup = f'BJD (days) + {common_t}'
        else:
            xlabel_sup = 'Days'

        axr.set_xlabel(xlabel_sup, fontsize=fm_label_fs)
        axr.set_ylabel(r'Residuals ($\frac{m}{s}$)', fontsize=fm_label_fs)


        # SPINES
        set_spine_width(fig.axes, fm_frame_lw)

        fig.savefig(f'{saveloc}{savename}.{plot_fmt}',
                    bbox_inches='tight')


    def add_blocks_to_data(data0, blocks, tail=''):
        data = deepcopy(data0)
        model = mk_model(data, blocks)
        sol = model.get_attr_param('value', flat=True)

        rv, err = retrieve_model_func(model, tail=tail)(sol)
        data['RV'] += rv
        return data


    # GET ABSOLUTE RESIDUALS
    # returns data_og, res_og
    model_og = deepcopy(model_)
    data_og = model_og.data
    sol_og = np.array(model_og.get_attr_param('value', flat=True))[model_og.C_]

    temp_model_func_ = retrieve_model_func(model_og, tail='full_model')

    rv0, err0 = temp_model_func_(sol_og)


    data_og['eRV_og'] = data_og['eRV'].copy()
    data_og['eRV'] = np.sqrt(err0)
    data_og['residuals'] = data_og['RV'] - rv0
    data_og['RV'] = data_og['residuals']


    # plot full model
    blocks_keps = [b for b in model_og if b.display_on_data_==True]
    data_keps = add_blocks_to_data(data_og, blocks_keps, tail='AllKep')

    data_c = _continuum_frame(data_keps['BJD'])

    data_keps_c = add_blocks_to_data(data_c, blocks_keps, tail='cont_AllKep')

    mk_dual_plot(data_keps, data_keps_c, savename='KeplerianModel')


    # plot phases
    counter = 1
    for b in blocks_keps:
        per = b[0].value
        if b.parameterisation==2 or b.parameterisation==6:
            per = np.exp(b[0].value)

        data_folded = fold_dataframe(deepcopy(data_og), per=per)
        data_folded = add_blocks_to_data(data_folded, [b], tail=f'FoldKep0{counter}')

        data_c = _continuum_frame(data_folded['BJD'])
        data_keps_c = add_blocks_to_data(data_c, [b], tail=f'cont_FoldKep0{counter}')

        mk_dual_plot(data_folded, data_keps_c,
                     savename=f'KeplerianBlock_{counter}',
                     isfold=True)
        counter += 1


def _iad_plot_runtime(model_, location=None):
    """Load a separate prediction namespace without changing a live likelihood."""
    import kepler

    fixed = np.asarray(model_.mod_fixed, dtype=object)
    fixed_indices = np.flatnonzero(fixed != None)
    namespace = {'np': np, 'pd': pd, 'kepler': kepler,
                 'A_': fixed_indices, 'mod_fixed_': fixed}
    location = location or getattr(model_, 'output_location', None)
    if location is None:
        location = create_directory_structure(
            getattr(model_, 'target_name', 'astrometry'),
            base_path=getattr(model_, 'output_base', ''), k=model_.kplan__)
        model_.output_location = Path(location).resolve()
    saveloc = str(get_run_temp_directory(location)) + os.sep
    tail = f'_{Path(location).name}_plot'
    script = io.StringIO()
    if getattr(model_, 'joint_astrometry', None):
        model_._write_joint_astrometry(script, saveloc, tail)
        exec(compile(script.getvalue(), '<joint astrometry plot model>', 'exec'), namespace)
        def expanded(theta):
            result = np.asarray(theta, dtype=float)
            for index in fixed_indices:
                result = np.insert(result, index, fixed[index])
            return result
        namespace['_expanded_am_theta'] = expanded
        return namespace
    model_._save_data_AM(saveloc, tail)
    model_._write_data_AM(script, saveloc, tail)
    model_._write_model_AM(script)
    exec(compile(script.getvalue(), '<IAD plot model>', 'exec'), namespace)
    with open(get_support('astrometry/plot.00')) as stream:
        exec(compile(stream.read(), '<astrometry plot helpers>', 'exec'), namespace)
    return namespace


def _iad_plot_parameters(model_, input_theta, runtime):
    if input_theta is None:
        input_theta = model_.get_attr_param('value_max', flat=True)
        if not np.isfinite(np.asarray(input_theta, dtype=float)).all():
            input_theta = model_.get_attr_param('value', flat=True)
    elif isinstance(input_theta, str):
        input_theta = ast.literal_eval(input_theta)
    theta = np.asarray(input_theta, dtype=float)
    if theta.ndim != 1 or not np.isfinite(theta).all():
        raise ValueError('Astrometric plotting requires a finite parameter vector')
    total = len(runtime['mod_fixed_'])
    fixed = runtime['A_']
    if len(theta) == total and len(fixed):
        theta = np.delete(theta, fixed)
    if len(theta) != total - len(fixed):
        raise ValueError('Astrometric plot parameters do not match the fitted model')
    return theta, runtime['_expanded_am_theta'](theta)


def _iad_plot_data(source, report, orbital, binning='ccd'):
    """Prepare CCD or transit plot points without changing the likelihood data.

    Transit means use the complete fitted variance. The same weights combine
    the model and O-C values, and propagate both formal and fitted errors. Sky
    errors retain the two principal axes of the mean AL covariance, including
    the small scan-direction changes within a transit.
    """
    if binning not in (None, 'ccd', 'transit'):
        raise ValueError("IAD plot binning must be 'ccd', 'transit', or None")
    frame = source['data']
    times = frame['BJD'].to_numpy(dtype=float)
    residuals = np.asarray(report['residuals'], dtype=float)
    variance = np.asarray(report['variance'], dtype=float)
    formal_variance = frame['SRES'].to_numpy(dtype=float)**2
    orbital = np.asarray(orbital, dtype=float)
    directions = frame[['CPSI', 'SPSI']].to_numpy(dtype=float)
    projected = directions / np.sum(directions**2, axis=1)[:, None]
    observations = orbital.T + residuals[:, None] * projected

    def ccd_segments(uncertainty):
        displacement = uncertainty[:, None] * projected
        return np.stack((observations - displacement,
                         observations + displacement), axis=1)[:, None]

    if binning in (None, 'ccd'):
        return {'times': times, 'residuals': residuals,
                'sigma': np.sqrt(variance), 'raw_sigma': np.sqrt(formal_variance),
                'orbital': orbital, 'observations': observations,
                'sky_total_segments': ccd_segments(np.sqrt(variance)),
                'sky_formal_segments': ccd_segments(np.sqrt(formal_variance)),
                'counts': np.ones(len(times), dtype=int), 'binning': 'ccd'}
    if 'IORB' not in frame or frame['IORB'].isna().any():
        raise ValueError('Transit plot binning requires an IORB identifier for every CCD')
    # Factorise the original identifiers directly. Converting int64 transit IDs
    # to floats would merge distinct Gaia IDs larger than 2**53.
    codes, identifiers = pd.factorize(frame['IORB'], sort=False)
    results = []
    for group in range(len(identifiers)):
        mask = codes == group
        weights = 1.0 / variance[mask]
        weights /= weights.sum()
        model = np.sum(weights[:, None] * orbital[:, mask].T, axis=0)
        position = np.sum(weights[:, None] * observations[mask], axis=0)

        def sky_segments(errors):
            weighted_variance = weights**2 * errors[mask]
            cov = np.einsum('i,ij,ik->jk', weighted_variance,
                            projected[mask], projected[mask])
            values, vectors = np.linalg.eigh(cov)
            displacement = (vectors * np.sqrt(np.maximum(values, 0.0)))[..., ::-1].T
            return np.stack((position - displacement, position + displacement), axis=1)

        results.append((np.sum(weights * times[mask]),
                        np.sum(weights * residuals[mask]),
                        np.sqrt(np.sum(weights**2 * variance[mask])),
                        np.sqrt(np.sum(weights**2 * formal_variance[mask])),
                        model, position, sky_segments(variance),
                        sky_segments(formal_variance), int(mask.sum())))
    keys = ('times', 'residuals', 'sigma', 'raw_sigma', 'orbital',
            'observations', 'sky_total_segments', 'sky_formal_segments', 'counts')
    result = {key: np.asarray(value) for key, value in zip(keys, zip(*results))}
    result['orbital'] = result['orbital'].T
    result['binning'] = 'transit'
    return result


def _plot_iad_model(model_, input_theta, options, source_name, display_name, filename):
    """Plot model-conditioned AL projections and the fitted residuals.

    An IAD scan measures one coordinate. The sky display keeps the fitted
    cross-scan coordinate and displaces the orbit along the measured direction.
    Proper motion, parallax and reduction offsets are removed using the same
    full prediction as the likelihood, including absolute-position GDR4 inputs.
    """
    from astropy.time import Time
    from matplotlib.collections import LineCollection

    data_am = getattr(model_, 'data_AM', None)
    if (not data_am or source_name not in data_am.get('iad_sources', {})
            or data_am['iad_sources'][source_name]['data'].empty):
        raise ValueError('No ' + source_name + ' IAD observations are loaded')
    options = {} if options is None else dict(options)
    runtime = _iad_plot_runtime(model_, options.get('saveloc'))
    theta, expanded = _iad_plot_parameters(model_, input_theta, runtime)
    source = runtime['IAD_SOURCES'][source_name]
    report = runtime['loglike_AM_components'](theta, return_diagnostics=True)[source_name]
    if 'variance' not in report or not np.isfinite(report['loglike']):
        raise ValueError('Cannot plot an invalid ' + source_name + ' astrometric prediction')
    orbital = np.asarray(runtime['astrometry_iad_model'](expanded)[:2, source['slice']], dtype=float)
    planet_slices = runtime['AM_KEPLER_SLICES']
    if options.get('_planet_index') is not None:
        planet_slices = [planet_slices[options['_planet_index']]]
        parallax = runtime['AM_PLX_ref'] - expanded[runtime['AM_OFFSET_SLICE']][2]
        orbital = np.asarray(runtime['calc_astro_new'](expanded[planet_slices[0]], parallax)
                             [:2, source['slice']], dtype=float)
    plot_data = _iad_plot_data(
        source, report, orbital,
        binning=options.get('binning', source.get('display_binning', 'ccd')))
    times, residuals = plot_data['times'], plot_data['residuals']
    sigma, raw_sigma = plot_data['sigma'], plot_data['raw_sigma']
    orbital, observations = plot_data['orbital'], plot_data['observations']

    # Use one common JD grid for all orbits; separate phase grids cannot be
    # summed into a physical multi-planet trajectory.
    if planet_slices:
        periods = np.asarray([expanded[parameter_slice][0] for parameter_slice in planet_slices])
        if not np.isfinite(periods).all() or np.any(periods <= 0):
            raise ValueError('Astrometric plot orbital periods must be positive')
        source_times = source['data']['BJD'].to_numpy(dtype=float)
        span = max(periods.max(), np.ptp(source_times))
        points = int(options.get('orbit_points', min(20000, max(1500, 32 * span / periods.min()))))
        from .astrometry.joint_astrometry import elapsed_in_scale
        curve_times = elapsed_in_scale(
            np.linspace(source_times.min(), source_times.min() + span, max(points, 2)),
            runtime['common_t'], runtime['AM_ORBIT_TIME_SCALE'], source.get('time_scale', 'tcb'))
        curve = np.zeros((6, len(curve_times)))
        parallax = runtime['AM_PLX_ref'] - expanded[runtime['AM_OFFSET_SLICE']][2]
        for parameter_slice in planet_slices:
            curve += runtime['calc_astro_new_t'](expanded[parameter_slice], parallax, tt=curve_times)
    else:
        curve = np.zeros((6, 1))

    normalize = plc.Normalize(vmin=times.min(), vmax=times.max() if np.ptp(times) else times[0] + 1)
    cmap = pl.get_cmap(options.get('cmap', 'plasma'))
    colors = cmap(normalize(times))
    width = options.get('line_width', 2)
    size = options.get('scatter_size', 20)
    label_size = options.get('label_fontsize', 18)
    tick_size = options.get('tick_labelsize', 12)
    title_size = options.get('title_fontsize', 12)
    with pl.rc_context({'font.family': 'monospace'}):
        fig, (sky, residual_axis) = pl.subplots(
            1, 2, figsize=options.get('figsize', (12, 5)), constrained_layout=True)
        sky.plot(curve[0], curve[1], color='black', linewidth=width, label='Fitted orbit')
        sky.plot(0, 0, marker='+', color='black', ms=12, mew=2,
                 ls='none', label='Barycentre', zorder=4)
        if len(planet_slices) == 1 and options.get('nodes', True):
            nodes = runtime['calc_astro_nodes'](expanded[planet_slices[0]], parallax)
            sky.plot(nodes[0, 2:], nodes[1, 2:], color='0.6', ls=':', lw=1)
            sky.plot([0, nodes[0, 1]], [0, nodes[1, 1]], color='0.6', lw=1)
        for key, alpha, linewidth in (('sky_total_segments', 0.30, width),
                                      ('sky_formal_segments', 0.75, 0.8)):
            segments = plot_data[key]
            bar_colors = np.repeat(colors, segments.shape[1], axis=0)
            sky.add_collection(LineCollection(segments.reshape(-1, 2, 2), colors=bar_colors, alpha=alpha,
                                               linewidths=linewidth, zorder=1))
        sky.scatter(orbital[0], orbital[1], s=size * 1.5, facecolors='none',
                    edgecolors=colors, linewidths=1, label=display_name + ' model', zorder=2)
        point_label = source_name + ' IAD'
        if plot_data['binning'] == 'transit':
            point_label += ' (transit means)'
        sky.scatter(observations[:, 0], observations[:, 1], c=times, cmap=cmap,
                    norm=normalize, s=size, label=point_label, zorder=3)
        sky.set_xlabel(r'$\Delta\alpha_*\ [\mathrm{mas}]$', fontsize=label_size)
        sky.set_ylabel(r'$\Delta\delta\ [\mathrm{mas}]$', fontsize=label_size)
        sky.set_title('(a) ' + display_name + ' AL projections', fontsize=title_size)
        format_sky_axis(sky, adjustable='box')
        sky.legend(loc='best', fontsize=min(options.get('legend_fs', 11), 11), frameon=False)

        # Error bars propagate the fitted variance; thin bars propagate only
        # formal measurement errors. Binning never changes the likelihood rows.
        years = Time(times, format='jd', scale=source.get('time_scale', 'tcb')).jyear
        residual_axis.errorbar(years, residuals, yerr=sigma, fmt='o', ms=2,
                               color='0.55', ecolor='0.75', alpha=0.6, elinewidth=width)
        residual_axis.errorbar(years, residuals, yerr=raw_sigma, fmt='none',
                               ecolor=colors, elinewidth=0.8)
        residual_axis.scatter(years, residuals, c=times, cmap=cmap, norm=normalize,
                              s=size, zorder=3)
        residual_axis.axhline(0, color='0.4', linewidth=1)
        residual_axis.set_xlabel('Epoch [year]', fontsize=label_size)
        residual_axis.set_ylabel('O - C [mas]', fontsize=label_size)
        residual_axis.set_title('(b) ' + display_name + ' residuals', fontsize=title_size)
        residual_axis.xaxis.set_major_locator(MaxNLocator(5))
        for axis in (sky, residual_axis):
            axis.tick_params(which='major', labelsize=tick_size,
                             length=options.get('major_tick_length', 6), direction='in')
            axis.tick_params(which='minor', length=options.get('minor_tick_length', 3), direction='in')
            axis.minorticks_on()
        set_spine_width((sky, residual_axis), options.get('fm_frame_lw', 1.5))
        output = Path(options.get('saveloc', '.')) / 'plots' / 'models'
        output.mkdir(parents=True, exist_ok=True)
        if options.get('_planet_index') is not None:
            fig.suptitle(f'Planet {options["_planet_index"] + 1}; other planets removed')
        fig.savefig(output / (filename + '.' + options.get('format', 'png')),
                    dpi=options.get('dpi', 150), bbox_inches='tight')
    pl.close(fig)
    return fig


def plot_hipparcos(model_=None, input_theta=None, options=None):
    """Save the two-panel Hipparcos orbit/AL-residual figure; return its Figure."""
    if getattr(model_, 'joint_astrometry', None):
        return _plot_joint_astrometry(model_, input_theta, options, 'hipparcos_model')
    return _plot_iad_model(model_, input_theta, options, 'HIPP2', 'Hipparcos', 'hipparcos_model')


def _plot_joint_astrometry(model_, input_theta, options, filename):
    from .astrometry.astrometry_plotting import plot_joint
    return plot_joint(model_, input_theta, options, filename)


def plot_gdr4(model_=None, input_theta=None, options=None):
    """Save the two-panel GDR4 orbit/AL-residual figure; return its Figure."""
    if getattr(model_, 'joint_astrometry', None):
        return _plot_joint_astrometry(model_, input_theta, options, 'gdr4_model')
    figure = _plot_iad_model(model_, input_theta, options, 'GDR4', 'GDR4', 'gdr4_model')
    options = dict(options or {})
    planets = [block for block in model_ if block.type_ == 'Keplerian']
    figure.planet_figures = []
    if options.get('per_planet', True):
        for index in range(len(planets)):
            figure.planet_figures.append(_plot_iad_model(
                model_, input_theta, dict(options, _planet_index=index), 'GDR4', 'GDR4',
                f'gdr4_model_planet_{index + 1}'))
    return figure


def plot_AstrometricModel(model_=None, input_theta=None, options=None):
    """Save the selected joint or legacy astrometry figure and return it."""
    if getattr(model_, "joint_astrometry", None):
        return _plot_joint_astrometry(model_, input_theta, options, "astrometry_model")
    from .astrometry.astrometry_plotting import plot_legacy
    return plot_legacy(model_, input_theta, options)


def plot_periodogram_old(my_data, options, tail_name=''):
    """Compatibility entry point for the archived Lomb-Scargle plot."""
    from .legacy_canvas import plot_periodogram_old as legacy_periodogram
    return legacy_periodogram(my_data, options, tail_name)


def plot_periodogram(my_data, options, tail=''):
    """Retained compatibility no-op; use plot_periodogram_new for diagnostics."""


def make_block_plot(foo):
    if _PLATFORM_SYSTEM == 'Darwin':
        matplotlib.use('Agg')

    elif _PLATFORM_SYSTEM == 'Linux':
        matplotlib.use('Agg')

    plot_points, plot_args, index, pltd = foo

    ptfmt = pltd['format']
    scatter_kwargs = pltd['scatter_kwargs']
    chain_kwargs = pltd['chain_kwargs']
    vlines_kwargs = pltd['vlines_kwargs']
    label_kwargs = pltd['label_kwargs']
    hexbin_kwargs = pltd['hexbin_kwargs']
    legend_kwargs = pltd['legend_kwargs']
    tick_params_kwargs = pltd['tick_params_kwargs']
    colorbar_kwargs = pltd['colorbar_kwargs']

    vlines_alpha = 0.75

    if pltd['paper_mode']:
        #pltd['fs_supt'] = 48#24
        #pltd['fs_supylabel'] = 44#22
        pltd['fs_xlabel'] = 28#14
        fm_frame_lw = 6#3
        pltd['figsize_xaxis'] = 20#10

    else:
        pltd['fs_supt'] = 24
        pltd['fs_supylabel'] = 22
        pltd['fs_xlabel'] = 14
        pltd['figsize_xaxis'] = 10

        fm_frame_lw = 3

        pl_scatter_alpha = 0.7
        pl_scatter_size = 10  #2
        fm_tick_xsize = 20  #20
        fm_tick_ysize = 20  #20
        plt_vlines_lw = 2#2
        pl_label_fs = 22#22


    ch1, lk0 = plot_points  # chains[t], likes[t]
    b, t = plot_args

    # plot_options as a dict: figsize_xaxis, fs_supt, fs_supylabel, fs_xlabel, pt_fmt
    XT_ = []
    XTL_ = []
    XL_ = []

    YT_ = []
    YTL_ = []
    YL_ = []
    for mode in pltd['modes']:
        # correct fig size for the iteration
        elongatex = 2.2 if mode != 0 else 0
        elongatey = 2 if b.ndim_ == 1 else 0.5
        #if mode == 1:
        #    elongatey += 5

        fig, axes = pl.subplots(b.ndim_,
                                figsize=(pltd['figsize_xaxis'] + elongatex,
                                                    b.ndim_*6 + elongatey)
                                                    )
        # fig.suptitle(f'Posteriors {b.name_}', fontsize=pltd['fs_supt'])
        #fig.supylabel('Log Posterior', fontsize=pltd['fs_supylabel'])


        minl, maxl = min(lk0), max(lk0)

        for pi in range(b.ndim_):
            ch0 = ch1[:, b.cpointer[pi]]

            ax = axes if b.ndim_ == 1 else axes[pi]

            param = b[b.C_][pi]
            _param_value_max = param.value_max
            _param_value_mean = param.value_mean

            # plot on mode
            if mode == 0:
                ax.scatter(ch0, lk0,
                           c=Color_Cycler[b.bnumber_-1],**scatter_kwargs)

            if mode == 1:
                cmap = mk_cmap([Color_Cycler[b.bnumber_-1]], ncolors=100)

                hb = ax.hexbin(ch0, lk0,
                               cmap=cmap,
                               **hexbin_kwargs)

                cb = fig.colorbar(hb, ax=ax, pad=0.02)
                cb.set_label('log10(N)', **colorbar_kwargs)

            if mode == 2:
                # MAKE COLORMAP
                cmap = mk_cmap([Color_Cycler[b.bnumber_-1]], ncolors=100)

                # MAKE HEATMAP
                gaussian_sigma = 8
                img, extent = mini_heatmap(ch0, lk0, gaussian_sigma)

                # ADJUST


                # PLOT
                imsh = ax.imshow(img, extent=extent,
                                 origin='lower', cmap=cmap,
                                 aspect='auto')

                cb = fig.colorbar(imsh, ax=ax, pad=0.02)
                cb.set_label(f'Counts x {len(lk0)}',
                             **colorbar_kwargs)

                _param_value_max = (param.value_max - min(ch0)) / (max(ch0) - min(ch0)) * 4
                _param_value_mean = (param.value_mean - min(ch0)) / (max(ch0) - min(ch0)) * 4
                minl = 0
                maxl = 1

            if mode == 3:
                ax.plot(ch0.T,
                        color=pltd['colors'][b.bnumber_-1],
                        **chain_kwargs)

            # ACCOMODATE TICKS
            if mode == 1 or mode == 2:
                xticks_ = XT_[pi]
                xticks_labels_ = XTL_[pi]
                xticks_lims_ = XL_[pi]

                yticks_ = YT_[pi]
                yticks_labels_ = YTL_[pi]
                yticks_lims_ = YL_[pi]

                my_xticks = xticks_
                my_yticks = yticks_
                if mode == 2:
                    my_xticks = (xticks_ - xticks_lims_[0]) / (xticks_lims_[1] - xticks_lims_[0]) * (ax.get_xlim()[1] - ax.get_xlim()[0]) - ax.get_xlim()[0]
                    my_yticks = (yticks_ - yticks_lims_[0]) / (yticks_lims_[1] - yticks_lims_[0]) * (ax.get_ylim()[1] - ax.get_ylim()[0]) + ax.get_ylim()[0]

                ax.set_xticks(my_xticks)
                ax.set_xticklabels(xticks_labels_)

                ax.set_yticks(my_yticks)
                ax.set_yticklabels(yticks_labels_)
                #ax.yaxis.set_tick_params(which="major")

            ax.tick_params(axis='x', labelrotation=45, **tick_params_kwargs)
            ax.tick_params(axis='y', **tick_params_kwargs)


            # Draw max and mean
            if mode == 3:
                ax.hlines(_param_value_max,
                            colors=rc.fg,
                            xmin=0,
                            xmax=len(ch0),
                            ls='-',
                            label=f'max = {np.round(param.value_max, 3)}',
                            **vlines_kwargs)
                ax.hlines(_param_value_mean,
                            colors=rc.fg,
                            xmin=0,
                            xmax=len(ch0),
                            ls='-',
                            label=f'max = {np.round(param.value_mean, 3)}',
                            **vlines_kwargs)


                ax.set_ylabel(f'{param.name} {param.unit}',
                              **label_kwargs)

                ax.set_xlabel(f'Steps',
                              **label_kwargs)


            else:
                ax.vlines(_param_value_max,
                            ymin=minl,
                            ymax=maxl,
                            colors=rc.fg,
                            ls='-',
                            label=f'max = {np.round(param.value_max, 3)}',
                            **vlines_kwargs)
                ax.vlines(_param_value_mean,
                            ymin=minl,
                            ymax=maxl,
                            colors=rc.fg,
                            ls='--',
                            label=f'mean = {np.round(param.value_mean, 3)}',
                            **vlines_kwargs)

                ax.set_xlabel(f'{param.name} {param.unit}',
                              **label_kwargs)
                ax.set_ylabel('Log P',
                              **label_kwargs)

            ax.legend(**legend_kwargs)

            # SPINES
            set_spine_width((ax,), fm_frame_lw)

            if mode == 0:
                XT_.append(deepcopy(ax.get_xticks()))
                XTL_.append(deepcopy(ax.get_xticklabels()))
                XL_.append(deepcopy(ax.get_xlim()))

                YT_.append(deepcopy(ax.get_yticks()))
                YTL_.append(deepcopy(ax.get_yticklabels()))
                YL_.append(deepcopy(ax.get_ylim()))


        pl.tight_layout()


        mdname = pltd['modes_names'][mode]
        pl.savefig(pltd['saveloc']+f'/plots/posteriors/{mdname}/{t}_temp/{b.name_}.{ptfmt}',
                        bbox_inches='tight')

        pl.close()

    gc.collect()


def super_plots(chains=[], posts=[], options={}, my_model=None, ncores=None):
    modes_names = ['scatter', 'hexbin', 'gaussian', 'chains']

    saveplace = options['saveloc']
    temps = options['temps']

    options['colors'] = Color_Cycler
    options['modes_names'] = modes_names
    if ncores is None:
        ncores = _CORES

    # make folders
    for mode in options['modes']:
        for t in temps:
            Path(saveplace, 'plots', 'posteriors', modes_names[mode],
                 f'{t}_temp').mkdir(parents=True, exist_ok=True)

    plot_pt_list = []
    plot_list = []
    for ti in temps:
        for b in my_model:
            if b.ndim_ > 0:
                plot_pt_list.append([chains[ti], posts[ti]])
                plot_list.append([b, ti])

    num_plots = len(plot_list)


    # TODO: enter this value through options
    ncores = 4
    tasks = []
    for i in range(num_plots):
        tasks.append([plot_pt_list[i],
                      plot_list[i],
                      i,
                      options])
        if len(tasks) == ncores:
            _run_plot_batch(tasks, ncores)
            tasks = []
    _run_plot_batch(tasks, ncores)
    return


def plot_histograms(chains=[], posts=[], options={}, my_model=None, ncores=None):
    from scipy.stats import norm, skew, kurtosis, mode

    saveplace = options['saveloc']
    num_bins = 12
    dens_bool = True
    fs_supt = 48
    fs_supylabel = 44
    figsize_xaxis = 12

    pl_label_fs = 34

    fm_tick_xsize = 30
    fm_tick_ysize = 30
    ptfmt = options['format']
    temps = options['temps']

    label_kwargs = {'fontsize':pl_label_fs}
    # make folders
    for t in temps:
        Path(saveplace, 'plots', 'histograms', f'{t}_temp').mkdir(
            parents=True, exist_ok=True)

    # plotting routine
    pbartot = np.sum([1 if b.ndim_ > 0 else 0 for b in my_model]) * len(temps)
    pbar = tqdm(total=pbartot)
    for ti in temps:
        for b in my_model:
            if b.ndim_ > 0:
                ch0 = chains[ti]
                pt = posts[ti]

                fig, axes = pl.subplots(b.ndim_,
                                    figsize=(figsize_xaxis,
                                            b.ndim_*6 + 1)
                                        )
                fig.suptitle(f'Posteriors {b.name_}', fontsize=fs_supt)
                fig.supylabel('Norm Density', fontsize=fs_supylabel)


                for pi in range(b.ndim_):
                    param = b[b.C_][pi]
                    try:
                        ch = ch0[:, b.cpointer[pi]]
                        ax = axes if b.ndim_ == 1 else axes[pi]


                        # first histogram of the data
                        n, bins = np.histogram(ch, bins=num_bins, density=dens_bool)

                        # Get the maximum and the data around it!!
                        maxi = ch[np.where(pt == np.amax(pt))][0]
                        dif = np.fabs(maxi - bins)
                        his_max = bins[np.where(dif == np.amin(dif))]

                        res = np.where(n == 0)[0]  # Find the zeros!!
                        if res.size:
                            if len(res) > 2:
                                for j in range(len(res)):
                                    if res[j + 2] - res[j] == 2:
                                        sub = j
                                        break
                            else:
                                sub = res[0]

                            # Get the data subset!!
                            if bins[sub] > his_max:
                                pt = pt[np.where(ch <= bins[sub])]
                                ch = ch[np.where(ch <= bins[sub])]
                            else:
                                pt = pt[np.where(ch >= bins[sub])]
                                ch = ch[np.where(ch >= bins[sub])]


                        # Get the maximum and the data around it!!
                        _param_value_max = param.value_max
                        _param_value_mean = param.value_mean

                        mu, sigma = norm.fit(ch)
                    except (ValueError, FloatingPointError) as error:
                        logging.getLogger(__name__).warning(
                            'Histogram data unavailable for %s: %s', param.name, error)
                        continue

                    n, bins, patches = ax.hist(ch,
                                            num_bins,
                                            density=True,
                                            facecolor=Color_Cycler[b.bnumber_-1],
                                            edgecolor=rc.bg,
                                            linewidth=3,
                                            alpha=0.6,
                                            )

                    var = sigma**2.

                    # Some Stats!!
                    skew0 = np.round(skew(ch), 3)
                    kurt0 = np.round(kurtosis(ch), 3)
                    medi0 = np.round(np.median(ch), 3)
                    mode0 = np.round(mode(ch)[0], 3)

                    mu0 = np.round(mu, 3)
                    var0 = np.round(var, 3)


                    # Make a model x-axis!!
                    span = bins[len(bins) - 1] - bins[0]
                    bins_x = ((np.arange(num_bins * 100.) /
                            (num_bins * 100.)) * span) + bins[0]

                    # Renormalised to the histogram maximum!!
                    y = np.exp(-np.power((bins_x - mu) / sigma, 2.) / 2.) * np.amax(n)

                    ax.plot(bins_x, y, rc.bg, linewidth=4)
                    ax.plot(bins_x, y, 'r', linewidth=3)

                    ax.set_xlabel(f'{param.name} {param.unit}',
                                **label_kwargs)

                    ax.tick_params(axis='x', labelsize=fm_tick_xsize)
                    ax.tick_params(axis='y', labelsize=fm_tick_ysize)


                    # Get the axis positions!!
                    ymin, ymax = ax.get_ylim()
                    xmin, xmax = ax.get_xlim()

                    ax.text(xmax - (xmax - xmin) * 0.65, ymax - (ymax - ymin)
                            * 0.1, r"$\mathcal{N}(\mu_1,\sigma^2,\mu_3,\mu_4)$", size=28)


                    left_fact = 0.9
                    right_fact = 0.4
                    textsize = 26
                    ax.text(xmax - (xmax - xmin) * left_fact, ymax - (ymax - ymin)
                            * 0.180, r"$\mu_1 ={}$".format(mu0), size=textsize)
                    ax.text(xmax - (xmax - xmin) * left_fact, ymax - (ymax - ymin)
                            * 0.265, r"$\sigma^2 ={}$".format(var0), size=textsize)
                    ax.text(xmax - (xmax - xmin) * left_fact, ymax - (ymax - ymin)
                            * 0.350, r"$\mu_3 ={}$".format(skew0), size=textsize)


                    ax.text(xmax - (xmax - xmin) * right_fact, ymax - (ymax - ymin)
                            * 0.180, r"$\mu_4 ={}$".format(kurt0), size=textsize)
                    ax.text(xmax - (xmax - xmin) * right_fact, ymax - (ymax - ymin)
                            * 0.265, r"$Median ={}$".format(medi0), size=textsize)
                    ax.text(xmax - (xmax - xmin) * right_fact, ymax - (ymax - ymin)
                            * 0.350, r"$Mode ={}$".format(mode0), size=textsize)


                pl.tight_layout()
                pl.savefig(saveplace+f'/plots/histograms/{ti}_temp/{b.name_}.{ptfmt}',
                            bbox_inches='tight')

                pl.close()
                pbar.update(1)


    pbar.close()
    gc.collect()


def plot_betas(betas=[], logls=[], setup=[], Z=0, options={}):
    cmap = matplotlib.colormaps['plasma']
    colors = cmap(np.linspace(0, 0.85, setup[0]))
    # TODO check if this works

    saveplace = options['saveloc']

    title_fs = options['title_fs']
    title_la = 'Temperature Ladder'

    xaxis_fs = options['xaxis_fs']
    xaxis_la = r'$\beta$'

    yaxis_fs = options['yaxis_fs']
    yaxis_la = r'$E[\log \mathcal{L}]_\beta$'

    fm_tick_xsize = 14
    fm_tick_ysize = 14
    ptfmt = options['format']

    pbar = tqdm(total=1)


    Path(saveplace, 'plots', 'betas').mkdir(parents=True, exist_ok=True)

    my_text = rf'Evidence: {np.round(Z[0], 3)} $\pm$ {np.round(Z[1], 3)}'

    fig, ax = pl.subplots()
    for ti in range(setup[0]):
        bet = betas[ti]
        ax.plot(bet, np.ones_like(bet)*logls[ti], color=colors[ti], alpha=0.7)
        ax.plot(bet[-1], logls[ti], color=colors[ti], marker='o')

    ylims = ax.get_ylim()

    betas0 = [x[-1] for x in betas]
    ax.fill_between(betas0, logls,
                    y2=0,
                    color=rc.fg,
                    #color='w',
                    alpha=0.25)

    ax.set_ylim(ylims)

    ax.scatter([], [], alpha=0, label=my_text)
    pl.legend(loc=4)
    ax.set_xlabel(xaxis_la, fontsize=xaxis_fs)
    ax.set_ylabel(yaxis_la, fontsize=yaxis_fs)

    ax.set_xlim([0, 1])
    pl.tight_layout()
    pl.savefig(f'{saveplace}/plots/betas/beta_ladder.{ptfmt}',
                                bbox_inches='tight')
    pl.close()

    pbar.update(1)
    pbar.close()


def plot_rates(betas=[], tsw=[], smd=[], setup=[], options={}, run_config={}):
    saveplace = options['saveloc']
    ptfmt = options['format']
    pbar = tqdm(total=setup[0]-1)
    cmap = matplotlib.colormaps['plasma']
    colors = cmap(np.linspace(0, 0.85, setup[0]))
    window = options['window']
    adapt_batches = run_config['adaptation_batches']
    adapt_nsweeps = run_config['adaptation_nsweeps']


    Path(saveplace, 'plots', 'betas').mkdir(parents=True, exist_ok=True)

    fig, axes = pl.subplots(3, 1, figsize=(10, 7), sharex=True)

    #x0 = np.arange(setup[2]) * setup[3]

    for t in range(setup[0]-1):
        # PLOT BETAS
        y_bet = betas[t]
        axes[0].plot(1/y_bet, c=colors[t])

        # PLOT TS_ACCEPTANCE

        x0 = np.arange(setup[2]) * setup[3]

        y_tsw = running(tsw[:, t], window)
        axes[1].plot(x0, y_tsw, alpha=0.75, color=colors[t])

        # PLOT SWAP MEAN DISTANCE
        y_smd = running(smd[:, t], window)
        axes[2].plot(x0, y_smd, alpha=0.75, color=colors[t])

        pbar.update(1)


    axes[0].set_ylabel(r"$T$")
    axes[1].set_ylabel(r"$T_{swap}$")
    axes[2].set_ylabel(r"$SMD$")

    axes[2].set_xlabel("N Step")

    axes[0].set_xscale('log')
    axes[0].set_yscale('log')

    pl.tight_layout()
    pl.savefig(saveplace+f'/plots/betas/rates.{ptfmt}',
                                    bbox_inches='tight')
    pl.close()

    pbar.close()


def plot_beta_density(betas=[], options={}):
    saveplace = options['saveloc']
    ptfmt = options['format']
    pbar = tqdm(total=1)

    fig, axes = pl.subplots(figsize=(4, 3))
    with np.errstate(divide='ignore'):
        log_betas = np.log(betas)

    y = -1.0 / np.diff(log_betas)
    max_index = np.argmax(y)
    x_position = (betas[max_index] + betas[max_index + 1]) / 2

    pl.step(betas[:-1], y,
            color=rc.fg,
            where='post',
            )
    pl.axvline(x=x_position, color='r', linestyle='--',
               label=fr'$\beta={x_position:.3f}$')


    pl.gca().invert_xaxis()
    axes.set_xscale('log')
    axes.set_xlabel(r"$\beta$")
    axes.set_ylabel(r"$\eta(\beta)$")
    pl.legend()
    pl.savefig(saveplace+f'/plots/betas/density.{ptfmt}',
                                        bbox_inches='tight')
    pl.close()
    pbar.update(1)
    pbar.close()


def plot_astrometry1(options={}):
    """Retained compatibility no-op for historical plotting integrations."""


def _activity_plot_results(my_data, options):
    """Adapt the historical prototype frame, or reuse computed diagnostics.

    A model frame cannot restore raw indicator units, errors, or missing masks.
    Pass Simulation.activity_diagnostics for provenance-preserving plots.
    """
    from .controller.activity import analyze
    if isinstance(my_data, dict) and 'periodograms' in my_data:
        return my_data
    records = []
    flags = my_data['Flag'].to_numpy() if 'Flag' in my_data else np.ones(len(my_data), int)
    for instrument in np.unique(flags):
        frame = my_data.loc[flags == instrument]
        indices = []
        for label in frame.columns:
            if label.startswith('Staract ' + str(int(instrument)) + ' '):
                values = frame[label].to_numpy()
                indices.append(dict(id=label, canonical_name='unknown', original_label=label,
                                    values=values, errors=np.full(len(frame), np.nan),
                                    available=np.isfinite(values)))
        records.append(dict(instrument=int(instrument), label=str(instrument),
                            time=frame['BJD'].to_numpy(), rv=frame['RV'].to_numpy(),
                            rv_error=frame['eRV'].to_numpy(), indices=indices))
    result = analyze(records, config=options.get('diagnostics', {}))
    result['limitations'].append('Prototype dataframe adapter uses already transformed model values; raw indicator units and original missing masks are unavailable.')
    return result


def plot_periodogram_new(my_data, options=None):
    """Plot computed diagnostics; a dataframe is an explicit legacy adapter."""
    from .controller.activity import plot_periodograms
    options = options or {}
    result = _activity_plot_results(my_data, options)
    destination = Path(options['saveloc']) / 'plots' if options.get('saveloc') else None
    figures = plot_periodograms(result, destination)
    if destination is not None:
        for figure in figures:
            pl.close(figure)
    return result


def plot_correlogram(my_data, options=None):
    """Plot stored correlation coefficients without recomputing their analysis."""
    from .controller.activity import plot_correlograms
    options = options or {}
    result = _activity_plot_results(my_data, options)
    destination = Path(options['saveloc']) / 'plots' if options.get('saveloc') else None
    figure = plot_correlograms(result, destination)
    if destination is not None:
        pl.close(figure)
    return result


def activate_paper_mode():
    # TITLE
    matplotlib.rcParams['font.size'] = 22

    # AXIS
    matplotlib.rcParams['axes.labelsize'] = 22

    # FRAME
    matplotlib.rcParams['axes.linewidth'] = 3

    # errorbar
    matplotlib.rcParams['lines.markersize'] = 7


#
