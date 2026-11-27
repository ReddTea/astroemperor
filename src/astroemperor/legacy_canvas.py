"""Archived plotting implementations retained for existing external callers.

The active plotting entry points live in canvas. Its compatibility wrappers
load this module only when an older implementation is explicitly requested.
"""

import logging
from copy import deepcopy
from pathlib import Path

import matplotlib.gridspec as gridspec
import matplotlib.pyplot as pl
import numpy as np
import pandas as pd
from tqdm import tqdm

from .canvas import Color_Cycler, plot_periodogram, rc
from .emp_model import ReddModel
from .math_utils import getExtremePoints
from .qol_utils import (fold_dataframe, get_run_temp_directory, get_support,
                        load_generated_module)


def _flatten_parameter_attributes(values):
    """Flatten the nested parameter attributes expected by historical plots."""
    return [value for group in values for value in group]


def plot_trace(sampler=None, eng_name='', my_model=None, options={}):
    trace_modes = options['modes']
    saveplace = options['saveloc'] + '/plots/traces/'
    fmt = options['format']

    if trace_modes is None:
        trace_modes = [0]
    # 0:trace, 1:norm_post, 2:dens_interv, 3:corner
    
    trace_mode_dic = {0:'Trace Plot',
                      1:'Normalised Posterior',
                      2:'Density Interval',
                      3:'Corner Plot'}
    
    
    vn = np.array(_flatten_parameter_attributes(my_model.get_attr_param('name')))[my_model.C_]

    dothis = []
    for i in range(4):
        dothis.append(i in trace_modes)

    try:
        if eng_name == 'reddemcee':
            import arviz as az
            az.rcParams['plot.max_subplots'] = 60

            arviz_data = az.from_emcee(sampler=sampler,
                                        var_names=vn)
            
            for trace_mode in trace_modes:

                # trace
                if trace_mode == 0:
                    circ_mask = np.array(_flatten_parameter_attributes(my_model.get_attr_param('is_circular')))[my_model.C_]
                    circ_var_names = vn[circ_mask]
                    for b in my_model:
                        if b.ndim_ == 0:
                            break
                        vn_b = np.array(b.get_attr('name'))[b.C_]
                        az.plot_trace(arviz_data,
                                    figsize=(14, len(vn_b)*2.5),
                                    var_names=vn_b,
                                    circ_var_names=circ_var_names,
                                    plot_kwargs={'color':rc.fg},
                                    trace_kwargs={'color':rc.fg})

                        pl.subplots_adjust(hspace=0.60)
                        savefigname = saveplace + f'{trace_mode_dic[trace_mode]} {b.name_}.{fmt}'
                        pl.savefig(savefigname)
                        pl.close()

                elif trace_mode == 1:
                    for b in my_model:
                        for p in b[b.C_]:
                            fig, ax = pl.subplots(1, 1)
                            fig.suptitle(p.name)

                            az.plot_dist(arviz_data.posterior[p.name].values,
                                        color=rc.fg,
                                        rug=True,
                                        #figsize=(8, 6),
                                        )
                            #pl.ylabel('Probability Density')
                            pl.xlabel('Value')

                            savefigname = saveplace + f'{trace_mode_dic[trace_mode]} {p.name}.{fmt}'
                            pl.savefig(savefigname)
                elif trace_mode == 2:
                    for b in my_model:
                        if b.ndim_ == 0:
                            break
                        axes = az.plot_density(
                            [arviz_data],
                            var_names=np.array(b.get_attr('name'))[b.C_],
                            shade=0.2,
                            colors=Color_Cycler[b.bnumber_-1],
                            #hdi_markers='v'
                            )

                        fig = axes.flatten()[0].get_figure()
                        fig.suptitle("94% High Density Intervals")

                        savefigname = saveplace + f'{trace_mode_dic[trace_mode]} {b.name_}.{fmt}'
                        pl.savefig(savefigname)
                elif trace_mode == 3:
                    ax = az.plot_pair(arviz_data,
                            kind=["scatter", "kde"],
                            marginals=True,
                            marginal_kwargs={'color':rc.fg},
                            point_estimate="median",
                            scatter_kwargs={'color':rc.fg},
                            point_estimate_kwargs={'color':'red'},
                            point_estimate_marker_kwargs={'color':'red',
                                                        's':200,
                                                        'alpha':0.75},
                            )

                    savefigname = saveplace + f'{trace_mode_dic[trace_mode]}.{fmt}'
                    pl.savefig(savefigname)

                
        elif eng_name == 'dynesty':
            from dynesty import plotting as dyplot
            res2 = sampler
            for trace_mode in trace_modes:
                if trace_mode == 0:
                    # trace
                    for b in my_model:
                        vnb = np.array(b.get_attr('name'))[b.C_]
                        fig, axes = dyplot.traceplot(res2,
                                                    post_color=rc.fg,
                                                    trace_color=rc.fg,
                                                    labels=vnb,
                                                    dims=b.slice_true)
                        savefigname = saveplace + f'{trace_mode_dic[trace_mode]} {b.name_}.{fmt}'
                        pl.savefig(savefigname)
                '''
                elif trace_mode == 1:
                    arviz_data = az.from_emcee(sampler=sampler,
                                                var_names=vn)

                    for b in my_model:
                        for p in b[b.C_]:
                            fig, ax = pl.subplots(1, 1)
                            fig.suptitle(p.name)

                            az.plot_dist(arviz_data.posterior[p.name].values)

                            savefigname = saveplace + f'{trace_mode_dic[trace_mode]} {p.name}.{fmt}'
                            pl.savefig(savefigname)
                    
                elif trace_mode == 2:
                    arviz_data = az.from_emcee(sampler=sampler,
                                                var_names=vn)

                    for b in my_model:
                        axes = az.plot_density(
                            [arviz_data],
                            var_names=np.array(b.get_attr('name'))[b.C_],
                            shade=0.2,
                            #hdi_markers='v'
                            )

                        fig = axes.flatten()[0].get_figure()
                        fig.suptitle("94% High Density Intervals")

                        savefigname = saveplace + f'{trace_mode_dic[trace_mode]} {b.name_}.{fmt}'
                        pl.savefig(savefigname)
                elif trace_mode == 3:
                    arviz_data = az.from_emcee(sampler=sampler,
                                                var_names=vn)

                    ax = az.plot_pair(arviz_data,
                            kind=["scatter", "kde"],
                            marginals=True,
                            marginal_kwargs={'color':rc.fg},
                            point_estimate="median",
                            scatter_kwargs={'color':rc.fg},
                            point_estimate_kwargs={'color':'red'},
                            point_estimate_marker_kwargs={'color':'red',
                                                        's':90},
                            )
                    savefigname = saveplace + f'{trace_mode_dic[trace_mode]}.{fmt}'
                    pl.savefig(savefigname)
                '''
        else:
            print(f'Method is not yet implemented for {eng_name}')
            return None

        pl.close('all')

    except (ValueError, RuntimeError) as error:
        logging.getLogger(__name__).warning(
            'Legacy trace plot failed: %s', error)



def plot_KeplerianModel_old(my_data=None, my_model=None, res=[], common_t=0, options=None):
    if options is None:
        options = {}
    saveloc = options['saveloc']
    saveplace = saveloc + '/plots/models/'
    unsaveplace = saveloc + '/plots/models/uncertainpy/'

    plot_fmt = options['format']
    switch_histogram = options['hist']
    switch_uncertain = options['uncertain']
    switch_errors = options['errors']
    switch_periodogram = options['periodogram']
    switch_celerite = options['celerite']
    logger_level = options['logger_level']
    gC = options['gC']
    use_c = options['use_c']

    # FULL_MODEL
    fm_figsize = (10, 8)

    fm_axhline_kwargs = {'color':'gray', 'linewidth':3}
    fm_errorbar_kwargs = {'marker':'o', 'ls':'', 'alpha':0.8,
                        'lw':2,
                        'markersize':10,
                        'markeredgewidth':1,
                        'markeredgecolor':'k',
                        }

    # LINE
    fm_model_line = {'ls':'--', 'lw':3}  # ?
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

    plot_fmt = 'pdf'
        # PHASE


    common_t = int(common_t)  # my_data['BJD'].min()
    posterior_method = 'GM'

    temp_directory = get_run_temp_directory(saveloc)

    if switch_uncertain:
        import uncertainpy as un
        import chaospy as cp
        if logger_level is not None:
            logging.getLogger("chaospy").setLevel(logger_level)
            logging.getLogger("numpoly").setLevel(logger_level)


    def create_mod1(data_arg, blocks_arg, tail_x, mod_number=0):
        x = ReddModel(blocks_arg, data_RV=data_arg)
        x.switch_plot = True

        x.A_ = []
        x.nins__ = my_model.nins__
        #x.refresh__()  # needed to get nins

        temp_script = temp_directory / f'temp_mod_{Path(saveloc).name}_0{mod_number}.py'

        with open(temp_script, 'w') as f:
            f.write(open(get_support('init_reddemcee.scr')).read())
            # DEPENDENCIES
            if use_c:
                f.write(f'''
from fast_kepler import calc_rv0
''')
            else:
                f.write('''
import kepler
''')
            if switch_celerite:
                f.write('''
import celerite2
import celerite2.terms as cterms
''')
            # CONSTANTS
            f.write(f'''
nan = np.nan
A_ = []
mod_fixed_ = []
gaussian_mixture_objects = dict()

cornums = {my_model.cornums}
''')

            f.write(open(x.write_model(loc=saveloc, tail=tail_x)).read())


    def create_mod(data_arg, blocks_arg, tail_x, mod_number=0):
        x = ReddModel(blocks_arg, data_RV=data_arg)
        x.switch_plot = True

        x.refresh__()  # needed to get nins

        temp_script = temp_directory / f'temp_mod_{Path(saveloc).name}_0{mod_number}.py'

        with open(temp_script, 'w') as f:
            f.write(open(get_support('init_reddemcee.scr')).read())
            # DEPENDENCIES
            if use_c:
                f.write(f'''
from fast_kepler import calc_rv0
''')
            else:
                f.write('''
import kepler
''')
            if switch_celerite:
                f.write('''
import celerite2
import celerite2.terms as cterms
''')
            # CONSTANTS
            f.write(f'''
nan = np.nan
A_ = []
mod_fixed_ = []
gaussian_mixture_objects = dict()

cornums = {my_model.cornums}
''')

            f.write(open(x.write_model(loc=saveloc, tail=tail_x)).read())



    def dual_plot(data, DB, pbar, savename=''):
        data1 = deepcopy(data)
        if DB:
            create_mod(data1, DB, '_DB', 1)
            DM_aux = load_generated_module(
                temp_directory / f'temp_mod_{Path(saveloc).name}_01.py').my_model
            rv_aux, er_aux = DM_aux(ajuste)

        else:
            rv_aux, er_aux = np.zeros(len(data1['residuals'])), np.zeros(len(data1['residuals']))

        data1['RV'] = data1['residuals'] + rv_aux

        # make figure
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
        ax.axhline(0, **fm_axhline_kwargs)
        axr.axhline(0, **fm_axhline_kwargs)

        pl.subplots_adjust(wspace=0.15)

        # plot data
        for n_ins in range(OGM.nins__):
            mask = data1['Flag'] == (n_ins + 1)
            if switch_errors:
                ax.errorbar(data1[mask]['BJD'],
                            data1[mask]['RV'],
                            data1[mask]['eRV'],
                            c=Color_Cycler[n_ins],
                            label=OGM.instrument_names_RV[n_ins],
                            **fm_errorbar_kwargs)

                axr.errorbar(data1[mask]['BJD'],
                             data1[mask]['residuals'],
                             data1[mask]['eRV'],
                            c=Color_Cycler[n_ins],
                            **fm_errorbar_kwargs)
            else:
                #print(f'{data1[mask]['RV']=}')
                ax.plot(data1[mask]['BJD'],
                        data1[mask]['RV'],
                        f'{Color_Cycler[n_ins]}o',
                        label=OGM.instrument_names_RV[n_ins])

                axr.plot(data1[mask]['BJD'],
                         data1[mask]['residuals'],
                         Color_Cycler[n_ins]+'o')

        if switch_periodogram:
            plot_periodogram(data1, options)

        # make continuum
        x_c = np.linspace(data1['BJD'].min(),
                          data1['BJD'].max(),
                          5000)

        DC = pd.DataFrame({'BJD':x_c,
                           'RV':np.zeros_like(x_c),
                           'eRV':np.ones_like(x_c)})

        if len(DB):
            DBc = deepcopy(DB)
            create_mod(DC, DBc, '_DBc', 2)
            DMc_aux = load_generated_module(
                temp_directory / f'temp_mod_{Path(saveloc).name}_02.py').my_model
            rv_aux = DMc_aux(ajuste)[0]
            DC['RV'] = rv_aux

        # plot line
        ax.plot(DC['BJD'],
                DC['RV'],
                color=rc.fg,
                ls=fm_model_line['ls'],
                lw=fm_model_line['lw'],)

        if switch_histogram:
            nbins = 5
            while nbins < len(D):
                counts, bins = np.histogram(data1['RV'],
                                            bins=nbins)

                if (counts==0).any():
                    break
                else:
                    nbins += 1

            nbins = 5
            while nbins < len(D):
                counts, bins = np.histogram(data1['residuals'],
                                            bins=nbins)
                if (counts==0).any():
                    break
                else:
                    nbins += 1

            # PLOT HISTOGRAMS
            axh.hist(data1['RV'],
                     bins=nbins-1, orientation='horizontal', ec=rc.fg, lw=fm_hist['lw'])
            axrh.hist(data1['residuals'],
                      bins=nbins-1, orientation='horizontal', ec=rc.fg, lw=fm_hist['lw'])
            # HIDE TICKS
            axh.tick_params(axis="x", labelbottom=False, labelsize=fm_tick_xsize)
            axh.tick_params(axis="y", labelleft=False)

            axrh.tick_params(axis="y", labelleft=False)
            axrh.tick_params(axis="x", labelsize=fm_tick_xsize)
            axrh.set_xlabel('Counts', fontsize=fm_label_fs)

        # Ticks and labels
        ax.tick_params(axis="x", labelbottom=False)
        axr.tick_params(axis="x", labelsize=fm_tick_xsize)

        ax.tick_params(axis="y", labelsize=fm_tick_ysize)
        axr.tick_params(axis="y", labelsize=fm_tick_ysize)

        #ax.set_title('Keplerian Model', fontsize=fm_title_fs)
        ax.set_ylabel(r'RVs ($\frac{m}{s}$)', fontsize=fm_label_fs)
        ax.legend(fontsize=fm_legend_fs)#, framealpha=0)

        if common_t:
            axr.set_xlabel(f'BJD (days) + {common_t}', fontsize=fm_label_fs)
        else:
            axr.set_xlabel(f'BJD (days)', fontsize=fm_label_fs)

        axr.set_ylabel(r'Residuals ($\frac{m}{s}$)', fontsize=fm_label_fs)


        # SPINES
        for spine in ax.spines.values():
            spine.set_linewidth(fm_frame_lw)
        for spine in axr.spines.values():
            spine.set_linewidth(fm_frame_lw)

        for spine in axh.spines.values():
            spine.set_linewidth(fm_frame_lw)
        for spine in axrh.spines.values():
            spine.set_linewidth(fm_frame_lw)

        fig.savefig(saveplace+'{}.{}'.format(f'{savename}', plot_fmt),
                    bbox_inches='tight')


        pbar.update(1)
        pass


    # find base for t
    #common_t = find_common_integer_sequence(my_data['BJD'])

    #if common_t:
    #    my_data['BJD'] -= common_t

    ## COL
    D = deepcopy(my_data)
    ajuste = res
    OGM = my_model

    # Block selection
    DB_all = list(OGM)
    DB_all_kep = [b for b in OGM if b.display_on_data_==True]  # Keplerians

    # pbar
    pbar_tot = 1 + len(DB_all_kep)
    pbar = tqdm(total=pbar_tot)

    ### MOVE DATA AROUND

    # this model contains everything
    if DB_all:
        create_mod(D, DB_all, '_DB_all', 0)
        DB_all_mod = load_generated_module(
            temp_directory / f'temp_mod_{Path(saveloc).name}_00.py').my_model


    # add additional error and residuals to base model
    ndm, ndferr = DB_all_mod(ajuste)
    #D['eRV_model'] = np.sqrt(ndferr - D['eRV'].values**2)
    D['eRV'] = np.sqrt(ndferr)
    D['residuals'] = D['RV'] - ndm


    ##############
    ##############
    ##############
    #  this model contains just the keplerians
    if DB_all_kep:
        create_mod(D, DB_all_kep, '_DB_all_kep', 1)
        DM_all_kep = load_generated_module(
            temp_directory / f'temp_mod_{Path(saveloc).name}_01.py').my_model
        rv_all_kep, error_all_kep = DM_all_kep(ajuste)

            # RVs without instrumentals!
            

    # FULL MODEL

    if True:
        # Plot top fig, residuals + kep_all
        '''
        # We set unmodels for uncertainties
        if len(DB_all_kep):
            for b in DB_all_kep:
                if b.parameterisation == 0:
                    #kepmod = Keplerian_Model
                    unkepmod = unKeplerian_Model
                    un_model_name = "unKeplerian_Model"
                    chaos_names = ['Period', 'Amplitude', 'Phase', 'Eccentricity', 'Longitude_Periastron']
                if b.parameterisation == 1:
                    #kepmod = Keplerian_Model_1
                    unkepmod = unKeplerian_Model_1
                    un_model_name = "unKeplerian_Model_1"
                    chaos_names = ['lPeriod', 'Amp_sin', 'Amp_cos', 'Ecc_sin', 'Ecc_cos']
                if b.parameterisation == 2:
                    #kepmod = Keplerian_Model_2
                    unkepmod = unKeplerian_Model_2
                    un_model_name = "unKeplerian_Model_2"
                    chaos_names = ['Period', 'Amplitude', 'Time_Periastron', 'Eccentricity', 'Longitude_Periastron']
                if b.parameterisation == 3:
                    #kepmod = Keplerian_Model_3
                    unkepmod = unKeplerian_Model_3
                    un_model_name = "unKeplerian_Model_3"
                    chaos_names = ['Period', 'Amplitude', 'Time_Periastron', 'Ecc_sin', 'Ecc_cos']

        '''
        pass


    fm_model_line['lw'] = 2
    dual_plot(D, DB_all_kep, pbar, savename='KeplerianModel')
    fm_model_line['lw'] = 3

    # PHASEFOLD
    for mode in range(True+switch_uncertain):
        # add a tail to the name if uncertainties
        if mode == 0:
            name_head = ''
            name_tail = ''
        if mode == 1:
            name_head = 'uncertainpy/'
            name_tail = '_uncertainties'
            pbar_tot = len(DB_all_kep)
            pbar = tqdm(total=pbar_tot)
        chaos_thetas = []
        nb_ = 0

        for b in DB_all_kep:
            per = b[0].value
            if b.parameterisation==2 or b.parameterisation==6:
                per = np.exp(b[0].value)
            D_PF = deepcopy(D)
            TB = [deepcopy(b)]                

            D_PF = fold_dataframe(D_PF, per=per)

            if True:
                dual_plot(D_PF, TB, pbar, savename=f'{name_head}{b.name_+name_tail}')
                # get uncertainties
                '''
                if mode==1:
                    un_model = un.Model(run=unkepmod,
                                        labels=['BJD (days)', r'RVs $\frac{m}{s}$'],
                                        interpolate=True,
                                        logger_level=u'error',
                                        #postprocess=func
                                        )

                    chaostheta = {}
                    for i in range(len(b)):
                        if posterior_method == 'GM':
                            if b[i].fixed is None:
                                chaos_holder = cp.Normal(mu=b[i].posterior.mixture_mean,
                                                        sigma=b[i].posterior.mixture_sigma)
                                
                                chaostheta[chaos_names[i]] = cp.Trunc(chaos_holder, lower=b[i].limits[0],
                                                                                    upper=b[i].limits[1])
                            else:
                                chaostheta[chaos_names[i]] = b[i].value_mean

                    #chaos_thetas.append(chaostheta)

                    parameters = un.Parameters(chaostheta)

                    UQ = un.UncertaintyQuantification(model=un_model,
                                                      parameters=parameters,
                                                      logger_level=u'critical',
                                                      logger_filename=unsaveplace+'uncertainpy.log')

                    with nullify_output(suppress_stdout=True, suppress_stderr=True):
                        undata = UQ.quantify(seed=10,
                                             method='pc',
                                             plot=None,
                                             #plot='all',
                                             pc_method='collocation',
                                             logger_level=u'critical',
                                             figure_folder=unsaveplace+'figures',
                                             data_folder=unsaveplace+'data',
                                             single=False)

                    keplerian_data = un.Data('{}data/{}.h5'.format(unsaveplace,
                                                                   un_model_name))

                    untime = undata[un_model_name].time
                    unmean = undata[un_model_name].mean
                    unvariance = undata[un_model_name].variance
                    unpercentile_5 = undata[un_model_name].percentile_5
                    unpercentile_95 = undata[un_model_name].percentile_95
                    unsensitivity = undata[un_model_name].sobol_first
                '''

                '''
                # plot uncertainties
                if mode == 1:
                    ax.fill_between(untime,
                                    unpercentile_5,
                                    unpercentile_95,
                                    color=rc.fg,
                                    alpha=0.5)


                    if True:
                        figs, axs = pl.subplots(figsize=(8, 6))
                        for i in range(unsensitivity.shape[0]):
                            axs.plot(untime, unsensitivity[i],
                                       linewidth=1.5,
                                       )
                        axs.set_title('First-order Sobol indices')
                        axs.set_xlabel(f'BJD (days)',
                                       fontsize=fm_label_fs)
                        axs.set_ylabel('First-order Sobol indices',
                                       fontsize=fm_label_fs)
                        axs.legend(parameters.get_from_uncertain(),
                                            loc='upper right',
                                            framealpha=0.5)

                        figs.savefig(saveplace+f'{name_head}sobol_{b.name_+name_tail}.{plot_fmt}',
                                   bbox_inches='tight')
                        pl.close(figs)

                '''

            nb_ += 1

        pbar.close()
    return chaos_thetas



def plot_periodogram_old(my_data, options, tail_name=''):
    from scipy.signal import lombscargle
    if options is None:
        options = {}

    saveplace = options['saveloc'] + '/plots/'
    plot_fmt = options['format']
    x = my_data['BJD'] - min(my_data['BJD']) + 0.1
    y = my_data['residuals']
    yerr = my_data['eRV']

    # other params
    Nfreq = 20000
    periods = np.linspace(x.min(), x.max()/2, Nfreq)
    ang_freqs = 2 * np.pi / periods

    maxpoints = 5
    ide = np.arange(maxpoints)+1

    TITLE = 'Residuals Periodogram'
    xaxis_label = 'Period (days)'
    yaxis_label = 'Power'
    title_fontsize = 'large'
    label_fontsize = 'medium'
    line_style = '-'
    line_color = rc.fg
    hsize, vsize = 10, 8
    dpi = 80
    xlog = True
    ylog = False

    scatter_marker_style = 'o'
    scatter_size = 40
    scatter_color = '#FF0000'
    scatter_alpha = 1

    method = 0
    t = np.ascontiguousarray(x.values)
    mag = np.ascontiguousarray(y.values)
    #dmag = np.ascontiguousarray(yerr.values)

    if method == 0:
        power = lombscargle(t, mag - np.mean(mag), ang_freqs)
        N = len(t)
        power *= 2 / (N * np.std(mag) ** 2)

    # Plot
    fig, ax = pl.subplots(figsize=(hsize, vsize), dpi=dpi)
    pl.title(TITLE, fontsize=title_fontsize)

    idx = getExtremePoints(power, typeOfExtreme='max', maxPoints=maxpoints)

    pl.plot(periods, power, ls=line_style, c=line_color)
    # fap line

    #ax.annotate('0.1% significance level', (3, 0.13))
    #pl.plot(periods, np.ones_like(periods)*0.12, ls='--', c=line_color, alpha=0.5)

    pl.scatter(periods[idx], power[idx],
                marker=scatter_marker_style,
                s=scatter_size, c=scatter_color,
                alpha=scatter_alpha)

    for i in idx:
        ax.annotate(f' Max = {np.round(periods[i], 2)}', (periods[i]+10, power[i]))

        ax.set_title(TITLE, fontsize=title_fontsize)
        ax.set_xlabel(xaxis_label, fontsize=label_fontsize)
        ax.set_ylabel(yaxis_label, fontsize=label_fontsize)

        if xlog:
            ax.set_xscale('log')
        if ylog:
            ax.set_yscale('log')

    #tabable = np.array([periods[idx][::-1], power[idx][::-1]])
    #taball = np.vstack([ide, tabable])
    #headers = ['Rank', 'Period', 'Power']

    #ax.table(cellText=taball.T, colLabels=headers, loc='top right')

    pl.savefig(f'{saveplace}periodogram{tail_name}.{plot_fmt}')
    pl.close(fig)

