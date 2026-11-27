# API Reference

Set `Simulation.astrometry_mode` before `load_data()` to select `GOST`, `none`,
`hip2_iad_recalibrated`, or `catalogue`. The default Python `None` retains
automatic legacy selection. See [joint astrometry](../tutorials/joint-gaia-dr4.md)
for automatic local inputs, metadata and orbital time scales.

## Documentation for `EMPEROR`

::: astroemperor.emp.Simulation
    handler: python
    options:
        show_root_heading: false
        show_source: true
        inherited_members: true
        members:
            - load_data
            - set_engine
            - update_model
            - prepare_joint_model
            - joint_astrometry_report
            - run
            - autorun
            - add_condition
            - apply_conditions
            - postprocess
            - add_keplerian
            - add_offset
            - add_jitter
            - add_moav
            - add_sai
            - add_acceleration
            - add_sinusoid
            - add_magnetic_cycle
            - add_celerite
            - set_comparison_criteria
            - set_tolerance
            - run_plot_routines
            - write_script
