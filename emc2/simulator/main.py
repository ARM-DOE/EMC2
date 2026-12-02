import numpy as np
from .subcolumn import set_convective_sub_col_frac, set_precip_sub_col_frac
from .subcolumn import set_stratiform_sub_col_frac, set_q_n, set_sub_col_w
from .lidar_moments import calc_lidar_moments, calc_LDR_and_ext, calc_total_alpha_beta
from .radar_moments import calc_radar_moments, calc_total_reflectivity
from .attenuation import calc_radar_Ze_min
from .classification import lidar_classify_phase, lidar_emulate_cosp_phase, radar_classify_phase

_W_FIELDS = ("strat_w_subcolumns", "strat_w_flag", "strat_w_mean_rel_error", "strat_w_ql_w_flux_rel_error",
             "strat_w_ks")


def _can_sample_w(model, use_rad_logic):
    """True if the model has subcolumns and the CLUBB fields that `set_sub_col_w` requires (sgs mode)."""
    clubb_kws = getattr(model, "clubb_kws", None)
    if not clubb_kws or model.num_subcolumns < 2:
        return False
    keys = ["w_var_name", "w_third_name", "w_mean_name"]
    if not use_rad_logic:  # the liquid water flux target of CLUBB is used
        keys.append("w_ql_flux_name")
    names = [clubb_kws.get(key) for key in keys]
    return all(name is not None and name in model.ds.variables.keys() for name in names)


def make_simulated_data(model, instrument, N_columns, do_classify=False, unstack_dims=False,
                        skip_subcol_gen=False, finalize_fields=False, calc_spectral_width=True,
                        single_pass_spectral_width=True, subcol_gen_only=False, seed=0,
                        sample_w="auto", w_kws=None, **kwargs):
    """
    This procedure will make all of the subcolumns and simulated data for each model column.

    NOTE:
    When starting a parallel task (in microphysics approach), it is recommended
    to wrap the top-level python script calling the EMC^2 processing ('lines_of_code')
    with the following command (just below the 'import' statements):
    
    .. code-block:: python
    
        if __name__ == “__main__”:
            lines_of_code

    Parameters
    ----------
    model: :func:`emc2.core.Model`
        The model to make the simulated parameters for.
    instrument: :func:`emc2.core.Instrument`
        The instrument to make the simulated parameters for.
    N_columns: int or None
        The number of subcolumns to generate. Set to None to automatically
        detect from LES 4D data.
    do_classify: bool
        run hydrometeor classification routines when True.
    unstack_dims: bool
        True - unstack the time, lat, and lon dimensions after processing in cases
        of regional model output.
    skip_subcol_gen: bool
        True - skip the subcolumn generator (e.g., in case subcolumn were already generated).
    finalize_fields: bool
        True - set absolute 0 values in"sub_col"-containing fields to np.nan enabling analysis
        and visualization.
    calc_spectral_width: bool
        If False, skips spectral width calculations since these are not always needed for an application
        and are the most computationally expensive. Default is True.
    single_pass_spectral_width: bool
        If True (default), computes spectral width from variance formula during pass 1 using cached
        integrals when calc_spectral_width=True, eliminating the second parallel pass. If False, uses
        original two-pass approach with separate spectral width dispatch (17% less peak RAM usage).
        Only relevant for radar calculations with microphysics logic. Default is True.
    subcol_gen_only: bool
        If True, only returns mass and number distributed among subcolumns and skips moment calculations
    seed: int or None
        Random seed (a non-negative integer) for reproducibility of the subcolumn generator. The default (0) gives
        the same results in every run; None gives non-reproducible results. For an integer seed, the results are identical for any `parallel`
        setting, since the random numbers of each voxel are derived from the seed, the time index, and the
        height index only. See the seeding note in subcolumn.py for full details.
    sample_w: bool or str
        Sampling the vertical velocity, w, in the stratiform subcolumns (`strat_w_subcolumns`; CLUBB sub-grid-scale
        variability, see :func:`emc2.simulator.subcolumn.set_sub_col_w`), which is then added to the Doppler velocity
        (see the `add_w` input of :func:`emc2.simulator.calc_radar_moments`). "auto" (default) - sampling if the
        model has the CLUBB fields (the `clubb_kws` model attribute, e.g., E3SM output that includes them) and
        more than one subcolumn, regardless of the instrument and of the moment calculations (e.g., for evaluating the
        SGS w assumptions with `subcol_gen_only=True`). The w is added to the Doppler velocity only where that velocity
        is calculated (a radar with `use_rad_logic=False`). Note that `use_rad_logic` sets the liquid water flux
        target of the sampling (see `set_sub_col_w`) and should be the same as used for the subcolumn q.
        True - always sampling (if the CLUBB fields are available). False - not sampling.
        The existing w is kept if `skip_subcol_gen` is True; otherwise, it is replaced or removed since the subcolumns
        are regenerated.
    w_kws: dict or None
        Additional keyword arguments of :func:`emc2.simulator.subcolumn.set_sub_col_w` (e.g., `method`, `w_mode`,
        `tolerance`).
    Additional keyword arguments are passed into :func:`emc2.simulator.calc_lidar_moments` or
    :func:`emc2.simulator.calc_radar_moments`

    Returns
    -------
    model: :func:`emc2.core.Model`
        The model with all of the simulated parameters generated.
    """
    hydrometeor_classes = model.conv_frac_names.keys()

    # Cache frequently used attributes to avoid repeated attribute lookups
    process_conv = getattr(model, 'process_conv', False)
    model_name = getattr(model, 'model_name', None)
    mcphys_scheme = getattr(model, 'mcphys_scheme', '').lower()
    inst_class = getattr(instrument, 'instrument_class', '').lower()

    use_rad_logic = kwargs.pop('use_rad_logic', True)

    OD_from_sfc = kwargs.pop('OD_from_sfc', instrument.OD_from_sfc)

    parallel = kwargs.pop('parallel', True)

    chunk = kwargs.pop('chunk', None)

    convert_zeros_to_nan = kwargs.pop('convert_zeros_to_nan', False)

    mask_height_rng = kwargs.pop('mask_height_rng', None)

    hyd_types = kwargs.pop('hyd_types', None)

    mie_val = kwargs.pop('mie_for_ice', None)
    if mie_val is not None:
        # allow a single value to be provided and apply to both conv/strat
        mie_for_ice = {"conv": mie_val, "strat": mie_val}
    else:
        if use_rad_logic:
            mie_for_ice = {"conv": False, "strat": False}
        elif mcphys_scheme == "p3":
            mie_for_ice = {"conv": False, "strat": False}  # ice shape integrated into microphysics
        else:
            mie_for_ice = {"conv": False, "strat": True}  # use True for strat (micro), False for conv (rad)
    use_empiric_calc = kwargs.pop('use_empiric_calc', False)

    if skip_subcol_gen:
        print("Skipping subcolumn generator (make sure subcolumns were already generated).")
    else:
        print("## Creating subcolumns...")
        if process_conv:
            for hyd_type in hydrometeor_classes:
                model = set_convective_sub_col_frac(
                    model, hyd_type, N_columns=N_columns,
                    use_rad_logic=use_rad_logic)
        else:
            print(f"No convective processing for {model_name}")

        # Subcolumn Generator
        model = set_stratiform_sub_col_frac(
            model, use_rad_logic=use_rad_logic, N_columns=N_columns, parallel=parallel, chunk=chunk,
            seed=seed)

        # Build precip_types excluding cloud-only classes
        precip_types = [h for h in hydrometeor_classes if h not in {"cl", "ci"}]

        # Call set_precip_sub_col_frac for stratiform (is_conv=False) and optionally convective
        for is_conv in (False, True) if process_conv else (False,):
            if not is_conv:
                model = set_precip_sub_col_frac(
                    model, is_conv=is_conv, use_rad_logic=use_rad_logic, parallel=parallel, chunk=chunk,
                    precip_types=precip_types, seed=seed)
            else:
                model = set_precip_sub_col_frac(
                    model, is_conv=is_conv, use_rad_logic=use_rad_logic, parallel=parallel, chunk=chunk,
                    seed=seed)

        # Distribute q and N among subcolumns for each hydrometeor type and convective state
        is_conv_list = (False, True) if process_conv else (False,)
        for hyd_type in hydrometeor_classes:
            for is_conv in is_conv_list:
                # For cloud liquid 'cl', use qc_flag=True only for stratiform (is_conv=False)
                if hyd_type == 'cl' and not is_conv:
                    qc_flag = True
                else:
                    qc_flag = False
                model = set_q_n(
                    model, hyd_type, is_conv=is_conv,
                    qc_flag=qc_flag, use_rad_logic=use_rad_logic, parallel=parallel, chunk=chunk,
                    seed=seed)

    # Vertical velocity in subcolumns (CLUBB SGS w)
    if skip_subcol_gen:
        stale_w = []
    else:
        stale_w = [name for name in _W_FIELDS if name in model.ds.variables.keys()]  # the subcolumns were generated
    if sample_w == "auto":
        do_sample_w = _can_sample_w(model, use_rad_logic)
    else:
        do_sample_w = bool(sample_w)
    if do_sample_w:
        if stale_w or "strat_w_subcolumns" not in model.ds.variables.keys():
            print("## Sampling w in the subcolumns...")
            model = set_sub_col_w(model, use_rad_logic=use_rad_logic, parallel=parallel, chunk=chunk, seed=seed,
                                  **(w_kws or {}))
    elif stale_w:
        model.ds = model.ds.drop_vars(stale_w)
        model.ds.attrs.pop("subcolumn_w_mode", None)

    # Skip moment calculations and return only subcolumn-distributed q and N, else continue to simulator
    if subcol_gen_only:
        print("User chose to return only subcolumn generation and skip moment calculations")
    else:

        # Radar Simulator
        if inst_class == "radar":
            print("Generating radar moments...")
            # allow callers to override the reference range via kwargs; default to 1000
            ref_rng = kwargs.pop('ref_rng', 1000)

            model = calc_radar_moments(
                instrument, model, False, OD_from_sfc=OD_from_sfc, hyd_types=hyd_types,
                parallel=parallel, chunk=chunk, mie_for_ice=mie_for_ice["strat"],
                use_rad_logic=use_rad_logic,
                use_empiric_calc=use_empiric_calc, calc_spectral_width=calc_spectral_width,
                single_pass_spectral_width=single_pass_spectral_width, **kwargs)
            if process_conv:
                model = calc_radar_moments(
                    instrument, model, True, OD_from_sfc=OD_from_sfc, hyd_types=hyd_types,
                    parallel=parallel, chunk=chunk, mie_for_ice=mie_for_ice["conv"],
                    use_rad_logic=use_rad_logic,
                    use_empiric_calc=use_empiric_calc, calc_spectral_width=calc_spectral_width,
                    single_pass_spectral_width=single_pass_spectral_width, **kwargs)

            model = calc_radar_Ze_min(instrument, model, ref_rng)
            model = calc_total_reflectivity(model, detect_mask=True)

            if do_classify is True:
                model = radar_classify_phase(
                    instrument, model, mask_height_rng=mask_height_rng,
                    convert_zeros_to_nan=convert_zeros_to_nan)

        # Lidar Simulator
        elif inst_class == "lidar":
            print("Generating lidar moments...")
            ext_OD = kwargs.pop('ext_OD', instrument.ext_OD)
            eta = kwargs.pop('eta', instrument.eta)
            model = calc_lidar_moments(
                instrument, model, False, OD_from_sfc=OD_from_sfc, hyd_types=hyd_types,
                parallel=parallel, eta=eta, chunk=chunk,
                mie_for_ice=mie_for_ice["strat"], use_rad_logic=use_rad_logic,
                use_empiric_calc=use_empiric_calc, **kwargs)
            if process_conv:
                model = calc_lidar_moments(
                    instrument, model, True, OD_from_sfc=OD_from_sfc, hyd_types=hyd_types,
                    parallel=parallel, eta=eta, chunk=chunk,
                    mie_for_ice=mie_for_ice["conv"], use_rad_logic=use_rad_logic,
                    use_empiric_calc=use_empiric_calc, **kwargs)
            model = calc_total_alpha_beta(model, OD_from_sfc=OD_from_sfc, eta=eta)
            model = calc_LDR_and_ext(model, ext_OD=ext_OD, OD_from_sfc=OD_from_sfc, hyd_types=hyd_types)

            if do_classify is True:
                model = lidar_classify_phase(
                    instrument, model, convert_zeros_to_nan=convert_zeros_to_nan)
                model = lidar_emulate_cosp_phase(
                    instrument, model, eta=eta, OD_from_sfc=OD_from_sfc,
                    convert_zeros_to_nan=convert_zeros_to_nan, hyd_types=hyd_types)
        else:
            raise ValueError("Currently, only lidars and radars are supported as instruments.")

    
    
    
    if finalize_fields:
        model.finalize_subcol_fields()
        
    
    # Unstack dims in case of regional model output (typically done at the end of all EMC^2 processing)
    sd = getattr(model, 'stacked_time_dim', None)
    if (sd is not None) and unstack_dims:
        print(f"Unstacking the {sd} dimension (time, lat, and lon dimensions)")
        model.unstack_time_lat_lon()
        
    return model
