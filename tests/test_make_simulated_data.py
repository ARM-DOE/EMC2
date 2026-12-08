import emc2
import numpy as np
import pytest
import xarray as xr

CLUBB_KWS = {"w_var_name": "WP2", "w_third_name": "WP3", "w_mean_name": "WLARGE", "interface_dim": "ilev",
             "w_ql_flux_name": "WPRCP", "w_ql_flux_conversion": 1.0}
W_NAMES = ("strat_w_subcolumns", "strat_w_flag", "strat_w_mean_rel_error", "strat_w_ql_w_flux_rel_error",
           "strat_w_ks")


def _model(with_clubb=True, w_mean=0.1):
    """A stratiform test model, with synthetic CLUBB fields (variance, third moment, and liquid water flux on the
    height interfaces, and the large-scale w) and the model attributes that point to them."""
    my_model = emc2.core.model.TestAllStratiform()
    if with_clubb:
        n_time, n_height = my_model.ds["z"].shape
        for name, value in (("WP2", 0.25), ("WP3", 0.05), ("WPRCP", 0.02)):
            my_model.ds[name] = xr.DataArray(np.full((n_time, n_height + 1), value), dims=("time", "ilev"))
        my_model.ds["WLARGE"] = xr.DataArray(np.full((n_time, n_height), w_mean), dims=("time", "height"))
        my_model.clubb_kws = dict(CLUBB_KWS)
        my_model.w_field = "WLARGE"  # (defined for the E3SM family)
    return my_model


def _simulate(model, instrument, **kwargs):
    return emc2.simulator.main.make_simulated_data(model, instrument, 8, **kwargs)


def test_sample_w_auto_in_radar_microphysics_logic():
    KAZR = emc2.core.instruments.KAZR('nsa')
    sampled = _simulate(_model(), KAZR, use_rad_logic=False)
    w = sampled.ds["strat_w_subcolumns"]
    assert w.attrs["w_mode"] == "sgs" and w.attrs["seed"] == 0 and w.dims == sampled.ds["strat_q_subcolumns_cl"].dims
    assert all(name in sampled.ds.variables for name in W_NAMES)
    for name in ("sub_col_Vd_tot_strat", "sub_col_Vd_cl_strat"):
        assert sampled.ds[name].attrs["w added"] == "strat_w_subcolumns"  # the subcolumn w and not the large-scale w

    # the Doppler velocity differs from the one without w by exactly w
    plain = _simulate(_model(), KAZR, use_rad_logic=False, sample_w=False, add_w=False)
    assert not any(name in plain.ds.variables for name in W_NAMES)
    diff = sampled.ds["sub_col_Vd_tot_strat"].values - plain.ds["sub_col_Vd_tot_strat"].values
    finite = np.isfinite(diff)
    assert finite.any()
    np.testing.assert_allclose(diff[finite], w.values[finite], atol=1e-6)
    assert np.nanstd(w.values) > 0  # the variability among the subcolumns


def test_sample_w_not_in_auto_conditions():
    KAZR = emc2.core.instruments.KAZR('nsa')
    HSRL = emc2.core.instruments.HSRL()
    # the instrument and the logic do not matter (w is available for evaluating the SGS assumptions); the zero flux
    # target is used with the radiation logic, which does not even need the CLUBB flux field
    rad = _model()
    rad.ds = rad.ds.drop_vars("WPRCP")
    rad = _simulate(rad, KAZR)
    assert rad.ds["strat_w_subcolumns"].attrs["ql_w_flux_constraint"] == "zero"
    assert "w added" not in rad.ds["sub_col_Ze_tot_strat"].attrs  # (there is no Doppler velocity in this approach)
    lidar = _simulate(_model(), HSRL, use_rad_logic=False)
    assert lidar.ds["strat_w_subcolumns"].attrs["ql_w_flux_constraint"] == "clubb"
    # but not without the CLUBB flux field if the microphysics logic needs it, or without the CLUBB fields
    no_flux = _model()
    no_flux.ds = no_flux.ds.drop_vars("WPRCP")
    assert "strat_w_subcolumns" not in _simulate(no_flux, HSRL, use_rad_logic=False).ds.variables
    no_clubb = _simulate(_model(with_clubb=False), KAZR, use_rad_logic=False)
    assert "strat_w_subcolumns" not in no_clubb.ds.variables
    assert "w added" not in no_clubb.ds["sub_col_Vd_tot_strat"].attrs  # no w at all
    # CLUBB names that do not match the dataset
    missing = _model()
    missing.clubb_kws = {**CLUBB_KWS, "w_third_name": "NOT_THERE"}
    assert "strat_w_subcolumns" not in _simulate(missing, KAZR, use_rad_logic=False).ds.variables


def test_sample_w_options():
    KAZR = emc2.core.instruments.KAZR('nsa')
    # only the subcolumns (the radiation logic does not need the CLUBB flux field)
    gen_only = _model()
    gen_only.ds = gen_only.ds.drop_vars("WPRCP")
    gen_only = _simulate(gen_only, KAZR, subcol_gen_only=True)
    assert "strat_w_subcolumns" in gen_only.ds.variables and "sub_col_Ze_tot_strat" not in gen_only.ds.variables
    # no sampling
    assert "strat_w_subcolumns" not in _simulate(_model(), KAZR, sample_w=False).ds.variables
    # sampler settings
    forced = _simulate(_model(), KAZR, sample_w=True, w_kws={"method": "retry"})
    assert forced.ds["strat_w_subcolumns"].attrs["w sampling method"] == "retry"
    assert forced.ds["strat_w_subcolumns"].attrs["ql_w_flux_constraint"] == "zero"  # use_rad_logic=True
    # forced sampling without the CLUBB fields is an error
    with pytest.raises(ValueError):
        _simulate(_model(with_clubb=False), KAZR, sample_w=True)
    # the default seed (0) gives reproducible w
    again = _simulate(_model(), KAZR, sample_w=True, w_kws={"method": "retry"})
    np.testing.assert_array_equal(again.ds["strat_w_subcolumns"].values, forced.ds["strat_w_subcolumns"].values)


def test_sample_w_with_skipped_and_regenerated_subcolumns():
    KAZR = emc2.core.instruments.KAZR('nsa')
    my_model = _simulate(_model(), KAZR, subcol_gen_only=True)
    w = my_model.ds["strat_w_subcolumns"].values.copy()
    # skipping the subcolumn generator keeps the w (and the moments use it)
    my_model = _simulate(my_model, KAZR, skip_subcol_gen=True, use_rad_logic=False)
    np.testing.assert_array_equal(my_model.ds["strat_w_subcolumns"].values, w)
    assert my_model.ds["sub_col_Vd_tot_strat"].attrs["w added"] == "strat_w_subcolumns"
    # regenerated subcolumns without w sampling remove the stale w (so the large-scale w is used)
    my_model = _simulate(my_model, KAZR, sample_w=False, use_rad_logic=False)
    assert not any(name in my_model.ds.variables for name in W_NAMES)
    assert "subcolumn_w_mode" not in my_model.ds.attrs
    assert my_model.ds["sub_col_Vd_tot_strat"].attrs["w added"] == "WLARGE"
