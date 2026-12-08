import copy

import emc2
import numpy as np
import pytest
import xarray as xr


def test_radar_moments_all_convective():
    instrument = emc2.core.instruments.KAZR('nsa')
    my_model = emc2.core.model.TestConvection()
    my_model = emc2.simulator.subcolumn.set_convective_sub_col_frac(my_model,
                                                                    'cl', N_columns=8)
    my_model = emc2.simulator.subcolumn.set_convective_sub_col_frac(my_model,
                                                                    'ci', N_columns=8)
    my_model = emc2.simulator.subcolumn.set_stratiform_sub_col_frac(my_model)
    my_model = emc2.simulator.subcolumn.set_precip_sub_col_frac(my_model, False)
    my_model = emc2.simulator.subcolumn.set_precip_sub_col_frac(my_model, True)
    my_model = emc2.simulator.subcolumn.set_q_n(my_model, 'cl', is_conv=True, qc_flag=False)
    my_model = emc2.simulator.subcolumn.set_q_n(my_model, 'ci', is_conv=True, qc_flag=False)
    my_model = emc2.simulator.subcolumn.set_q_n(my_model, 'pl', is_conv=True, qc_flag=False)
    my_model = emc2.simulator.subcolumn.set_q_n(my_model, 'pi', is_conv=True, qc_flag=False)
    my_model = emc2.simulator.radar_moments.calc_radar_moments(instrument, my_model, True)
    assert np.nanmax(my_model.ds["sub_col_Ze_tot_conv"].values) > 20
    assert np.nanmax(my_model.ds["sub_col_Ze_cl_conv"].values) > -10.
    assert np.nanmax(my_model.ds["sub_col_Ze_pl_conv"].values) > 20.

    # Ze_min should increase with height
    my_model = emc2.simulator.attenuation.calc_radar_Ze_min(instrument, my_model)
    assert np.all(np.logical_or(np.diff(my_model.ds["Ze_min"].values) > 0,
                                np.isnan(np.diff(my_model.ds['Ze_min'].values))))


def test_radar_classification():
    instrument = emc2.core.instruments.KAZR('nsa')
    my_model = emc2.core.model.TestConvection()
    my_model = emc2.simulator.subcolumn.set_convective_sub_col_frac(my_model,
                                                                    'cl', N_columns=8)
    my_model = emc2.simulator.subcolumn.set_convective_sub_col_frac(my_model,
                                                                    'ci', N_columns=8)
    my_model = emc2.simulator.subcolumn.set_stratiform_sub_col_frac(my_model)
    my_model = emc2.simulator.subcolumn.set_precip_sub_col_frac(my_model, False)
    my_model = emc2.simulator.subcolumn.set_precip_sub_col_frac(my_model, True)
    my_model = emc2.simulator.subcolumn.set_q_n(my_model, 'cl', is_conv=True, qc_flag=False)
    my_model = emc2.simulator.subcolumn.set_q_n(my_model, 'ci', is_conv=True, qc_flag=False)
    my_model = emc2.simulator.subcolumn.set_q_n(my_model, 'pl', is_conv=True, qc_flag=False)
    my_model = emc2.simulator.subcolumn.set_q_n(my_model, 'pi', is_conv=True, qc_flag=False)
    my_model = emc2.simulator.subcolumn.set_q_n(my_model, 'cl', is_conv=False, qc_flag=False)
    my_model = emc2.simulator.subcolumn.set_q_n(my_model, 'ci', is_conv=False, qc_flag=False)
    my_model = emc2.simulator.subcolumn.set_q_n(my_model, 'pl', is_conv=False, qc_flag=False)
    my_model = emc2.simulator.subcolumn.set_q_n(my_model, 'pi', is_conv=False, qc_flag=False)
    my_model = emc2.simulator.radar_moments.calc_radar_moments(instrument, my_model, True)
    my_model = emc2.simulator.radar_moments.calc_radar_moments(instrument, my_model, False)
    assert np.nanmax(my_model.ds["sub_col_Ze_tot_conv"].values) > 20
    assert np.nanmax(my_model.ds["sub_col_Ze_cl_conv"].values) > -10.
    assert np.nanmax(my_model.ds["sub_col_Ze_pl_conv"].values) > 20.

    # Ze_min should increase with height
    my_model = emc2.simulator.attenuation.calc_radar_Ze_min(instrument, my_model)
    assert np.all(np.logical_or(np.diff(my_model.ds["Ze_min"].values) > 0,
                                np.isnan(np.diff(my_model.ds['Ze_min'].values))))
    my_model = emc2.simulator.radar_moments.calc_total_reflectivity(my_model)
    my_model = emc2.simulator.classification.radar_classify_phase(instrument, my_model)
    assert np.sum(my_model.ds.phase_mask_KAZR_sounding_all_hyd.values) > 10


def test_radar_moments_all_stratiform():
    instrument = emc2.core.instruments.KAZR('nsa')
    my_model = emc2.core.model.TestAllStratiform()
    my_model = emc2.simulator.subcolumn.set_convective_sub_col_frac(my_model,
                                                                    'cl', N_columns=8)
    my_model = emc2.simulator.subcolumn.set_convective_sub_col_frac(my_model,
                                                                    'ci', N_columns=8)
    my_model = emc2.simulator.subcolumn.set_stratiform_sub_col_frac(my_model)
    my_model = emc2.simulator.subcolumn.set_precip_sub_col_frac(my_model, False)
    my_model = emc2.simulator.subcolumn.set_precip_sub_col_frac(my_model, True)
    my_model = emc2.simulator.subcolumn.set_q_n(my_model, 'cl', is_conv=False, qc_flag=False)
    my_model = emc2.simulator.subcolumn.set_q_n(my_model, 'ci', is_conv=False, qc_flag=False)
    my_model = emc2.simulator.subcolumn.set_q_n(my_model, 'pl', is_conv=False, qc_flag=False)
    my_model = emc2.simulator.subcolumn.set_q_n(my_model, 'pi', is_conv=False, qc_flag=False)
    my_model = emc2.simulator.radar_moments.calc_radar_moments(instrument, my_model, False)
    assert np.nanmax(my_model.ds["sub_col_Ze_tot_strat"].values) < 80.
    assert np.nanmax(my_model.ds["sub_col_Ze_pi_strat"].values) < 80.
    my_model = emc2.simulator.radar_moments.calc_radar_moments(instrument, my_model, False, use_rad_logic=False)
    assert np.all(np.nanmax(np.abs(my_model.ds["sub_col_Vd_cl_strat"].values)) < 1.5)
    assert np.all(np.nanmax(my_model.ds["sub_col_Vd_pl_strat"].values) <= 1)

    # Ze_min should increase with height
    my_model = emc2.simulator.attenuation.calc_radar_Ze_min(instrument, my_model)
    assert np.all(np.logical_or(np.diff(my_model.ds["Ze_min"].values) > 0,
                                np.isnan(np.diff(my_model.ds['Ze_min'].values))))


@pytest.fixture(scope="module")
def _stratiform_micro_model():
    """A stratiform model with the microphysics-logic radar moments (with Doppler velocity), calculated once."""
    instrument = emc2.core.instruments.KAZR('nsa')
    my_model = emc2.core.model.TestAllStratiform()
    my_model = emc2.simulator.subcolumn.set_convective_sub_col_frac(my_model, 'cl', N_columns=8)
    my_model = emc2.simulator.subcolumn.set_convective_sub_col_frac(my_model, 'ci', N_columns=8)
    my_model = emc2.simulator.subcolumn.set_stratiform_sub_col_frac(my_model, parallel=False)
    my_model = emc2.simulator.subcolumn.set_precip_sub_col_frac(my_model, False, parallel=False)
    for hyd_type in ("cl", "ci", "pl", "pi"):
        my_model = emc2.simulator.subcolumn.set_q_n(my_model, hyd_type, is_conv=False, qc_flag=False, parallel=False)
    my_model = emc2.simulator.radar_moments.calc_radar_moments(
        instrument, my_model, False, use_rad_logic=False, parallel=False)
    return instrument, my_model


def _present(model, hyd_type):
    return model.ds["strat_frac_subcolumns_%s" % hyd_type].values > 0


def test_add_w_to_Vd_large_scale(_stratiform_micro_model):
    _, base = _stratiform_micro_model
    my_model = copy.deepcopy(base)
    my_model.ds["W_LS"] = xr.DataArray(np.full(my_model.ds["z"].shape, 0.3), dims=my_model.ds["z"].dims)
    my_model.w_field = "W_LS"
    before = {name: my_model.ds[name].values.copy() for name in my_model.ds.variables
              if name.startswith(("sub_col_Vd_", "sub_col_sigma_d_"))}
    my_model = emc2.simulator.radar_moments.add_w_to_Vd(my_model)
    n_shifted = 0
    for hyd_type in my_model.hyd_types:
        name = "sub_col_Vd_%s_strat" % hyd_type
        present = _present(my_model, hyd_type)
        np.testing.assert_allclose(my_model.ds[name].values[present], before[name][present] + 0.3)
        np.testing.assert_array_equal(my_model.ds[name].values[~present], before[name][~present])  # not present
        assert my_model.ds[name].attrs["w added"] == "W_LS"
        n_shifted += present.sum()
    assert n_shifted > 0
    tot = "sub_col_Vd_tot_strat"
    np.testing.assert_allclose(my_model.ds[tot].values, before[tot] + 0.3, equal_nan=True)
    for name in before:
        if name.startswith("sub_col_sigma_d_"):  # the spectral width is not affected
            np.testing.assert_array_equal(my_model.ds[name].values, before[name])
    # adding w twice is not allowed
    with pytest.raises(ValueError):
        emc2.simulator.radar_moments.add_w_to_Vd(my_model)


def test_add_w_to_Vd_subcolumn_w(_stratiform_micro_model):
    _, base = _stratiform_micro_model
    my_model = copy.deepcopy(base)
    my_model.w_field = ""  # not used when there is w in the subcolumns
    rng = np.random.default_rng(0)
    q_dims = my_model.ds["strat_q_subcolumns_cl"].dims
    w = rng.normal(0, 0.5, my_model.ds["strat_q_subcolumns_cl"].shape)
    my_model.ds["strat_w_subcolumns"] = xr.DataArray(w, dims=q_dims)
    before = my_model.ds["sub_col_Vd_pl_strat"].values.copy()
    before_tot = my_model.ds["sub_col_Vd_tot_strat"].values.copy()
    my_model = emc2.simulator.radar_moments.add_w_to_Vd(my_model)  # "auto" picks the subcolumn w
    present = _present(my_model, "pl")
    assert present.any()
    np.testing.assert_allclose(my_model.ds["sub_col_Vd_pl_strat"].values[present], (before + w)[present])
    np.testing.assert_allclose(my_model.ds["sub_col_Vd_tot_strat"].values, before_tot + w, equal_nan=True)
    assert my_model.ds["sub_col_Vd_tot_strat"].attrs["w added"] == "strat_w_subcolumns"
    assert my_model.ds["sub_col_Vd_tot_strat"].dims == q_dims


def test_add_w_to_Vd_nothing_to_add_and_invalid_input(_stratiform_micro_model):
    _, base = _stratiform_micro_model
    my_model = copy.deepcopy(base)
    my_model.w_field = ""
    # nothing to add: "auto" leaves the model as is, while an explicit source raises
    before = my_model.ds["sub_col_Vd_tot_strat"].values.copy()
    my_model = emc2.simulator.radar_moments.add_w_to_Vd(my_model)
    np.testing.assert_array_equal(my_model.ds["sub_col_Vd_tot_strat"].values, before)
    assert "w added" not in my_model.ds["sub_col_Vd_tot_strat"].attrs
    with pytest.raises(KeyError):
        emc2.simulator.radar_moments.add_w_to_Vd(my_model, w_source="subcolumns")
    with pytest.raises(ValueError):
        emc2.simulator.radar_moments.add_w_to_Vd(my_model, w_source="large_scale")
    with pytest.raises(ValueError):
        emc2.simulator.radar_moments.add_w_to_Vd(my_model, w_source="other")
    # without the Doppler velocity fields (e.g., radiation logic)
    no_vd = emc2.core.model.TestAllStratiform()
    no_vd.ds["strat_w_subcolumns"] = xr.DataArray(np.zeros((2, 1, 1000)), dims=("subcolumn", "time", "height"))
    with pytest.raises(KeyError):
        emc2.simulator.radar_moments.add_w_to_Vd(no_vd)


def test_calc_radar_moments_add_w(_stratiform_micro_model):
    """The w from `set_sub_col_w` (large-scale mode here) is added by `calc_radar_moments(add_w=True)`."""
    instrument, base = _stratiform_micro_model
    my_model = copy.deepcopy(base)
    my_model.ds["W_LS"] = xr.DataArray(np.full(my_model.ds["z"].shape, -0.2), dims=my_model.ds["z"].dims)
    my_model.w_field = "W_LS"
    my_model = emc2.simulator.subcolumn.set_sub_col_w(my_model, w_mode="large_scale")
    my_model = emc2.simulator.radar_moments.calc_radar_moments(
        instrument, my_model, False, use_rad_logic=False, parallel=False)  # add_w=True is the default
    ref = base.ds["sub_col_Vd_tot_strat"].values
    np.testing.assert_allclose(my_model.ds["sub_col_Vd_tot_strat"].values, ref - 0.2, equal_nan=True)
    assert my_model.ds["sub_col_Vd_tot_strat"].attrs["w added"] == "strat_w_subcolumns"
    # add_w=False does not add w, even if w is available
    no_w = emc2.simulator.radar_moments.calc_radar_moments(
        instrument, copy.deepcopy(base), False, use_rad_logic=False, parallel=False, add_w=False)
    np.testing.assert_allclose(no_w.ds["sub_col_Vd_tot_strat"].values, ref, equal_nan=True)
    assert "w added" not in no_w.ds["sub_col_Vd_tot_strat"].attrs
    # the default is a no-op for a model without w
    default = emc2.simulator.radar_moments.calc_radar_moments(
        instrument, copy.deepcopy(base), False, use_rad_logic=False, parallel=False)
    np.testing.assert_allclose(default.ds["sub_col_Vd_tot_strat"].values, ref, equal_nan=True)
