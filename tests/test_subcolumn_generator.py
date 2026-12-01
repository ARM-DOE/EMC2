import emc2
import inspect
import pytest
import numpy as np
import xarray as xr


def test_set_convective_profile():
    my_model = emc2.core.model.TestConvection()
    column_ds = emc2.simulator.subcolumn.set_convective_sub_col_frac(my_model,
                                                                     'cl', N_columns=8)
    where_gt_1km = np.argwhere(np.logical_and(
        column_ds.ds['z'].values[0] > 1000.,
        column_ds.ds['t'].values[0] >= 273.15))
    where_lt_1km = np.argwhere(np.logical_and(
        column_ds.ds['z'].values[0] < 1000.,
        column_ds.ds['t'].values[0] >= 273.15))
    print(where_lt_1km.shape)
    assert np.all(column_ds.ds['conv_frac_subcolumns_cl'].values[:, 0, where_gt_1km])
    assert np.all(~column_ds.ds['conv_frac_subcolumns_cl'].values[:, 0, where_lt_1km])
    
    # Set convective fraction to half, but still have 8 subcolumns
    my_model.ds[my_model.conv_frac_names['cl']] *= 0.5
    column_ds = emc2.simulator.subcolumn.set_convective_sub_col_frac(my_model,
                                                                     'cl')
    assert np.all(column_ds.ds['conv_frac_subcolumns_cl'].values[:4, 0, where_gt_1km])
    assert np.all(~column_ds.ds['conv_frac_subcolumns_cl'].values[4:, 0, where_gt_1km])

    # Zero convection = all false arrays
    my_model.ds[my_model.conv_frac_names['cl']] *= 0
    column_ds = emc2.simulator.subcolumn.set_convective_sub_col_frac(my_model,
                                                                     'cl')
    assert np.all(~column_ds.ds['conv_frac_subcolumns_cl'].values)


def test_set_stratiform_profile():
    my_model = emc2.core.model.TestAllStratiform()
    my_model = emc2.simulator.subcolumn.set_convective_sub_col_frac(my_model,
                                                                    'cl', N_columns=8)
    my_model = emc2.simulator.subcolumn.set_convective_sub_col_frac(my_model,
                                                                    'ci', N_columns=8)
    my_model = emc2.simulator.subcolumn.set_stratiform_sub_col_frac(my_model)
    where_gt_1km = np.where(np.logical_and(my_model.ds['height'] > 1000.,
                                           my_model.ds['t'] >= 273.15))[0]

    assert np.all(my_model.ds['strat_frac_subcolumns_cl'].values[:, where_gt_1km])
    assert np.all(~my_model.ds['conv_frac_subcolumns_cl'].values[:, where_gt_1km])

    my_model = emc2.core.model.TestHalfAndHalf()
    my_model = emc2.simulator.subcolumn.set_convective_sub_col_frac(my_model,
                                                                    'cl', N_columns=8)
    my_model = emc2.simulator.subcolumn.set_convective_sub_col_frac(my_model,
                                                                    'ci', N_columns=8)
    my_model = emc2.simulator.subcolumn.set_stratiform_sub_col_frac(my_model)
    where_gt_1km = np.where(np.logical_and(my_model.ds['z'] > 1000.,
                                           my_model.ds['t'] >= 273.15))[0]

    num_strat = np.sum(my_model.ds['strat_frac_subcolumns_cl'].values[:, where_gt_1km])
    num_conv = np.sum(my_model.ds['conv_frac_subcolumns_cl'].values[:, where_gt_1km])
    assert num_strat == num_conv
    num_strat = np.sum(my_model.ds['strat_frac_subcolumns_cl'].values[:, where_gt_1km[0]])
    num_conv = np.sum(my_model.ds['conv_frac_subcolumns_cl'].values[:, where_gt_1km[0]])
    assert num_strat == 480
    assert num_conv == 480

    my_model = emc2.core.model.TestHalfAndHalf()
    my_model.ds[my_model.strat_frac_names['cl']] *= 0.5
    my_model.ds[my_model.strat_frac_names['ci']] *= 0.5
    my_model.ds[my_model.conv_frac_names['cl']] *= 0.5
    my_model.ds[my_model.conv_frac_names['ci']] *= 0.5
    my_model = emc2.simulator.subcolumn.set_convective_sub_col_frac(my_model, 'cl', N_columns=8)
    my_model = emc2.simulator.subcolumn.set_convective_sub_col_frac(my_model, 'ci', N_columns=8)
    my_model = emc2.simulator.subcolumn.set_stratiform_sub_col_frac(my_model)
    num_strat = np.sum(my_model.ds['strat_frac_subcolumns_cl'].values[:, where_gt_1km[1]])
    num_conv = np.sum(my_model.ds['conv_frac_subcolumns_cl'].values[:, where_gt_1km[1]])
    assert num_conv == 240
    assert num_strat == 240

    my_model = emc2.core.model.TestHalfAndHalf()
    my_model.ds[my_model.strat_frac_names['cl']] *= 0.25
    my_model.ds[my_model.strat_frac_names['ci']] *= 0.25
    my_model.ds[my_model.conv_frac_names['cl']] *= 0.25
    my_model.ds[my_model.conv_frac_names['ci']] *= 0.25
    my_model = emc2.simulator.subcolumn.set_convective_sub_col_frac(my_model, 'cl', N_columns=8)
    my_model = emc2.simulator.subcolumn.set_convective_sub_col_frac(my_model, 'ci', N_columns=8)
    my_model = emc2.simulator.subcolumn.set_stratiform_sub_col_frac(my_model)
    num_strat = np.sum(my_model.ds['strat_frac_subcolumns_cl'].values[:, where_gt_1km[0]])
    num_conv = np.sum(my_model.ds['conv_frac_subcolumns_cl'].values[:, where_gt_1km[0]])
    assert num_conv == 120
    assert num_strat == 120


def test_set_precip_profile():
    my_model = emc2.core.model.TestAllStratiform()
    my_model = emc2.simulator.subcolumn.set_convective_sub_col_frac(my_model,
                                                                    'cl', N_columns=8)
    my_model = emc2.simulator.subcolumn.set_convective_sub_col_frac(my_model,
                                                                    'ci', N_columns=8)
    my_model = emc2.simulator.subcolumn.set_stratiform_sub_col_frac(my_model)
    my_model = emc2.simulator.subcolumn.set_precip_sub_col_frac(my_model, is_conv=False)
    my_model = emc2.simulator.subcolumn.set_precip_sub_col_frac(my_model, is_conv=True)
    where_gt_1km = np.where(np.logical_and(my_model.ds['height'] > 1000.,
                                           my_model.ds['t'] >= 273.15))[0]

    assert np.all(my_model.ds['strat_frac_subcolumns_pl'].values[:, where_gt_1km])
    assert np.all(~my_model.ds['conv_frac_subcolumns_pl'].values[:, where_gt_1km])

    my_model = emc2.core.model.TestHalfAndHalf()
    my_model = emc2.simulator.subcolumn.set_convective_sub_col_frac(my_model,
                                                                    'cl', N_columns=8)
    my_model = emc2.simulator.subcolumn.set_convective_sub_col_frac(my_model,
                                                                    'ci', N_columns=8)
    my_model = emc2.simulator.subcolumn.set_stratiform_sub_col_frac(my_model)
    my_model = emc2.simulator.subcolumn.set_precip_sub_col_frac(my_model, is_conv=False)
    my_model = emc2.simulator.subcolumn.set_precip_sub_col_frac(my_model, is_conv=True)
    where_gt_1km = np.where(np.logical_and(my_model.ds['height'] > 1000.,
                                           my_model.ds['t'] >= 273.15))[0]
    num_strat = np.sum(my_model.ds['strat_frac_subcolumns_pl'].values[:, where_gt_1km], axis=0)
    num_conv = np.sum(my_model.ds['conv_frac_subcolumns_pl'].values[:, where_gt_1km], axis=0)

    assert np.all(num_strat == 4)
    assert np.all(num_conv == 4)

    my_model = emc2.core.model.TestHalfAndHalf()
    my_model.ds[my_model.strat_frac_names['pl']] *= 0.25
    my_model.ds[my_model.strat_frac_names['pi']] *= 0.25
    my_model.ds[my_model.conv_frac_names['pl']] *= 0.5
    my_model.ds[my_model.conv_frac_names['pi']] *= 0.5

    my_model = emc2.simulator.subcolumn.set_convective_sub_col_frac(my_model,
                                                                    'cl', N_columns=8)
    my_model = emc2.simulator.subcolumn.set_convective_sub_col_frac(my_model,
                                                                    'ci', N_columns=8)
    my_model = emc2.simulator.subcolumn.set_stratiform_sub_col_frac(my_model)
    my_model = emc2.simulator.subcolumn.set_precip_sub_col_frac(my_model, is_conv=False)
    my_model = emc2.simulator.subcolumn.set_precip_sub_col_frac(my_model, is_conv=True)
    where_gt_1km = np.where(np.logical_and(my_model.ds['height'] > 1000.,
                                           my_model.ds['t'] >= 273.15))[0]

    num_strat = np.sum(my_model.ds['strat_frac_subcolumns_pl'].values[:, where_gt_1km], axis=0)
    num_conv = np.sum(my_model.ds['conv_frac_subcolumns_pl'].values[:, where_gt_1km], axis=0)

    assert np.all(num_strat == 1)
    assert np.all(num_conv == 2)


def test_set_qn():
    my_model = emc2.core.model.TestAllStratiform()
    my_model = emc2.simulator.subcolumn.set_convective_sub_col_frac(my_model,
                                                                    'cl', N_columns=8)
    my_model = emc2.simulator.subcolumn.set_convective_sub_col_frac(my_model,
                                                                    'ci', N_columns=8)
    my_model = emc2.simulator.subcolumn.set_stratiform_sub_col_frac(my_model)
    my_model = emc2.simulator.subcolumn.set_precip_sub_col_frac(my_model, is_conv=False)
    my_model = emc2.simulator.subcolumn.set_precip_sub_col_frac(my_model, is_conv=True)
    my_model = emc2.simulator.subcolumn.set_q_n(my_model, 'cl', is_conv=False, qc_flag=False)
    where_gt_1km = np.where(np.logical_and(my_model.ds['height'] > 1000.,
                                           my_model.ds['t'] >= 273.15))[0]
    # There should only be a field named
    assert "strat_q_subcolumns_cl" in my_model.ds.variables.keys()
    q_sum = np.mean(my_model.ds["strat_q_subcolumns_cl"].values, axis=0)
    assert np.all(q_sum[where_gt_1km] > 0)
    assert np.all(q_sum[~where_gt_1km] == 0)
    qcl = my_model.ds[my_model.q_names_stratiform["cl"]].values
    np.testing.assert_almost_equal(q_sum, qcl)


CLUBB_KWS = {"w_var_name": "WP2", "w_third_name": "WP3", "w_mean_name": "WLARGE", "interface_dim": "ilev",
             "w_ql_flux_name": "WPRCP", "w_ql_flux_conversion": 1.0}


def _model_for_w_sampling(N_columns=64, use_rad_logic=True, qc_flag=False, w_mean=0.1, w_var=0.25, w_third=0.05,
                          ql_w_flux=0.02, seed=0, cl_fraction=1.0):
    """A stratiform model (liquid between 1 and 2.3 km, ice above) with subcolumn q and synthetic CLUBB fields.
    The liquid cloud fraction is `cl_fraction` (1 - overcast)."""
    my_model = emc2.core.model.TestAllStratiform()
    my_model.ds["cldsscl"] = my_model.ds["cldsscl"] * cl_fraction
    my_model = emc2.simulator.subcolumn.set_convective_sub_col_frac(my_model, 'cl', N_columns=N_columns)
    my_model = emc2.simulator.subcolumn.set_convective_sub_col_frac(my_model, 'ci', N_columns=N_columns)
    my_model = emc2.simulator.subcolumn.set_stratiform_sub_col_frac(
        my_model, use_rad_logic=use_rad_logic, parallel=False, seed=seed)
    my_model = emc2.simulator.subcolumn.set_precip_sub_col_frac(
        my_model, is_conv=False, use_rad_logic=use_rad_logic, parallel=False, seed=seed)
    my_model = emc2.simulator.subcolumn.set_precip_sub_col_frac(
        my_model, is_conv=True, use_rad_logic=use_rad_logic, parallel=False, seed=seed)
    for hyd_type in ("cl", "ci"):
        my_model = emc2.simulator.subcolumn.set_q_n(
            my_model, hyd_type, is_conv=False, qc_flag=(qc_flag and hyd_type == "cl"), use_rad_logic=use_rad_logic,
            parallel=False, seed=seed)
    n_time, n_height = my_model.ds["z"].shape
    for name, value in (("WP2", w_var), ("WP3", w_third), ("WPRCP", ql_w_flux)):  # on the height interfaces
        my_model.ds[name] = xr.DataArray(np.full((n_time, n_height + 1), value), dims=("time", "ilev"))
    my_model.ds["WLARGE"] = xr.DataArray(np.full((n_time, n_height), w_mean), dims=("time", "height"))
    return my_model


def _hydrometeor_mask(my_model):
    mask = np.zeros(my_model.ds["z"].shape, dtype=bool)
    for hyd_type in my_model.hyd_types:
        name = "strat_frac_subcolumns_%s" % hyd_type
        if name in my_model.ds.variables.keys():
            mask |= my_model.ds[name].values.any(axis=0)
    return mask


def test_set_sub_col_w_sgs():
    my_model = _model_for_w_sampling()
    q_before = my_model.ds["strat_q_subcolumns_cl"].values.copy()
    my_model = emc2.simulator.subcolumn.set_sub_col_w(my_model, clubb_kws=CLUBB_KWS, method="rank", seed=1,
                                                      parallel=False)
    ds = my_model.ds
    w = ds["strat_w_subcolumns"]
    assert w.dims == ds["strat_q_subcolumns_cl"].dims and w.dtype == np.float32
    flag = ds["strat_w_flag"].values
    assert flag.dtype == np.int8
    sampled = flag >= 0
    expected = _hydrometeor_mask(my_model)
    assert expected.any() and not expected.all()
    np.testing.assert_array_equal(sampled, expected)  # w is sampled only where there are hydrometeors
    np.testing.assert_array_equal(np.isfinite(w.values).all(axis=0), sampled)  # NaN elsewhere
    assert not np.isnan(w.values[:, sampled]).any()
    # where the mean constraint closed, the mean of w over the subcolumns is the large-scale w
    mean_closed = sampled & ((flag & 1) == 0)
    assert mean_closed.sum() > 0.9 * sampled.sum()
    np.testing.assert_allclose(w.values.mean(axis=0)[mean_closed], 0.1, rtol=0.1)
    np.testing.assert_allclose(ds["strat_w_mean_rel_error"].values[mean_closed], 0.0, atol=0.1)
    assert np.all(np.isnan(ds["strat_w_mean_rel_error"].values[~sampled]))
    assert np.isfinite(ds["strat_w_ks"].values[sampled]).all() and np.median(ds["strat_w_ks"].values[sampled]) < 1.2
    np.testing.assert_array_equal(ds["strat_q_subcolumns_cl"].values, q_before)  # ql is never modified
    assert w.attrs["w_mode"] == "sgs" and w.attrs["w sampling method"] == "rank"
    assert w.attrs["ql_w_flux_constraint"] == "zero"  # use_rad_logic=True (the default)
    assert ds.attrs["subcolumn_w_mode"] == "sgs"


def test_set_sub_col_w_reproducible_with_seed():
    my_model = _model_for_w_sampling(N_columns=16)
    kws = dict(clubb_kws=CLUBB_KWS, method="retry", parallel=False)
    w1 = emc2.simulator.subcolumn.set_sub_col_w(my_model, seed=3, **kws).ds["strat_w_subcolumns"].values.copy()
    w2 = emc2.simulator.subcolumn.set_sub_col_w(my_model, seed=3, **kws).ds["strat_w_subcolumns"].values.copy()
    w3 = emc2.simulator.subcolumn.set_sub_col_w(my_model, seed=4, **kws).ds["strat_w_subcolumns"].values.copy()
    np.testing.assert_array_equal(w1, w2)
    assert not np.array_equal(w1[~np.isnan(w1)], w3[~np.isnan(w3)])


def test_set_sub_col_w_method_auto_and_sample_all_voxels():
    my_model = _model_for_w_sampling(N_columns=16)
    my_model = emc2.simulator.subcolumn.set_sub_col_w(my_model, clubb_kws=CLUBB_KWS, rank_min_N_subcol=50, seed=0,
                                                      parallel=False)
    assert my_model.ds["strat_w_subcolumns"].attrs["w sampling method"] == "retry"  # 16 < 50 subcolumns
    my_model = emc2.simulator.subcolumn.set_sub_col_w(my_model, clubb_kws=CLUBB_KWS, rank_min_N_subcol=10, seed=0,
                                                      sample_all_voxels=True, parallel=False)
    attrs = my_model.ds["strat_w_subcolumns"].attrs
    assert attrs["w sampling method"] == "rank" and attrs["sample_all_voxels"] == 1
    assert np.isfinite(my_model.ds["strat_w_subcolumns"].values).all()
    assert (my_model.ds["strat_w_flag"].values >= 0).all()


def test_set_sub_col_w_clubb_flux_constraint_with_variable_ql():
    my_model = _model_for_w_sampling(N_columns=200, use_rad_logic=False, qc_flag=True)
    ql = my_model.ds["strat_q_subcolumns_cl"].values
    assert ql.std(axis=0).max() > 0  # ql varies among the subcolumns (gamma distributed)
    my_model = emc2.simulator.subcolumn.set_sub_col_w(my_model, clubb_kws=CLUBB_KWS, use_rad_logic=False, seed=2,
                                                      parallel=False)
    ds = my_model.ds
    assert ds["strat_w_subcolumns"].attrs["ql_w_flux_constraint"] == "clubb"
    assert np.allclose(ds["w_ql_flux"].values, 0.02)  # the CLUBB flux field was calculated
    w = ds["strat_w_subcolumns"].values.astype(float)
    flag = ds["strat_w_flag"].values
    has_ql = (ql > 0).any(axis=0) & (flag >= 0)
    assert has_ql.sum() > 10
    flux = np.array([np.mean(w[:, 0, k] * ql[:, 0, k]) - np.mean(w[:, 0, k]) * np.mean(ql[:, 0, k])
                     for k in np.flatnonzero(has_ql[0])])
    flux_error = ds["strat_w_ql_w_flux_rel_error"].values[has_ql]
    assert np.isfinite(flux_error).all()
    closed = ((flag[has_ql] & 2) == 0)
    assert closed.mean() > 0.8
    np.testing.assert_allclose(flux[closed], 0.02, rtol=0.11)  # the target is the CLUBB flux
    np.testing.assert_allclose(flux_error[closed], (flux[closed] - 0.02) / 0.02, atol=2e-3)
    # voxels without ql (ice only) have no flux constraint
    no_ql = (~(ql > 0).any(axis=0)) & (flag >= 0)
    assert no_ql.any() and np.isnan(ds["strat_w_ql_w_flux_rel_error"].values[no_ql]).all()


def test_set_sub_col_w_zero_flux_target_means_the_mean_of_w_in_the_ql_subcolumns_is_the_large_scale_w():
    # With use_rad_logic=True, ql is the same in all the subcolumns that have ql (a cloud fraction of 0.5 here), and the
    # target flux is 0. Then, the flux = f * ql * (mean of w in the ql subcolumns - mean of w in all the subcolumns),
    # where f is the fraction of the subcolumns that have ql. So a zero flux means that the mean of w in the ql
    # subcolumns equals the large-scale w (0.1 m/s here), NOT that it is 0. The tolerance is relative to
    # std(ql) * std(w) = ql * sqrt(f * (1 - f)) * std(w), so the mean of w in the ql subcolumns can differ from the
    # large-scale w by up to tolerance * sqrt((1 - f) / f) * std(w).
    N_columns, w_mean, w_std, tolerance = 64, 0.1, 0.5, 0.1  # w_std = sqrt(w_var of the model)
    my_model = _model_for_w_sampling(N_columns=N_columns, use_rad_logic=True, cl_fraction=0.5, w_mean=w_mean)
    ql = my_model.ds["strat_q_subcolumns_cl"].values
    my_model = emc2.simulator.subcolumn.set_sub_col_w(my_model, clubb_kws=CLUBB_KWS, use_rad_logic=True,
                                                      tolerance=tolerance, seed=1, parallel=False)
    assert my_model.ds["strat_w_subcolumns"].attrs["ql_w_flux_constraint"] == "zero"
    w = my_model.ds["strat_w_subcolumns"].values.astype(float)
    flag = my_model.ds["strat_w_flag"].values
    has_ql = ql > 0
    n_ql_subcolumns = has_ql.sum(axis=0)
    voxels = np.argwhere((n_ql_subcolumns == N_columns // 2) & (flag >= 0))  # (time, height) of the liquid voxels
    assert len(voxels) > 20
    f = 0.5
    closed = []
    for t, k in voxels:
        ql_k = ql[:, t, k][has_ql[:, t, k]]
        assert np.allclose(ql_k, ql_k[0])  # uniform ql among the ql subcolumns
        gap = w[has_ql[:, t, k], t, k].mean() - w[:, t, k].mean()  # mean of w in the ql subcolumns - grid-box mean
        if flag[t, k] & 2 == 0:  # the flux constraint closed
            closed.append(gap)
            assert abs(gap) <= tolerance * np.sqrt((1 - f) / f) * w_std * 1.05  # (the std of the samples is approximate)
            assert w[has_ql[:, t, k], t, k].mean() == pytest.approx(w_mean, abs=0.07)  # equals the large-scale w
    assert len(closed) > 0.8 * len(voxels)
    assert np.mean(np.abs(closed)) < 0.05 * w_std * 2  # and typically much closer than the limit


W_OUTPUTS = ("strat_w_subcolumns", "strat_w_flag", "strat_w_mean_rel_error", "strat_w_ql_w_flux_rel_error",
             "strat_w_ks")


def _multi_time_model_for_w_sampling(n_time=3, N_columns=16):
    """The w sampling test model repeated in time, with a different large-scale w at each time."""
    my_model = _model_for_w_sampling(N_columns=N_columns)
    my_model.ds = xr.concat([my_model.ds] * n_time, dim="time", data_vars="minimal", coords="minimal",
                            compat="override")
    my_model.ds["WLARGE"].values[:] = np.array([0.1, -0.2, 0.3, 0.0, 0.2][:n_time])[:, None]
    return my_model


@pytest.mark.parametrize("method", ["rank", "retry"])
def test_set_sub_col_w_parallel_modes_are_equivalent(method):
    my_model = _multi_time_model_for_w_sampling()
    assert my_model.ds["z"].shape[0] == 3
    kws = dict(clubb_kws=CLUBB_KWS, method=method, seed=7, rank_min_N_subcol=10)
    results = {}
    for label, par_kws in ("serial", dict(parallel=False)), ("dask", dict(parallel=True)), \
            ("processes", dict(parallel="processes")), ("processes_chunk", dict(parallel="processes", chunk=2)):
        out = emc2.simulator.subcolumn.set_sub_col_w(my_model, **kws, **par_kws).ds
        results[label] = {name: out[name].values.copy() for name in W_OUTPUTS}
    assert np.isfinite(results["serial"]["strat_w_subcolumns"]).any()
    # the time steps differ from each other, so a mix-up of the time steps would show
    w = results["serial"]["strat_w_subcolumns"]
    assert not np.allclose(np.nanmean(w[:, 0]), np.nanmean(w[:, 1]), atol=0.05)
    for label in ("dask", "processes", "processes_chunk"):
        for name in W_OUTPUTS:
            np.testing.assert_array_equal(results[label][name], results["serial"][name], err_msg=label + " " + name)


def _subcolumn_pipeline(parallel, seed, n_time=3, N_columns=16, **kwargs):
    """Runs the random subcolumn steps (stratiform and precipitation fractions, q) on a multi-time model."""
    my_model = emc2.core.model.TestAllStratiform()
    my_model.ds = xr.concat([my_model.ds] * n_time, dim="time", data_vars="minimal", coords="minimal",
                            compat="override")
    my_model.ds["cldsscl"] = my_model.ds["cldsscl"] * 0.5  # partial cloud fraction, so the subcolumns differ
    sub = emc2.simulator.subcolumn
    my_model = sub.set_convective_sub_col_frac(my_model, 'cl', N_columns=N_columns)
    my_model = sub.set_convective_sub_col_frac(my_model, 'ci', N_columns=N_columns)
    my_model = sub.set_stratiform_sub_col_frac(my_model, use_rad_logic=False, parallel=parallel, seed=seed, **kwargs)
    for is_conv in (False, True):
        my_model = sub.set_precip_sub_col_frac(my_model, is_conv=is_conv, use_rad_logic=False, parallel=parallel,
                                               seed=seed, **kwargs)
    for hyd_type in ("cl", "ci"):
        my_model = sub.set_q_n(my_model, hyd_type, is_conv=False, qc_flag=True, use_rad_logic=False,
                               parallel=parallel, seed=seed, **kwargs)
    names = [x for x in my_model.ds.variables if x.startswith(("strat_frac_subcolumns_", "strat_q_subcolumns_"))]
    return {name: my_model.ds[name].values.copy() for name in names}


def test_random_subcolumn_steps_are_equivalent_in_all_parallel_modes():
    results = {label: _subcolumn_pipeline(seed=5, **kws) for label, kws in (
        ("serial", dict(parallel=False)), ("dask", dict(parallel=True)), ("processes", dict(parallel="processes")),
        ("processes_chunk", dict(parallel="processes", chunk=2)))}
    assert len(results["serial"]) >= 6
    assert results["serial"]["strat_frac_subcolumns_cl"].any()
    for label in ("dask", "processes", "processes_chunk"):
        for name, values in results["serial"].items():
            np.testing.assert_array_equal(results[label][name], values, err_msg=label + " " + name)
    other = _subcolumn_pipeline(parallel=False, seed=6)  # a different seed gives different subcolumns
    assert any(not np.array_equal(other[name], values) for name, values in results["serial"].items())
    # the time steps are not copies of each other (independent random numbers)
    cl = results["serial"]["strat_frac_subcolumns_cl"]
    assert not (np.array_equal(cl[:, 0], cl[:, 1]) and np.array_equal(cl[:, 1], cl[:, 2]))


def test_set_sub_col_w_parallel_modes_without_seed():
    my_model = _multi_time_model_for_w_sampling(n_time=2, N_columns=8)
    for par_kws in dict(parallel=False), dict(parallel=True), dict(parallel="processes"):
        out = emc2.simulator.subcolumn.set_sub_col_w(my_model, clubb_kws=CLUBB_KWS, seed=None, **par_kws).ds
        assert (out["strat_w_flag"].values >= 0).any()
        assert np.isfinite(out["strat_w_subcolumns"].values).any()
    # seed=None is not reproducible
    w1, w2 = (emc2.simulator.subcolumn.set_sub_col_w(my_model, clubb_kws=CLUBB_KWS, seed=None, parallel=False)
              .ds["strat_w_subcolumns"].values.copy() for _ in range(2))
    assert not np.array_equal(w1[np.isfinite(w1)], w2[np.isfinite(w2)])


def test_set_q_n_relvar_convention():
    # E3SM's RELVAR is the gamma shape (inverse relative variance): the relative variance of the in-cloud ql among the
    # subcolumns is 1 / RELVAR. For a relative variance field, the shape is 1 / field.
    sub = emc2.simulator.subcolumn
    shape = 4.0

    def _median_rel_var(is_inverse, field_value):
        my_model = emc2.core.model.TestAllStratiform()
        my_model.strat_relvar_name = "RELVAR"
        my_model.strat_relvar_is_inverse = is_inverse
        my_model.ds["RELVAR"] = xr.DataArray(np.full(my_model.ds["z"].shape, field_value), dims=("time", "height"))
        my_model = sub.set_convective_sub_col_frac(my_model, 'cl', N_columns=300)
        my_model = sub.set_convective_sub_col_frac(my_model, 'ci', N_columns=300)
        my_model = sub.set_stratiform_sub_col_frac(my_model, use_rad_logic=False, parallel=False, seed=1)
        my_model = sub.set_q_n(my_model, "cl", is_conv=False, qc_flag=True, use_rad_logic=False, parallel=False,
                               seed=1)
        ql = my_model.ds["strat_q_subcolumns_cl"].values[:, 0, :]
        has_ql = ql > 0
        voxels = np.flatnonzero(has_ql.sum(axis=0) >= 100)
        assert len(voxels) > 5
        return np.median([ql[has_ql[:, k], k].var() / ql[has_ql[:, k], k].mean() ** 2 for k in voxels])

    assert _median_rel_var(True, shape) == pytest.approx(1 / shape, rel=0.3)  # the field is the shape
    assert _median_rel_var(False, 1 / shape) == pytest.approx(1 / shape, rel=0.3)  # the field is the relative variance
    assert _median_rel_var(False, shape) == pytest.approx(shape, rel=0.5)  # (the field is used as a relative variance)
    assert not emc2.core.model.TestAllStratiform().strat_relvar_is_inverse  # the default convention


def test_default_seed_is_reproducible():
    # the default seed (0) gives the same results in every run, for all the random steps
    for func in (emc2.simulator.subcolumn.set_stratiform_sub_col_frac, emc2.simulator.subcolumn.set_precip_sub_col_frac,
                 emc2.simulator.subcolumn.set_q_n, emc2.simulator.subcolumn.set_sub_col_w,
                 emc2.simulator.main.make_simulated_data):
        assert inspect.signature(func).parameters["seed"].default == 0
    first = _subcolumn_pipeline(parallel=False, seed=0)
    again = _subcolumn_pipeline(parallel=True, seed=0)
    for name, values in first.items():
        np.testing.assert_array_equal(again[name], values)
    my_model = _multi_time_model_for_w_sampling(n_time=2, N_columns=8)
    w1 = emc2.simulator.subcolumn.set_sub_col_w(my_model, clubb_kws=CLUBB_KWS, parallel=False).ds[
        "strat_w_subcolumns"].values.copy()
    w2 = emc2.simulator.subcolumn.set_sub_col_w(my_model, clubb_kws=CLUBB_KWS, parallel=True).ds[
        "strat_w_subcolumns"].values.copy()
    np.testing.assert_array_equal(w1, w2)


def test_set_sub_col_w_large_scale_mode():
    my_model = _model_for_w_sampling(N_columns=8)
    my_model.w_field = "WLARGE"  # does not need CLUBB fields or names
    my_model = emc2.simulator.subcolumn.set_sub_col_w(my_model, w_mode="large_scale")
    w = my_model.ds["strat_w_subcolumns"]
    assert w.attrs["w_mode"] == "large_scale" and my_model.ds.attrs["subcolumn_w_mode"] == "large_scale"
    np.testing.assert_allclose(w.values, 0.1, rtol=1e-6)  # the same in all the subcolumns and voxels
    assert "strat_w_flag" not in my_model.ds.variables
    # a single subcolumn (the subcolumn generator is off) uses the large-scale w as well
    single = _model_for_w_sampling(N_columns=8)
    single.ds = single.ds.isel(subcolumn=slice(0, 1))
    assert single.num_subcolumns == 1
    single.w_field = "WLARGE"
    single = emc2.simulator.subcolumn.set_sub_col_w(single, clubb_kws=CLUBB_KWS)
    assert single.ds["strat_w_subcolumns"].attrs["w_mode"] == "large_scale"
    # a model without a large-scale w field
    no_w = _model_for_w_sampling(N_columns=8)
    with pytest.raises(ValueError):
        emc2.simulator.subcolumn.set_sub_col_w(no_w, w_mode="large_scale")


def test_set_sub_col_w_invalid_input_and_invalid_clubb_fields():
    my_model = _model_for_w_sampling(N_columns=8)
    with pytest.raises(ValueError):
        emc2.simulator.subcolumn.set_sub_col_w(my_model, clubb_kws=CLUBB_KWS, w_mode="other")
    with pytest.raises(ValueError):
        emc2.simulator.subcolumn.set_sub_col_w(my_model)  # no CLUBB names
    empty = emc2.core.model.TestAllStratiform()
    with pytest.raises(KeyError):
        emc2.simulator.subcolumn.set_sub_col_w(empty, clubb_kws=CLUBB_KWS)  # no subcolumn q yet
    # a NaN CLUBB variance: the large-scale w is used and the voxel is flagged
    my_model.ds["WP2"].values[:, 500] = np.nan  # the interface between levels 499 and 500 -> levels 499 and 500
    my_model = emc2.simulator.subcolumn.set_sub_col_w(my_model, clubb_kws=CLUBB_KWS, seed=0, sample_all_voxels=True,
                                                      parallel=False)
    flag = my_model.ds["strat_w_flag"].values
    assert np.all(flag[:, 499:501] == 8)
    np.testing.assert_allclose(my_model.ds["strat_w_subcolumns"].values[:, :, 499:501], 0.1, rtol=1e-6)
