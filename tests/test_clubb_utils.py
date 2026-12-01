import types

import numpy as np
import pytest
import xarray as xr

from emc2.simulator.clubb_utils import (calc_double_gaussian_params, calc_double_gaussian_params_from_moments,
                                        calc_ql_w_flux, calc_scaled_ks_statistic, generate_constrained_w,
                                        generate_double_normal_samples, generate_ranked_w,
                                        interface_field_to_levels, set_min_max_outlier)

# (mean1, std1, mean2, std2, weight1)
SCENARIOS = {
    "sc1": (1.5, 0.12, 0.03, 0.12, 0.013),  # rare, strong updraft mode
    "sc2": (0.50, 0.34, 0.37, 0.34, 0.41),  # broad, nearly symmetric
    "distant": (0.0, 0.2, 3.0, 0.2, 0.5),  # well-separated modes
}
N_COLUMNS = 100


def _moments_from_params(weight1, mean1, mean2, sigma):
    """Mean, variance and third central moment of a double Gaussian with a shared width."""
    mean = weight1 * mean1 + (1 - weight1) * mean2
    d1, d2 = mean1 - mean, mean2 - mean
    var = weight1 * (d1 ** 2 + sigma ** 2) + (1 - weight1) * (d2 ** 2 + sigma ** 2)
    third = weight1 * (d1 ** 3 + 3 * d1 * sigma ** 2) + (1 - weight1) * (d2 ** 3 + 3 * d2 * sigma ** 2)
    return mean, var, third


def _closure_flags(scenario, N_subcol, N_ql_subcol, n_columns=N_COLUMNS, **kwargs):
    params = SCENARIOS[scenario]
    _, dist_mean, _ = set_min_max_outlier(*params)
    rng = np.random.default_rng(0)
    flags = []
    for i in range(n_columns):
        ql = rng.gamma(3, 1 / 5000, N_ql_subcol)
        _, info = generate_constrained_w(ql, N_subcol, dist_mean, 0.0, *params, seed=i, **kwargs)
        flags.append(info["flag"])
    return np.array(flags)


@pytest.mark.parametrize("sigma_w_var_tilde", [0.2, 0.4, 0.7])
def test_params_reproduce_input_moments(sigma_w_var_tilde):
    # Includes the sign of eq. A18: the diagnosed mixture must reproduce the mean, variance and third moment
    w_mean = np.array([[0.1, -0.2], [0.0, 0.3]])
    w_var = np.array([[0.5, 0.2], [0.8, 0.1]])
    w_third = np.array([[0.2, -0.05], [0.3, 0.01]])
    p = calc_double_gaussian_params_from_moments(w_mean, w_var, w_third, sigma_w_var_tilde=sigma_w_var_tilde)
    mean, var, third = _moments_from_params(p["w_gauss_weight1"], p["w_gauss_mean1"], p["w_gauss_mean2"],
                                            p["w_gauss_sigma"])
    np.testing.assert_allclose(mean, w_mean, atol=1e-12)
    np.testing.assert_allclose(var, w_var, atol=1e-12)
    np.testing.assert_allclose(third, w_third, atol=1e-12)


def test_params_weight_limits_and_variance_floor():
    p = calc_double_gaussian_params_from_moments([0.0, 0.0, 0.0], [1.0, 1.0, 0.0], [50.0, -50.0, 0.0])
    assert np.all((p["w_gauss_weight1"] >= 0.01) & (p["w_gauss_weight1"] <= 0.99))
    assert np.all(np.isfinite(p["w_skewness"]))  # zero variance is floored, so no division by zero
    p = calc_double_gaussian_params_from_moments([0.0], [-1.0], [0.0])  # slightly negative variance
    assert np.all(np.isfinite(p["w_gauss_sigma"]))


def test_params_propagate_nans_and_validate_input():
    p = calc_double_gaussian_params_from_moments([np.nan, 0.0], [1.0, np.nan], [0.1, 0.1])
    assert np.all(np.isnan(p["w_gauss_mean1"]))
    with pytest.raises(ValueError):
        calc_double_gaussian_params_from_moments([0.0], [1.0], [0.0], sigma_w_var_tilde=1.0)


def test_interface_field_to_levels_averages_and_orders_dims():
    n_lev = 4
    ilev = np.arange(n_lev + 1, dtype=float)
    ds = xr.Dataset({
        "like": (("time", "lev"), np.zeros((2, n_lev))),
        "field": (("ilev", "time"), np.tile(ilev[:, None] ** 2, (1, 2)))})  # interface dim first on purpose
    model = types.SimpleNamespace(ds=ds, height_dim="lev")
    out = interface_field_to_levels(model, "field", "ilev", ds["like"])
    assert out.shape == (2, n_lev)  # dims ordered like `like`
    np.testing.assert_allclose(out[0], 0.5 * (ilev[:-1] ** 2 + ilev[1:] ** 2))
    # a field with as many levels as the height dimension (i.e., not on interfaces) is rejected
    ds_wrong = xr.Dataset({"like": (("time", "lev"), np.zeros((2, n_lev))),
                           "wrong_size": (("time", "ilev"), np.zeros((2, n_lev)))})
    with pytest.raises(ValueError):
        interface_field_to_levels(types.SimpleNamespace(ds=ds_wrong, height_dim="lev"), "wrong_size", "ilev",
                                  ds_wrong["like"])


def test_interface_field_to_levels_checks_vertical_direction():
    n_lev = 4
    lev = np.arange(n_lev, dtype=float)
    ilev = np.arange(n_lev + 1, dtype=float)
    data = {"like": (("time", "lev"), np.zeros((2, n_lev))), "field": (("time", "ilev"), np.ones((2, n_lev + 1)))}

    def average(lev_coord, ilev_coord):
        coords = {}
        if lev_coord is not None:
            coords["lev"] = lev_coord
        if ilev_coord is not None:
            coords["ilev"] = ilev_coord
        ds = xr.Dataset(data, coords=coords)
        model = types.SimpleNamespace(ds=ds, height_dim="lev")
        return interface_field_to_levels(model, "field", "ilev", ds["like"])

    np.testing.assert_allclose(average(lev, ilev), 1.0)  # same direction (increasing)
    np.testing.assert_allclose(average(lev[::-1], ilev[::-1]), 1.0)  # same direction (decreasing)
    with pytest.raises(ValueError, match="opposite"):  # the pre-flip E3SM loader state
        average(lev[::-1], ilev)
    with pytest.raises(ValueError, match="opposite"):
        average(lev, ilev[::-1])
    np.testing.assert_allclose(average(None, ilev), 1.0)  # direction cannot be determined without coords: skipped
    np.testing.assert_allclose(average(lev, None), 1.0)


def test_ql_w_flux_converts_and_averages():
    n_lev = 4
    lev, ilev = np.arange(n_lev, dtype=float), np.arange(n_lev + 1, dtype=float)
    flux = 2.5e6 * (1e-6 * ilev ** 2)  # [W m-2] on interfaces
    ds = xr.Dataset({"WLARGE": (("time", "lev"), np.zeros((2, n_lev))),
                     "WPRCP": (("time", "ilev"), np.tile(flux, (2, 1)))}, coords={"lev": lev, "ilev": ilev})
    model = types.SimpleNamespace(ds=ds, height_dim="lev")
    kws = {"w_mean_name": "WLARGE", "interface_dim": "ilev", "w_ql_flux_name": "WPRCP",
           "w_ql_flux_conversion": 1. / 2.5e6}
    model = calc_ql_w_flux(model, clubb_kws=kws)
    flux_lev = model.ds["w_ql_flux"]
    assert flux_lev.dims == ("time", "lev") and flux_lev.attrs["units"] == "m s-1 kg kg-1"
    np.testing.assert_allclose(flux_lev.isel(time=0).values, 0.5 * 1e-6 * (ilev[:-1] ** 2 + ilev[1:] ** 2))
    # the model attribute is used by default; entries that are required must exist
    model.clubb_kws = kws
    assert "w_ql_flux" in calc_ql_w_flux(model).ds
    with pytest.raises(ValueError, match="missing"):
        calc_ql_w_flux(model, clubb_kws={**kws, "w_ql_flux_name": None})
    with pytest.raises(ValueError, match="missing"):
        calc_ql_w_flux(model, clubb_kws={k: v for k, v in kws.items() if k != "w_ql_flux_conversion"})
    with pytest.raises(ValueError):
        calc_ql_w_flux(types.SimpleNamespace(ds=ds, height_dim="lev"))  # no kws input or attribute


def test_params_model_wrapper_averages_interfaces():
    n_lev = 4
    mean_lev = np.linspace(-0.1, 0.2, n_lev)
    var_int = np.linspace(0.2, 0.8, n_lev + 1)
    third_int = np.linspace(-0.1, 0.3, n_lev + 1)
    ds = xr.Dataset({
        "WLARGE": ("lev", mean_lev),
        "WP2": ("ilev", var_int),
        "WP3": ("ilev", third_int)})
    model = types.SimpleNamespace(ds=ds, height_dim="lev")
    kws = {"w_var_name": "WP2", "w_third_name": "WP3", "w_mean_name": "WLARGE", "interface_dim": "ilev"}
    model = calc_double_gaussian_params(model, clubb_kws=kws)
    expected = calc_double_gaussian_params_from_moments(mean_lev, 0.5 * (var_int[:-1] + var_int[1:]),
                                                        0.5 * (third_int[:-1] + third_int[1:]))
    for key, vals in expected.items():
        np.testing.assert_allclose(model.ds[key].values, vals)
        assert model.ds[key].dims == ("lev",)
    with pytest.raises(ValueError):
        calc_double_gaussian_params(model, clubb_kws=None)
    with pytest.raises(ValueError):  # interfaces must have one more level than the centers
        model.ds["WP2"] = ("ilev", var_int)
        model.ds = model.ds.isel(lev=slice(0, 2))
        calc_double_gaussian_params(model, clubb_kws=kws)


def test_double_normal_samples_moments_and_reproducibility():
    params = SCENARIOS["sc2"]
    s1 = generate_double_normal_samples(200000, *params, seed=1)
    s2 = generate_double_normal_samples(200000, *params, seed=1)
    np.testing.assert_array_equal(s1, s2)
    _, dist_mean, dist_std = set_min_max_outlier(*params)
    assert np.mean(s1) == pytest.approx(dist_mean, abs=0.01)
    assert np.std(s1) == pytest.approx(dist_std, abs=0.01)


def test_set_min_max_outlier():
    limits, dist_mean, dist_std = set_min_max_outlier(0.0, 1.0, 0.0, 1.0, 0.5, std_num_lim=2)
    assert dist_mean == pytest.approx(0.0) and dist_std == pytest.approx(1.0)
    np.testing.assert_allclose(limits, [-2.0, 2.0])
    limits, _, _ = set_min_max_outlier(1.5, 0.1, 0.0, 0.1, 0.01, std_num_lim=2)  # rare mode is included
    np.testing.assert_allclose(limits, [-0.2, 1.7])


@pytest.mark.parametrize("scenario", SCENARIOS)
@pytest.mark.parametrize("N_subcol, N_ql_subcol", [(100, 40), (100, 0), (100, 100), (300, 20)])
def test_constrained_w_closure(scenario, N_subcol, N_ql_subcol):
    flags = _closure_flags(scenario, N_subcol, N_ql_subcol)
    assert np.mean(flags == 0) >= 0.95
    assert np.all((flags & 4) == 0)  # the targets are feasible


def test_constrained_w_small_ql_count_with_large_N_subcol():
    # The attempt cap scales with N_ql_subcol, which keeps this (hard) case from failing most columns
    flags = _closure_flags("sc1", 1000, 20, n_columns=60)
    assert np.mean(flags == 0) >= 0.9


def test_constrained_w_ql_untouched_and_ordered():
    params = SCENARIOS["sc2"]
    _, dist_mean, _ = set_min_max_outlier(*params)
    ql = np.random.default_rng(3).gamma(3, 1 / 5000, 30)
    ql_copy = ql.copy()
    w, info = generate_constrained_w(ql, 100, dist_mean, 0.0, *params, seed=5)
    np.testing.assert_array_equal(ql, ql_copy)
    assert w.shape == (100,)
    assert info["actual_ql_w_flux"] == pytest.approx(_flux_of(w, ql, 100), abs=1e-15)
    assert info["actual_mean_w"] == pytest.approx(np.mean(w))


def test_constrained_w_reproducible_with_seed_and_generator():
    params = SCENARIOS["sc2"]
    _, dist_mean, _ = set_min_max_outlier(*params)
    ql = np.full(20, 1e-3)
    args = (ql, 100, dist_mean, 0.0, *params)
    w1, _ = generate_constrained_w(*args, seed=7)
    w2, _ = generate_constrained_w(*args, seed=7)
    w3, _ = generate_constrained_w(*args, seed=8)
    np.testing.assert_array_equal(w1, w2)
    assert not np.array_equal(w1, w3)
    rng = np.random.default_rng(7)  # a Generator is advanced directly
    w4, _ = generate_constrained_w(*args, seed=rng)
    w5, _ = generate_constrained_w(*args, seed=rng)
    assert not np.array_equal(w4, w5)


def test_constrained_w_outlier_limits_respected():
    params = SCENARIOS["sc2"]
    limits, dist_mean, _ = set_min_max_outlier(*params)
    ql = np.full(10, 1e-3)
    w, info = generate_constrained_w(ql, 200, dist_mean, 0.0, *params, seed=2)
    n_ql_outliers = np.sum((w[:10] < limits[0]) | (w[:10] > limits[1]))
    # The buffer and residual closure never push ql-free samples beyond the limits (only the free draws can lie
    # outside them, so the count is bounded by the expected tail mass)
    assert info["outliers_count"] >= n_ql_outliers
    assert info["outliers_count"] <= 0.1 * 200


def test_constrained_w_flags_infeasible_ql_target():
    params = SCENARIOS["sc2"]
    _, dist_mean, _ = set_min_max_outlier(*params)
    ql = np.full(10, 1e-3)
    # a flux that would require w beyond the outlier limits in the ql subcolumns
    w, info = generate_constrained_w(ql, 100, dist_mean, 1.0, *params, seed=0)
    assert info["flag"] & 4
    assert info["flag"] & 2
    assert info["attempts"] == 1
    assert info["ql_w_flux_rel_error"] < 0  # signed: the achieved flux is below the (unreachable) target


def test_constrained_w_flags_unmet_mean():
    params = SCENARIOS["sc2"]
    limits, _, _ = set_min_max_outlier(*params)
    ql = np.full(10, 1e-3)
    unreachable_mean = limits[1] + 1.0
    w, info = generate_constrained_w(ql, 100, unreachable_mean, 0.0, *params, seed=0)
    assert info["flag"] & 1
    assert info["mean_rel_error"] < 0


def _flux_of(w, ql, N_subcol):
    """The liquid water flux, mean(w * ql) - mean(w) * mean(ql) (Larson et al., 2002), over all the subcolumns (ql is 0
    in the subcolumns without ql)."""
    ql_all = np.zeros(N_subcol)
    ql_all[:len(ql)] = ql
    return np.mean(w * ql_all) - np.mean(w) * np.mean(ql_all)


def _flux_targets(params, N_subcol, ql, seed):
    """A grid-box mean and a liquid water flux that are consistent with a reference draw of w (so they are
    achievable)."""
    w_ref = generate_double_normal_samples(N_subcol, *params, seed=seed)
    return np.mean(w_ref), _flux_of(w_ref, ql, N_subcol)


@pytest.mark.parametrize("scenario", ["sc1", "sc2"])
def test_constrained_w_flux_target_closure_and_consistency(scenario):
    params = SCENARIOS[scenario]
    N_subcol, N_ql_subcol = 100, 40
    flags = []
    for i in range(60):
        ql = np.random.default_rng(i).gamma(3, 1 / 5000, N_ql_subcol)
        target_mean, target_flux = _flux_targets(params, N_subcol, ql, seed=1000 + i)
        w, info = generate_constrained_w(ql, N_subcol, target_mean, target_flux, *params, seed=i)
        # the reported values are consistent with the returned samples, whether or not the constraints closed
        assert info["actual_ql_w_flux"] == pytest.approx(_flux_of(w, ql, N_subcol), rel=1e-6, abs=1e-15)
        assert info["ql_w_flux_rel_error"] == pytest.approx(
            (info["actual_ql_w_flux"] - target_flux) / abs(target_flux), rel=1e-6)
        if info["flag"] == 0:
            assert abs(info["ql_w_flux_rel_error"]) < 0.1 and abs(info["mean_rel_error"]) < 0.1
        flags.append(info["flag"])
        np.testing.assert_array_equal(ql, np.random.default_rng(i).gamma(3, 1 / 5000, N_ql_subcol))  # untouched
    flags = np.array(flags)
    assert np.mean(flags == 0) >= 0.8
    assert np.all((flags & 4) == 0)  # achievable targets are feasible


def test_constrained_w_flux_target_uniform_ql():
    # With a uniform ql in the N_ql subcolumns, flux = (N_ql * ql / N_subcol) * (mean of w in the ql subcolumns -
    # grid-box mean of w)
    params = SCENARIOS["sc2"]
    _, dist_mean, _ = set_min_max_outlier(*params)
    N_subcol, N_ql_subcol, ql_value, mean_gap = 100, 30, 1e-4, 0.06
    ql = np.full(N_ql_subcol, ql_value)
    target_flux = N_ql_subcol * ql_value / N_subcol * mean_gap
    w, info = generate_constrained_w(ql, N_subcol, dist_mean, target_flux, *params, seed=0)
    assert info["flag"] == 0
    assert np.mean(w[:N_ql_subcol]) - dist_mean == pytest.approx(mean_gap, rel=0.1)


def test_constrained_w_flux_is_the_w_ql_covariance():
    # The flux is the covariance of w and ql over the subcolumns (Larson et al., 2002), i.e., sum(w' * ql') / N_subcol,
    # which does not depend on any offset added to w
    params = SCENARIOS["sc2"]
    N_subcol, N_ql_subcol = 200, 80
    ql = np.random.default_rng(6).gamma(3, 1 / 5000, N_ql_subcol)
    target_mean, target_flux = _flux_targets(params, N_subcol, ql, seed=11)
    w, info = generate_constrained_w(ql, N_subcol, target_mean, target_flux, *params, seed=2)
    assert info["flag"] & 1 == 0  # the ql-free subcolumns close the mean constraint (the identity needs it)
    assert np.mean(w) == pytest.approx(target_mean, rel=1e-9)
    ql_all = np.concatenate([ql, np.zeros(N_subcol - N_ql_subcol)])
    covariance = np.mean((w - np.mean(w)) * (ql_all - np.mean(ql_all)))
    assert covariance == pytest.approx(info["actual_ql_w_flux"], rel=1e-6)
    assert np.mean((w + 0.7 - np.mean(w + 0.7)) * (ql_all - np.mean(ql_all))) == pytest.approx(covariance, rel=1e-9)


def test_constrained_w_flux_uses_the_achieved_mean_and_overcast_flux_is_zero():
    # With a uniform ql in all the subcolumns, ql' = 0 so the flux is 0, however the mean of w deviates from its target.
    # The flux must be calculated with the achieved mean of w (not the target), otherwise the mean error would leak
    # into the flux.
    params = SCENARIOS["sc2"]
    N_subcol = 100
    ql = np.full(N_subcol, 1e-4)
    target_mean = 0.1  # far from the distribution mean (0.44), so the mean constraint is not met
    w, info = generate_constrained_w(ql, N_subcol, target_mean, 2e-6, *params, seed=3)
    assert info["flag"] & 1  # the mean constraint is not met (there are no ql-free subcolumns to absorb it)
    assert abs(np.mean(w) - target_mean) > 0.1
    assert info["actual_ql_w_flux"] == pytest.approx(0.0, abs=1e-18)
    assert info["flag"] & 2  # the (nonzero) flux target is unreachable
    assert info["ql_w_flux_rel_error"] == pytest.approx(-1.0)


def test_constrained_w_without_ql_has_no_ql_constraint():
    params = SCENARIOS["sc2"]
    _, dist_mean, _ = set_min_max_outlier(*params)
    # without ql values there is no flux constraint: the target is ignored and the mean constraint still closes
    w, info = generate_constrained_w(np.zeros(0), 100, dist_mean, 1.0, *params, seed=0)
    assert info["flag"] == 0 and np.mean(w) == pytest.approx(dist_mean, rel=0.1)
    assert np.isnan(info["ql_w_flux_rel_error"]) and np.isnan(info["ql_w_flux_norm_error"])
    assert info["actual_ql_w_flux"] == 0


def test_constrained_w_flux_error_diagnostics():
    params = SCENARIOS["sc2"]
    _, dist_mean, dist_std = set_min_max_outlier(*params)
    N_subcol = 100
    ql = np.random.default_rng(4).gamma(3, 1 / 5000, 40)
    w, info = generate_constrained_w(ql, N_subcol, dist_mean, 5e-6, *params, seed=1)
    ql_std = np.sqrt(np.sum(ql ** 2) / N_subcol - (np.sum(ql) / N_subcol) ** 2)
    assert info["ql_w_flux_norm_error"] == pytest.approx((info["actual_ql_w_flux"] - 5e-6) / (ql_std * dist_std))
    # for a zero target, the relative error is normalized by the largest possible flux magnitude (not absolute)
    w, info0 = generate_constrained_w(ql, N_subcol, dist_mean, 0.0, *params, seed=1)
    assert info0["ql_w_flux_rel_error"] == pytest.approx(info0["ql_w_flux_norm_error"])


def test_constrained_w_zero_mean_target_error_is_normalized():
    params = SCENARIOS["sc2"]
    _, dist_mean, dist_std = set_min_max_outlier(*params)
    shifted = (params[0] - dist_mean, params[1], params[2] - dist_mean, params[3], params[4])  # zero-mean w'
    ql = np.full(10, 1e-3)
    w, info = generate_constrained_w(ql, 100, 0.0, 0.0, *shifted, seed=1)
    assert info["mean_rel_error"] == pytest.approx(np.mean(w) / dist_std)


def test_constrained_w_explicit_limits_override():
    params = SCENARIOS["sc2"]
    ql = np.full(10, 1e-3)
    w_default, _ = generate_constrained_w(ql, 100, 0.4, 0.0, *params, seed=4)
    w_range, _ = generate_constrained_w(ql, 100, 0.4, 0.0, *params, seed=4,
                                        max_outlier_mag_or_range=set_min_max_outlier(*params)[0])
    w_mag, _ = generate_constrained_w(ql, 100, 0.4, 0.0, *params, seed=4, max_outlier_mag_or_range=5.0)
    np.testing.assert_array_equal(w_default, w_range)
    assert w_mag.shape == w_default.shape


def test_scaled_ks_statistic_matches_scipy_and_the_kolmogorov_median():
    from scipy.stats import kstest, norm
    params = SCENARIOS["sc2"]
    mean1, std1, mean2, std2, weight1 = params
    w = generate_double_normal_samples(500, *params, seed=1)
    cdf = lambda x: weight1 * norm.cdf(x, mean1, std1) + (1 - weight1) * norm.cdf(x, mean2, std2)
    assert calc_scaled_ks_statistic(w, *params) == pytest.approx(np.sqrt(500) * kstest(w, cdf).statistic, rel=1e-9)
    # The median for independent samples is about 0.83, whatever the number of samples (the Kolmogorov distribution)
    for n_samples in (50, 400):
        values = [calc_scaled_ks_statistic(generate_double_normal_samples(n_samples, *params, seed=i), *params)
                  for i in range(300)]
        assert np.median(values) == pytest.approx(0.83, abs=0.08)
    # Samples of a different distribution are far from the target
    assert calc_scaled_ks_statistic(w + 0.5, *params) > 3


def _ranked_case(N_subcol, N_ql_subcol, i, params=SCENARIOS["sc2"]):
    ql = np.random.default_rng(i).gamma(3, 1 / 5000, N_ql_subcol)
    target_mean, target_flux = _flux_targets(params, N_subcol, ql, seed=1000 + i)
    return ql, target_mean, target_flux


@pytest.mark.parametrize("N_subcol, N_ql_subcol, min_closed", [(20, 8, 0.9), (100, 40, 0.95), (1000, 400, 0.95)])
def test_ranked_w_flux_closure_and_consistency(N_subcol, N_ql_subcol, min_closed):
    params = SCENARIOS["sc2"]
    flags = []
    for i in range(60):
        ql, target_mean, target_flux = _ranked_case(N_subcol, N_ql_subcol, i)
        w, info = generate_ranked_w(ql, N_subcol, target_mean, target_flux, *params, seed=i)
        assert w.shape == (N_subcol,)
        # the reported values are consistent with the returned samples, whether or not the constraints closed
        assert info["actual_mean_w"] == pytest.approx(np.mean(w), rel=1e-9)
        assert info["actual_ql_w_flux"] == pytest.approx(_flux_of(w, ql, N_subcol), rel=1e-6, abs=1e-15)
        assert info["ql_w_flux_rel_error"] == pytest.approx(
            (info["actual_ql_w_flux"] - target_flux) / abs(target_flux), rel=1e-6)
        if info["flag"] == 0:
            assert abs(info["ql_w_flux_rel_error"]) < 0.1 and abs(info["mean_rel_error"]) < 0.1
        flags.append(info["flag"])
    flags = np.array(flags)
    assert np.mean(flags == 0) >= min_closed
    assert np.all((flags & 4) == 0)  # achievable targets are feasible


def test_ranked_w_only_changes_the_pairing_of_w_and_ql():
    # The set of w values (and hence the mean and the distribution) is the same for any flux target
    params = SCENARIOS["sc2"]
    N_subcol, N_ql_subcol = 200, 60
    ql, target_mean, target_flux = _ranked_case(N_subcol, N_ql_subcol, 3)
    ql_copy = ql.copy()
    w_ref, _ = generate_ranked_w(ql, N_subcol, target_mean, 0.0, *params, seed=5)
    fluxes = []
    for scale in (-1.0, 0.5, 1.0):
        w, info = generate_ranked_w(ql, N_subcol, target_mean, scale * target_flux, *params, seed=5)
        np.testing.assert_array_equal(np.sort(w), np.sort(w_ref))
        fluxes.append(info["actual_ql_w_flux"])
    assert fluxes[0] < fluxes[1] < fluxes[2]
    np.testing.assert_array_equal(ql, ql_copy)  # ql is never modified
    # the mean is closed by the ql-free subcolumns
    assert np.mean(w_ref) == pytest.approx(target_mean, rel=1e-6)


def test_ranked_w_distribution_fidelity():
    # The w values are the double-Gaussian draws (with the mean pinned), so the KS statistic is not inflated
    params = SCENARIOS["sc2"]
    values = []
    for i in range(30):
        ql, target_mean, target_flux = _ranked_case(1000, 400, i)
        w, _ = generate_ranked_w(ql, 1000, target_mean, target_flux, *params, seed=i)
        values.append(calc_scaled_ks_statistic(w, *params))
    assert np.median(values) < 1.0


def test_ranked_w_flags_infeasible_flux_target():
    params = SCENARIOS["sc2"]
    N_subcol, N_ql_subcol = 100, 40
    ql, target_mean, _ = _ranked_case(N_subcol, N_ql_subcol, 7)
    ql_all = np.concatenate([ql, np.zeros(N_subcol - N_ql_subcol)])
    _, _, dist_std = set_min_max_outlier(*params)
    bound = np.std(ql_all) * dist_std  # the largest possible flux magnitude
    for sign in (1.0, -1.0):
        w, info = generate_ranked_w(ql, N_subcol, target_mean, sign * 5 * bound, *params, seed=0)
        assert info["flag"] & 4 and info["flag"] & 2
        assert info["rho"] == sign
        assert sign * info["actual_ql_w_flux"] > 0.3 * bound  # the closest end of the range is used
        # Cauchy-Schwarz: |flux| <= std(ql) * std(w) of the samples (the sample std of w differs from the distribution's)
        assert abs(info["actual_ql_w_flux"]) <= np.std(ql_all) * np.std(w) * (1 + 1e-9)
        assert info["ql_w_flux_norm_error"] == pytest.approx((info["actual_ql_w_flux"] - sign * 5 * bound) / bound)


def test_ranked_w_identical_ql_has_zero_flux():
    # With identical ql in all the subcolumns ql' = 0, so the flux is 0 whatever the pairing
    params = SCENARIOS["sc2"]
    N_subcol = 100
    ql = np.full(N_subcol, 1e-4)
    w, info = generate_ranked_w(ql, N_subcol, 0.4, 0.0, *params, seed=1)
    assert info["actual_ql_w_flux"] == pytest.approx(0.0, abs=1e-18)
    assert info["flag"] & 2 == 0 and info["flag"] & 4 == 0
    w, info = generate_ranked_w(ql, N_subcol, 0.4, 2e-6, *params, seed=1)
    assert info["flag"] & 2 and info["flag"] & 4  # a nonzero target is unreachable
    assert info["ql_w_flux_rel_error"] == pytest.approx(-1.0)


def test_ranked_w_without_ql_has_no_ql_constraint():
    params = SCENARIOS["sc2"]
    w, info = generate_ranked_w(np.zeros(0), 100, 0.4, 1e-6, *params, seed=0)
    assert info["flag"] == 0
    assert np.isnan(info["ql_w_flux_rel_error"]) and np.isnan(info["ql_w_flux_norm_error"])
    assert np.mean(w) == pytest.approx(0.4, rel=1e-6)


def test_ranked_w_swap_refinement_helps_small_N_subcol_and_keeps_the_w_values():
    params = SCENARIOS["sc2"]
    N_subcol, N_ql_subcol = 20, 8
    closed = {0: 0, 500: 0}
    for i in range(60):
        ql, target_mean, target_flux = _ranked_case(N_subcol, N_ql_subcol, i)
        w_plain, info_plain = generate_ranked_w(ql, N_subcol, target_mean, target_flux, *params, seed=i,
                                                swap_max_N_subcol=0)
        w_swap, info_swap = generate_ranked_w(ql, N_subcol, target_mean, target_flux, *params, seed=i)
        closed[0] += info_plain["flag"] == 0
        closed[500] += info_swap["flag"] == 0
        np.testing.assert_array_equal(np.sort(w_plain), np.sort(w_swap))  # swaps only exchange w values
        assert info_plain["n_swaps"] == 0
        assert abs(info_swap["ql_w_flux_rel_error"]) <= abs(info_plain["ql_w_flux_rel_error"]) + 1e-12
        assert info_swap["actual_ql_w_flux"] == pytest.approx(_flux_of(w_swap, ql, N_subcol), rel=1e-6, abs=1e-15)
    assert closed[500] > closed[0] + 10  # about 0.68 vs 0.98 of the cases
    # The refinement is skipped above `swap_max_N_subcol`
    ql, target_mean, target_flux = _ranked_case(N_subcol, N_ql_subcol, 0)
    _, info = generate_ranked_w(ql, N_subcol, target_mean, target_flux, *params, seed=0, swap_max_N_subcol=10)
    assert info["n_swaps"] == 0


def test_ranked_w_reproducible_with_seed():
    params = SCENARIOS["sc1"]
    ql, target_mean, target_flux = _ranked_case(100, 40, 2, params)
    w1, _ = generate_ranked_w(ql, 100, target_mean, target_flux, *params, seed=3)
    w2, _ = generate_ranked_w(ql, 100, target_mean, target_flux, *params, seed=3)
    w3, _ = generate_ranked_w(ql, 100, target_mean, target_flux, *params, seed=4)
    np.testing.assert_array_equal(w1, w2)
    assert not np.array_equal(w1, w3)
