import types

import numpy as np
import pytest
import xarray as xr

from emc2.simulator.clubb_utils import (calc_double_gaussian_params, calc_double_gaussian_params_from_moments,
                                        calc_ql_w_flux, generate_constrained_w, generate_double_normal_samples,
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
        _, info = generate_constrained_w(ql, N_subcol, dist_mean, np.sum(ql) * dist_mean, *params, seed=i,
                                         **kwargs)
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
    w, info = generate_constrained_w(ql, 100, dist_mean, np.sum(ql) * dist_mean, *params, seed=5)
    np.testing.assert_array_equal(ql, ql_copy)
    assert w.shape == (100,)
    assert info["actual_weighted_sum"] == pytest.approx(np.sum(ql * w[:30]))
    assert info["actual_mean_w"] == pytest.approx(np.mean(w))


def test_constrained_w_reproducible_with_seed_and_generator():
    params = SCENARIOS["sc2"]
    _, dist_mean, _ = set_min_max_outlier(*params)
    ql = np.full(20, 1e-3)
    args = (ql, 100, dist_mean, np.sum(ql) * dist_mean, *params)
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
    w, info = generate_constrained_w(ql, 200, dist_mean, np.sum(ql) * dist_mean, *params, seed=2)
    n_ql_outliers = np.sum((w[:10] < limits[0]) | (w[:10] > limits[1]))
    # The buffer and residual closure never push ql-free samples beyond the limits (only the free draws can lie
    # outside them, so the count is bounded by the expected tail mass)
    assert info["outliers_count"] >= n_ql_outliers
    assert info["outliers_count"] <= 0.1 * 200


def test_constrained_w_flags_infeasible_ql_target():
    params = SCENARIOS["sc2"]
    limits, _, _ = set_min_max_outlier(*params)
    ql = np.full(10, 1e-3)
    w, info = generate_constrained_w(ql, 100, 0.4, np.sum(ql) * (limits[1] + 1.0), *params, seed=0)
    assert info["flag"] & 4
    assert info["flag"] & 2
    assert info["attempts"] == 1
    assert info["weighted_sum_rel_error"] < 0  # signed: the achieved sum is below the (unreachable) target


def test_constrained_w_flags_unmet_mean():
    params = SCENARIOS["sc2"]
    limits, _, _ = set_min_max_outlier(*params)
    ql = np.full(10, 1e-3)
    unreachable_mean = limits[1] + 1.0
    w, info = generate_constrained_w(ql, 100, unreachable_mean, 0.0, *params, seed=0)
    assert info["flag"] & 1
    assert info["mean_rel_error"] < 0


def test_constrained_w_explicit_limits_override():
    params = SCENARIOS["sc2"]
    ql = np.full(10, 1e-3)
    w_default, _ = generate_constrained_w(ql, 100, 0.4, 0.4 * np.sum(ql), *params, seed=4)
    w_range, _ = generate_constrained_w(ql, 100, 0.4, 0.4 * np.sum(ql), *params, seed=4,
                                        max_outlier_mag_or_range=set_min_max_outlier(*params)[0])
    w_mag, _ = generate_constrained_w(ql, 100, 0.4, 0.4 * np.sum(ql), *params, seed=4,
                                      max_outlier_mag_or_range=5.0)
    np.testing.assert_array_equal(w_default, w_range)
    assert w_mag.shape == w_default.shape
