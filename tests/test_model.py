import emc2
import numpy as np
import pytest
import xarray as xr


def test_flip_vertical_dims():
    # Fields on layer centers (lev) and interfaces (ilev) must keep the same vertical order after flipping
    lev = np.arange(4, dtype=float)
    ilev = np.arange(5, dtype=float)
    model = emc2.core.model.Model()
    model.ds = xr.Dataset(
        {"T": (("time", "lev"), np.tile(lev, (2, 1))),
         "WP2": (("time", "ilev"), np.tile(ilev, (2, 1))),
         "PS": (("time",), np.array([1., 2.]))},
        coords={"lev": lev, "ilev": ilev})
    model._flip_vertical_dims(["lev", "ilev", None, "not_a_dim"])
    np.testing.assert_array_equal(model.ds["lev"].values, lev[::-1])
    np.testing.assert_array_equal(model.ds["ilev"].values, ilev[::-1])
    np.testing.assert_array_equal(model.ds["T"].values, np.tile(lev[::-1], (2, 1)))
    np.testing.assert_array_equal(model.ds["WP2"].values, np.tile(ilev[::-1], (2, 1)))
    np.testing.assert_array_equal(model.ds["PS"].values, [1., 2.])  # no vertical dim: unchanged
    # values stay attached to their coordinate
    assert np.all(model.ds["T"].sel(lev=2.0).values == 2.0)
    assert np.all(model.ds["WP2"].sel(ilev=3.0).values == 3.0)


def _synthetic_e3sm_dataset(n_time=2, n_lev=5):
    """A tiny E3SM-like dataset (top-down vertical order) with the fields required by the E3SMv1 loader."""
    lev = np.linspace(10., 990., n_lev)  # [hPa], as in the model output the levels start at the top
    ilev = np.linspace(0., 1000., n_lev + 1)
    shape = (n_time, n_lev)
    ones = np.ones(shape)
    return xr.Dataset(
        {"T": (("time", "lev"), 250. * ones), "Q": (("time", "lev"), 1e-3 * ones),
         "PS": (("time",), np.full(n_time, 1e5)), "P0": ((), 1e5),
         "hyam": (("lev",), np.linspace(0.1, 0., n_lev)), "hybm": (("lev",), np.linspace(0., 1., n_lev)),
         "NUMLIQ": (("time", "lev"), ones), "NUMICE": (("time", "lev"), ones), "NUMSNO": (("time", "lev"), ones),
         "AREL": (("time", "lev"), 10. * ones), "AREI": (("time", "lev"), 20. * ones),
         "ADSNOW": (("time", "lev"), 30. * ones),
         # CLUBB fields: the values equal the vertical coordinate, to follow the vertical order
         "WLARGE": (("time", "lev"), np.tile(lev, (n_time, 1))),
         "WP2_CLUBB": (("time", "ilev"), np.tile(ilev, (n_time, 1))),
         "WP3_CLUBB": (("time", "ilev"), np.tile(ilev, (n_time, 1))),
         "WPRCP_CLUBB": (("time", "ilev"), np.tile(ilev, (n_time, 1)))},
        coords={"lev": lev, "ilev": ilev, "time": np.arange(n_time)})


def test_e3sm_loader_clubb_kws_and_vertical_order(monkeypatch):
    monkeypatch.setattr(emc2.core.model, "read_netcdf", lambda file_path: _synthetic_e3sm_dataset())
    assert not hasattr(emc2.core.model.Model(), "clubb_kws")  # defined in the E3SMv1 family only (like p3_kws)
    for model_class in [emc2.core.model.E3SMv1, emc2.core.model.CESM2]:  # CESM2 inherits the E3SMv1 attributes
        model = model_class("dummy_file.nc")
        kws = model.clubb_kws
        assert kws["interface_dim"] == model.interface_dim == "ilev"
        for key in ["w_var_name", "w_third_name", "w_mean_name", "w_ql_flux_name"]:
            assert kws[key] in model.ds
        assert kws["w_ql_flux_conversion"] == pytest.approx(1. / 2.501e6)

        # layer centers and interfaces are both bottom-up and still paired: every layer center lies between
        # the two interfaces that bound it
        lev, ilev = model.ds["lev"].values, model.ds["ilev"].values
        assert lev[0] > lev[-1] and ilev[0] > ilev[-1]
        assert np.all((lev < ilev[:-1]) & (lev > ilev[1:]))

        # the CLUBB fields on interfaces were flipped together with their coordinate
        wp2 = model.ds[kws["w_var_name"]]
        np.testing.assert_array_equal(wp2.isel(time=0).values, ilev)
        np.testing.assert_array_equal(model.ds[kws["w_mean_name"]].isel(time=0).values, lev)


def test_model():
    model = emc2.core.model.TestModel()
    assert model.hydrometeor_classes == ["cl", "ci", "pl", "pi"]
    assert model.num_hydrometeor_classes == 4
    model.num_subcolumns = 2
    assert model.ds['subcolumn'].values[0] == 0
    assert model.ds['subcolumn'].values[1] == 1
    assert 'subcolumn' in model.ds.dims
