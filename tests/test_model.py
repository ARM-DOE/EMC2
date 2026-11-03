import emc2
import numpy as np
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


def test_model():
    model = emc2.core.model.TestModel()
    assert model.hydrometeor_classes == ["cl", "ci", "pl", "pi"]
    assert model.num_hydrometeor_classes == 4
    model.num_subcolumns = 2
    assert model.ds['subcolumn'].values[0] == 0
    assert model.ds['subcolumn'].values[1] == 1
    assert 'subcolumn' in model.ds.dims
