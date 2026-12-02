"""
Shared test configuration.

The test models have a single time step (or a few), so spinning up a Dask scheduler (about 2 s per call) dominates
the run time of the tests. The `serial_by_default` fixture makes the simulator functions below default to
`parallel=False` during the tests. Tests that exercise the parallel code paths pass `parallel` explicitly (which is not
affected), or use the `parallel_default` marker to keep the library defaults.
"""
import copy
import functools
import inspect

import pytest

import emc2

_FUNCTIONS = (
    emc2.simulator.subcolumn.set_stratiform_sub_col_frac,
    emc2.simulator.subcolumn.set_precip_sub_col_frac,
    emc2.simulator.subcolumn.set_q_n,
    emc2.simulator.subcolumn.set_sub_col_w,
    emc2.simulator.radar_moments.calc_radar_moments,
    emc2.simulator.lidar_moments.calc_lidar_moments,
)


def pytest_configure(config):
    config.addinivalue_line("markers", "parallel_default: keep the library default of `parallel` in this test")


@pytest.fixture(autouse=True)
def serial_by_default(request, monkeypatch):
    if request.node.get_closest_marker("parallel_default"):
        return
    for func in _FUNCTIONS:
        params = [p for p in inspect.signature(func).parameters.values()
                  if p.kind is inspect.Parameter.POSITIONAL_OR_KEYWORD]
        n_required = sum(p.default is inspect.Parameter.empty for p in params)
        index = [p.name for p in params].index("parallel") - n_required
        defaults = list(func.__defaults__)
        defaults[index] = False
        monkeypatch.setattr(func, "__defaults__", tuple(defaults))

    # `make_simulated_data` takes `parallel` from its keyword arguments (default True)
    original = emc2.simulator.main.make_simulated_data

    @functools.wraps(original)
    def make_simulated_data_serial(*args, **kwargs):
        kwargs.setdefault("parallel", False)
        return original(*args, **kwargs)

    monkeypatch.setattr(emc2.simulator.main, "make_simulated_data", make_simulated_data_serial)


@pytest.fixture(scope="session")
def _simulated_e3sm_20_subcolumns():
    """The E3SMv1 test model with 20 simulated lidar (HSRL) and radar (KAZR) subcolumns, calculated once per session
    (the statistics and plotting tests all start from this same model)."""
    KAZR = emc2.core.instruments.KAZR('nsa')
    HSRL = emc2.core.instruments.HSRL()
    my_e3sm = emc2.core.model.E3SMv1(emc2.test_files.TEST_E3SM_FILE, all_appended_in_lat=True, appended_str=True)
    N_sub = 20
    my_e3sm = emc2.simulator.main.make_simulated_data(
        my_e3sm, HSRL, N_sub, do_classify=False, convert_zeros_to_nan=True, skip_subcol_gen=False, parallel=False)
    my_e3sm = emc2.simulator.main.make_simulated_data(
        my_e3sm, KAZR, N_sub, do_classify=False, convert_zeros_to_nan=True, unstack_dims=True, finalize_fields=True,
        use_rad_logic=True, parallel=False)
    return my_e3sm


@pytest.fixture
def simulated_e3sm(_simulated_e3sm_20_subcolumns):
    """A private copy of the model above, so that tests can modify it freely."""
    return copy.deepcopy(_simulated_e3sm_20_subcolumns)
