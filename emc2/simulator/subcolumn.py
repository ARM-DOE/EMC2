import functools
import os
from concurrent.futures import ProcessPoolExecutor
import dask.bag as db
from dask.diagnostics import ProgressBar
import numpy as np
import xarray as xr
from time import time
from tqdm.auto import tqdm

from .clubb_utils import (calc_double_gaussian_params, calc_ql_w_flux, calc_scaled_ks_statistic,
                          generate_constrained_w, generate_ranked_w)


def set_convective_sub_col_frac(model, hyd_type, N_columns=None, use_rad_logic=True,
                                q_trunc_thresh=1e-18):
    """
    Sets the hydrometeor fraction due to convection in each subcolumn.

    Parameters
    ----------
    model: :py:func: `emc2.core.Model`
        The model we are generating the subcolumns of convective fraction for.
    hyd_type: str
        The hydrometeor type to generate the fraction for.
    N_columns: int or None
        The number of subcolumns to generate. Specifying this will set the number
        of subcolumns in the model parameter when the first subcolumns are generated.
        Therefore, after those are generated this must either be
        equal to None or the number of subcolumns in the model. Setting this to None will
        use the number of subcolumns in the model parameter.
    use_rad_logic: bool
        When True using the cloud fraction utilized in a model radiative scheme. Otherwise,
        using the microphysics scheme (note that these schemes do not necessarily
        use exactly the same cloud fraction logic).
    q_trunc_thresh: float
        truncation value for q. Smaller values will be treated as 0.

    Returns
    -------
    model: :py:func: `emc2.core.Model`
        The Model object with the convective fraction in each subcolumn added.
    """
    np.seterr(divide='ignore', invalid='ignore')
    if N_columns is None and model.num_subcolumns == 0:
        N_columns = model.ds.dims['subcolumn']

    if model.num_subcolumns != N_columns and model.num_subcolumns != 0 and N_columns is not None:
        raise ValueError("The number of subcolumns has already been specified (%d) and != %d" %
                         (model.num_subcolumns, N_columns))

    if use_rad_logic:
        method_str = "Radiation logic"
    else:
        method_str = "Microphysics logic"
    my_dims = model.ds[model.conv_frac_names[hyd_type]].dims

    if model.num_subcolumns == 0:
        model.ds['subcolumn'] = xr.DataArray(np.arange(0, N_columns), dims='subcolumn')

    if N_columns == 1:
       print(f"num_subcolumns == 1 (subcolumn generator turned off); setting subcolumns frac "
              f"fields for convective {hyd_type} based on q > {q_trunc_thresh} kg/kg")
       model.ds[("conv_frac_subcolumns_" + hyd_type)] = xr.DataArray(
           np.where(model.ds[model.q_names_convective[hyd_type]].values > q_trunc_thresh, 1., 0.),
           dims=('subcolumn', my_dims[0], my_dims[1]))
    else:  # num_subcolumns > 1
        if use_rad_logic:
            data_frac = np.round(
                model.ds[model.conv_frac_names_for_rad[hyd_type]].values * model.num_subcolumns).astype(int)
            data_frac = np.where(
                model.ds[model.q_names_convective[hyd_type]].values > q_trunc_thresh, data_frac, 0)
        else:
            data_frac = np.round(
                model.ds[model.conv_frac_names[hyd_type]].values * model.num_subcolumns).astype(int)

        # In case we only have one time step
        if len(data_frac.shape) == 1:
            data_frac = data_frac[np.newaxis, :]

        # Keep the old conv prof allocation code for now, but it can be replaced with the following line:
        if False:
            conv_profs = np.zeros((model.num_subcolumns, data_frac.shape[0], data_frac.shape[1]),
                                dtype=bool)
            for i in range(1, model.num_subcolumns + 1):
                for k in range(data_frac.shape[1]):
                    mask = np.where(data_frac[:, k] == i)[0]
                    conv_profs[0:i, mask, k] = True
        conv_profs = (np.arange(1, model.num_subcolumns + 1)[:, None, None] <= data_frac[None, :, :])
        model.ds[("conv_frac_subcolumns_" + hyd_type)] = xr.DataArray(
            conv_profs, dims=('subcolumn', my_dims[0], my_dims[1]))
    model.ds[("conv_frac_subcolumns_" + hyd_type)].attrs["units"] = "0 = no, 1 = yes"
    model.ds[("conv_frac_subcolumns_" + hyd_type)].attrs["long_name"] = (
        "Is there hydrometeors of type %s in each subcolumn?" % hyd_type)
    model.ds[("conv_frac_subcolumns_" + hyd_type)].attrs["Processing method"] = method_str

    return model


def set_stratiform_sub_col_frac(model, N_columns=None, use_rad_logic=True, parallel=True, chunk=None,
                                q_trunc_thresh=1e-18, seed=None):
    """
    Sets the hydrometeor fraction due to stratiform cloud particles in each subcolumn.

    Parameters
    ----------
    model: :py:func: `emc2.core.Model`
        The model we are generating the subcolumns of stratiform fraction for.
    use_rad_logic: bool
        When True using the cloud fraction utilized in a model radiative scheme. Otherwise,
        using the microphysics scheme (note that these schemes do not necessarily
        use exactly the same cloud fraction logic).
    N_columns: int or None
        The number of subcolumns to generate. Specifying this will set the number
        of subcolumns in the model parameter when the first subcolumns are generated.
        Therefore, after those are generated this must either be
        equal to None or the number of subcolumns in the model. Setting this to None will
        use the number of subcolumns in the model parameter.
    parallel: bool or str
        If True or 'dask', use Dask bag for parallelism (supports multi-node HPC
        via a distributed Dask scheduler). If 'processes', use ProcessPoolExecutor
        (faster on single-node workstations). If False, run serially.
    chunk: int or None
        When parallel='processes', the chunksize hint for ProcessPoolExecutor.map
        (how many time steps are batched per worker). None auto-sizes to
        max(1, t_dim // cpu_count()). Ignored when parallel=True or 'dask'.
    q_trunc_thresh: float
        truncation value for q. Smaller values will be treated as 0.
    seed: int or None
        Random seed for reproducibility. None (default) gives non-reproducible results
        with fully independent draws — best for production science runs. With an integer
        seed and parallel=False, a single global seed is set before the timestep loop
        (serial-only, statistically independent timesteps). With an integer seed
        and parallel=True/'processes', each worker seeds with seed+tt
        (parallel-safe, with a weak cross-timestep correlation). See the seeding note
        above _randperm for full details.

    Returns
    -------
    model: :py:func: `emc2.core.Model`
        The Model object with the stratiform hydrometeor fraction in each subcolumn added.
    """
    t0 = time()

    if use_rad_logic:
        method_str = "Radiation logic"
    else:
        method_str = "Microphysics logic"

    if model.process_conv:
        if "conv_frac_subcolumns_cl" not in model.ds.variables.keys():
            raise KeyError("You have to generate the convective fraction in each subcolumn " +
                           "before the stratiform fraction in each subcolumn is generated.")

        if "conv_frac_subcolumns_ci" not in model.ds.variables.keys():
            raise KeyError("You have to generate the convective fraction in each subcolumn " +
                           "before the stratiform fraction in each subcolumn is generated.")
        np.seterr(divide='ignore', invalid='ignore')
        conv_profs1 = model.ds["conv_frac_subcolumns_cl"]
        conv_profs2 = model.ds["conv_frac_subcolumns_ci"]
        conv_profs = np.logical_or(conv_profs1.values, conv_profs2.values)
    else:
        if model.num_subcolumns == 0:
            model.ds['subcolumn'] = xr.DataArray(np.arange(0, N_columns), dims='subcolumn')
        conv_profs = np.zeros((N_columns, *model.ds[model.strat_frac_names["cl"]].shape),
                              dtype=bool)
    subcolumn_dims = ("subcolumn", *model.ds[model.strat_frac_names_for_rad["cl"]].dims)
    if N_columns == 1:
        print(f"num_subcolumns == 1 (subcolumn generator turned off); setting subcolumns frac "
              f"fields to 1 for startiform cl and ci based on q > {q_trunc_thresh} kg/kg")
        model.ds['strat_frac_subcolumns_cl'] = xr.DataArray(
            np.where(np.tile(model.ds[model.q_names_stratiform["cl"]],
                             (1, 1, 1)) > q_trunc_thresh, 1., 0.),
            dims=(subcolumn_dims[0], subcolumn_dims[1], subcolumn_dims[2]))
        model.ds['strat_frac_subcolumns_ci'] = xr.DataArray(
            np.where(np.tile(model.ds[model.q_names_stratiform["ci"]],
                             (1, 1, 1)) > q_trunc_thresh, 1., 0.),
            dims=(subcolumn_dims[0], subcolumn_dims[1], subcolumn_dims[2]))
    else:  # num_subcolumns > 1
        N_columns = len(model.ds["subcolumn"])
        if use_rad_logic:
            data_frac1 = model.ds[model.strat_frac_names_for_rad["cl"]]
            data_frac1 = data_frac1.where(
                model.ds[model.q_names_stratiform["cl"]] > q_trunc_thresh, 0)
            data_frac2 = model.ds[model.strat_frac_names_for_rad["ci"]]
            data_frac2 = data_frac2.where(
                model.ds[model.q_names_stratiform["ci"]] > q_trunc_thresh, 0)
        else:
            data_frac1 = model.ds[model.strat_frac_names["cl"]]
            data_frac2 = model.ds[model.strat_frac_names["ci"]]
        data_frac1 = np.round(data_frac1.values * N_columns).astype(int)
        data_frac2 = np.round(data_frac2.values * N_columns).astype(int)
        full_overcast_cl_ci = 0

        is_cloud = np.logical_or(data_frac1 > 0, data_frac2 > 0)
        is_cloud_one_above = np.roll(is_cloud, -1, axis=1)
        overlapping_cloud = np.logical_and(is_cloud, is_cloud_one_above)

        cld_2_assigns = np.stack([data_frac1, data_frac2], axis=0)
        I_min = np.argmin(cld_2_assigns, axis=0)
        I_max = np.argmax(cld_2_assigns, axis=0)

        _allocate_strat_sub_cols = functools.partial(
            _allocate_strat_sub_col,
            conv_profs=conv_profs, full_overcast_cl_ci=full_overcast_cl_ci,
            data_frac1=data_frac1, data_frac2=data_frac2, N_columns=N_columns,
            overlapping_cloud=overlapping_cloud,
            seed=seed if parallel else None)

        t_dim = data_frac1.shape[0]
        if parallel == 'processes':
            chunksize = chunk if chunk is not None else max(1, t_dim // (os.cpu_count() or 1))
            with ProcessPoolExecutor() as pool:
                my_tuple = list(tqdm(pool.map(_allocate_strat_sub_cols, range(t_dim), chunksize=chunksize),
                                     total=t_dim, desc="stratiform allocation"))
        elif parallel:
            print("stratiform allocation (Dask):")
            tt_bag = db.from_sequence(range(t_dim))
            with ProgressBar():
                my_tuple = tt_bag.map(_allocate_strat_sub_cols).compute()
        else:
            if seed is not None:
                np.random.seed(seed)
            my_tuple = list(map(_allocate_strat_sub_cols, range(t_dim)))

        full_overcast_cl_ci += np.sum([x[0] for x in my_tuple])
        strat_profs1 = np.stack([x[1] for x in my_tuple], axis=1)
        strat_profs2 = np.stack([x[2] for x in my_tuple], axis=1)

        print("Fully overcast cl & ci in %s voxels" % full_overcast_cl_ci)
        model.ds['strat_frac_subcolumns_cl'] = xr.DataArray(strat_profs1,
                                                            dims=(subcolumn_dims[0],
                                                                  subcolumn_dims[1], subcolumn_dims[2]))
        model.ds['strat_frac_subcolumns_ci'] = xr.DataArray(strat_profs2,
                                                            dims=(subcolumn_dims[0],
                                                                  subcolumn_dims[1], subcolumn_dims[2]))
    model.ds['strat_frac_subcolumns_cl'].attrs["long_name"] = (
        "Liquid cloud particles present? [stratiform]")
    model.ds['strat_frac_subcolumns_cl'].attrs["units"] = "0 = no, 1 = yes"
    model.ds['strat_frac_subcolumns_cl'].attrs["Processing method"] = method_str
    model.ds['strat_frac_subcolumns_ci'].attrs["long_name"] = (
        "Cloud ice particles present? [stratiform]")
    model.ds['strat_frac_subcolumns_ci'].attrs["units"] = "0 = no, 1 = yes"
    model.ds['strat_frac_subcolumns_ci'].attrs["Processing method"] = method_str

    print("Done! total processing time = %.2fs" % (time() - t0))

    return model


def set_precip_sub_col_frac(model, is_conv, N_columns=None, use_rad_logic=True,
                            parallel=True, chunk=None,
                            precip_types=["pl", "pi"], q_trunc_thresh=1e-18, seed=None):
    """
    Sets the hydrometeor fraction due to precipitation in each subcolumn. This
    module works for both stratiform and convective precipitation.

    Parameters
    ----------
    model: :py:func: `emc2.core.Model`
        The model we are generating the subcolumns of stratiform fraction for.
    is_conv: bool
        Set to True to generate subcolumns for convective precipitation.
        Set to False to generate subcolumns for stratiform precipitation.
    N_columns: int or None
        Use this to set the number of subcolumns in the model. This can only
        be set once. After the number of subcolumns is set, use None to make
        EMC2 automatically detect the number of subcolumns.
    use_rad_logic: bool
        When True using the cloud fraction utilized in a model radiative scheme. Otherwise,
        using the microphysics scheme (note that these schemes do not necessarily
        use exactly the same cloud fraction logic).
    parallel: bool or str
        If True or 'dask', use Dask bag for parallelism (supports multi-node HPC
        via a distributed Dask scheduler). If 'processes', use ProcessPoolExecutor
        (faster on single-node workstations). If False, run serially.
    chunk: int or None
        When parallel='processes', the chunksize hint for ProcessPoolExecutor.map
        (how many time steps are batched per worker). None auto-sizes to
        max(1, t_dim // cpu_count()). Ignored when parallel=True or 'dask'.
    ice_hyd_type: str
        The ice hydrometeor type to include in the subcolumn distribution for precipitation
    q_trunc_thresh: float
        truncation value for q. Smaller values will be treated as 0.
    seed: int or None
        Random seed for reproducibility. None (default) gives non-reproducible results
        with fully independent draws — best for production science runs. With an integer
        seed and parallel=False, a single global seed is set before the timestep loop
        (serial-only, statistically independent timesteps). With an integer seed
        and parallel=True/'processes', each worker seeds with seed+tt
        (parallel-safe, with a weak cross-timestep correlation). See the seeding note
        above _randperm for full details.

    Returns
    -------
    model: :py:func: `emc2.core.Model`
        The Model object with the stratiform hydrometeor fraction in each subcolumn added.
    """
    t0 = time()

    np.seterr(divide='ignore', invalid='ignore')
    if model.num_subcolumns == 0 and N_columns is None:
        raise RuntimeError("The number of subcolumns must be specified in the model!")

    if np.logical_and(model.num_subcolumns != 0, N_columns is not None):
        raise ValueError("The number of subcolumns has already been specified (%d) and != %d" %
                         (model.num_subcolumns, N_columns))

    if N_columns is None:
        N_columns = model.num_subcolumns

    if model.num_subcolumns == 0:
        model.ds['subcolumn'] = xr.DataArray(np.arange(0, N_columns), dims='subcolumn')

    data_frac = []
    # For subcolumn coverage, lump 3 ice precip categories into one
    if is_conv:
        precip_type = 'conv'
        precip_type_full = 'convective'
        if use_rad_logic:
            method_str = "Radiation logic"
            for hyd_type in precip_types:
                data_frac.append(
                    model.ds[model.conv_frac_names_for_rad[hyd_type]])
                data_frac[-1] = data_frac[-1].where(
                    model.ds[model.q_names_convective[hyd_type]] > q_trunc_thresh, 0).values
        else:
            method_str = "Microphysics logic"
            for hyd_type in precip_types:
                data_frac.append(
                    model.ds[model.conv_frac_names[hyd_type]].values)
    else:
        precip_type = 'strat'
        precip_type_full = 'stratiform'
        if use_rad_logic:
            method_str = "Radiation logic"
            for hyd_type in precip_types:
                data_frac.append(
                    model.ds[model.strat_frac_names_for_rad[hyd_type]])
                data_frac[-1] = data_frac[-1].where(
                    model.ds[model.q_names_stratiform[hyd_type]] > q_trunc_thresh, 0).values
        else:
            method_str = "Microphysics logic"
            for hyd_type in precip_types:
                data_frac.append(
                    model.ds[model.strat_frac_names[hyd_type]].values)
    out_prof_long_name = []
    out_prof_name = []
    for hyd_type in precip_types:
        if hyd_type == "pl":
            out_prof_long_name.append(
                'Liquid precipitation present? [%s]' % hyd_type)
        else:
            out_prof_long_name.append(
                'Ice precipitation present? [%s]' % hyd_type)
        out_prof_name.append(precip_type + '_frac_subcolumns_%s' % hyd_type)
    in_prof_cloud_name_liq = precip_type + '_frac_subcolumns_cl'
    in_prof_cloud_name_ice = precip_type + '_frac_subcolumns_ci'
    subcolumn_dims = model.ds[in_prof_cloud_name_ice].dims

    if N_columns == 1:
        print(f"num_subcolumns == 1 (subcolumn generator turned off); setting subcolumns frac "
              f"fields to 1 for {precip_type} precip based on q > {q_trunc_thresh} kg/kg")
        for hyd_type in precip_types:
            if is_conv:
                q_use = np.tile(model.ds[model.q_names_convective[hyd_type]], (1, 1, 1))
            else:
                q_use = np.tile(model.ds[model.q_names_stratiform[hyd_type]], (1, 1, 1))
            model.ds[precip_type + '_frac_subcolumns_%s' % hyd_type] = xr.DataArray(
                np.where(q_use > q_trunc_thresh, 1., 0.),
                dims=(subcolumn_dims[0], subcolumn_dims[1], subcolumn_dims[2]))
    else:
        full_overcast_pl_pi = 0
        if in_prof_cloud_name_liq not in model.ds.variables.keys():
            raise KeyError("%s is not a variable in the model object. Please ensure that you have" +
                           "generated the cloud particle subcolumns before running this routine." %
                           in_prof_cloud_name_liq)

        if in_prof_cloud_name_ice not in model.ds.variables.keys():
            raise KeyError("%s is not a variable in the model object. Please ensure that you have" +
                           "generated the cloud particle subcolumns before running this routine." %
                           in_prof_cloud_name_ice)

        for i in range(len(data_frac)):
            data_frac[i] = np.round(data_frac[i] * model.num_subcolumns).astype(int)
        strat_profs = np.logical_or(model.ds[in_prof_cloud_name_ice].values,
                                    model.ds[in_prof_cloud_name_liq].values)
        is_cloud = data_frac[0] > 0
        for i in range(1, len(data_frac)):
            is_cloud = np.logical_or(is_cloud, data_frac[i] > 0)
        is_cloud_one_above = np.roll(is_cloud, -1, axis=1)
        is_cloud_one_above[:, -1] = False
        overlapping_cloud = np.logical_and(is_cloud, is_cloud_one_above)
        precip_exist = np.stack([frac > 0 for frac in data_frac])
        PF_val = np.max(np.stack(data_frac), axis=0)
        cond = [strat_profs, ~strat_profs]
        _allocate_precip_sub_cols = functools.partial(
            _allocate_precip_sub_col,
            cond=cond, N_columns=N_columns, data_frac=data_frac, PF_val=PF_val,
            precip_exist=precip_exist, full_overcast_pl_pi=full_overcast_pl_pi,
            overlapping_cloud=overlapping_cloud,
            seed=seed if parallel else None)

        t_dim = data_frac[0].shape[0]
        if parallel == 'processes':
            chunksize = chunk if chunk is not None else max(1, t_dim // (os.cpu_count() or 1))
            with ProcessPoolExecutor() as pool:
                my_tuple = list(tqdm(pool.map(_allocate_precip_sub_cols, range(t_dim), chunksize=chunksize),
                                     total=t_dim, desc="%s precip allocation" % precip_type))
        elif parallel:
            print("%s precip allocation (Dask):" % precip_type)
            tt_bag = db.from_sequence(range(t_dim))
            with ProgressBar():
                my_tuple = tt_bag.map(_allocate_precip_sub_cols).compute()
        else:
            if seed is not None:
                np.random.seed(seed)
            my_tuple = list(map(_allocate_precip_sub_cols, range(t_dim)))

        full_overcast_pl_pi += np.sum([x[0] for x in my_tuple])
        p_strat_profs = np.stack([x[1] for x in my_tuple], axis=1)
        typ_string = ""
        for typ in precip_types:
            typ_string = typ_string + " & " + typ
        typ_string = typ_string[3:]    
        print("Fully overcast %s in %s voxels" % (typ_string, full_overcast_pl_pi))

        for i in range(len(out_prof_name)):
            model.ds[out_prof_name[i]] = xr.DataArray(p_strat_profs[:, :, :, i],
                                                   dims=(
                                                   subcolumn_dims[0],
                                                   subcolumn_dims[1],
                                                   subcolumn_dims[2]))
    for i in range(len(out_prof_name)):
        model.ds[out_prof_name[i]].attrs["long_name"] = out_prof_long_name[i]
        model.ds[out_prof_name[i]].attrs["units"] = "0 = no, 1 = yes"
        model.ds[out_prof_name[i]].attrs["Processing method"] = method_str

    print("Done! total processing time = %.2fs" % (time() - t0))

    return model


def set_q_n(model, hyd_type, is_conv=True, qc_flag=False, inv_rel_var=None, use_rad_logic=True,
            parallel=True, chunk=None, q_trunc_thresh=1e-18, seed=None):
    """

    This function distributes the mixing ratio and number concentration into the subcolumns.
    For :math:`q_c`, the horizontal distribution follows Equation 8 of Morrison and Gettelman (2008).

    Parameters
    ----------
    model: :func:`emc2.core.Model`
        The model to calculate the mixing ratio in each subcolumn for.
    hyd_type: str
        The hydrometeor type.
    is_conv: bool
        Set to True to calculate the mixing ratio assuming convective clouds.
    qc_flag: bool
        Set to True to horizontally distribute the mixing ratio (allowing sub-grid variability)
        according to Morrison and Gettleman (2008). qc_flag is set to False in case use_rad_logic
        and/or is_conv are True (both cases do not follow the Morrison scheme).
    inv_rel_var: float
        The inverse of the relative subgrid qc PDF variance in Morrison and Gettleman (2008)
        Using the default value of 1 if the relative variance field exists in the `Model` object
        dataset. In such a case where the relative variance field exists, setting:
        `inv_rel_var = 1 / rel_var` where `rel_var` is the data field.
    use_rad_logic: bool
        When True using the cloud fraction utilized in a model radiative scheme and also implementing
        uniformly distributed qc (setting qc_flag to False) to maintain radiation scheme logic.
        Otherwise, using the microphysics scheme (note that these schemes do not necessarily
        use exactly the same cloud fraction logic).
    parallel: bool or str
        If True or 'dask', use Dask bag for parallelism (supports multi-node HPC
        via a distributed Dask scheduler). If 'processes', use ProcessPoolExecutor
        (faster on single-node workstations). If False, run serially.
    chunk: int or None
        When parallel='processes', the chunksize hint for ProcessPoolExecutor.map
        (how many time steps are batched per worker). None auto-sizes to
        max(1, t_dim // cpu_count()). Ignored when parallel=True or 'dask'.
    q_trunc_thresh: float
        truncation value for q. Smaller values will be treated as 0.
    seed: int or None
        Random seed for reproducibility. None (default) gives non-reproducible results
        with fully independent draws — best for production science runs. With an integer
        seed and parallel=False, a single global seed is set before the timestep loop
        (serial-only, statistically independent timesteps). With an integer seed
        and parallel=True/'processes', each worker seeds with seed+tt
        (parallel-safe, with a weak cross-timestep correlation). See the seeding note
        above _randperm for full details.

    Returns
    -------
    model: :func:`emc2.core.Model`
        The model with mixing ratio calculated in each subcolumn.

    References
    ----------
    Morrison, H. and A. Gettelman, 2008: A New Two-Moment Bulk Stratiform Cloud Microphysics Scheme
    in the Community Atmosphere Model, Version 3 (CAM3). Part I: Description and Numerical Tests.
    J. Climate, 21, 3642–3659, https://doi.org/10.1175/2008JCLI2105.1
    """
    np.seterr(divide='ignore', invalid='ignore')
    if model.num_subcolumns == 0:
        raise RuntimeError("The number of subcolumns must be specified in the model!")

    if inv_rel_var is None:
        inv_rel_var = 1.0

    if np.logical_or(use_rad_logic, is_conv):
        qc_flag = False

    if not is_conv:
        frac_fieldname = 'strat_frac_subcolumns_%s' % hyd_type
        if use_rad_logic:
            method_str = "Radiation logic"
            data_frac = model.ds[model.strat_frac_names_for_rad[hyd_type]].astype('float64').values
            data_frac = np.where(
                model.ds[model.q_names_stratiform[hyd_type]].values > q_trunc_thresh, data_frac, 0)
        else:
            method_str = "Microphysics logic"
            data_frac = model.ds[model.strat_frac_names[hyd_type]].astype('float64').values
        N_profs = model.ds[model.N_field[hyd_type]].astype('float64').values
        N_profs = N_profs / data_frac
        sub_data_frac = model.ds[frac_fieldname].values
        N_profs = np.tile(N_profs, (model.num_subcolumns, 1, 1))
        N_profs = np.where(sub_data_frac, N_profs, 0)
        q_array = model.ds[model.q_names_stratiform[hyd_type]].astype('float64').values
        q_name = "strat_q_subcolumns_%s" % hyd_type
        n_name = "strat_n_subcolumns_%s" % hyd_type
    else:
        frac_fieldname = 'conv_frac_subcolumns_%s' % hyd_type
        if use_rad_logic:
            method_str = "Radiation logic"
            data_frac = model.ds[model.conv_frac_names_for_rad[hyd_type]].astype('float64').values
            data_frac = np.where(
                model.ds[model.q_names_convective[hyd_type]].values > q_trunc_thresh, data_frac, 0)
        else:
            method_str = "Microphysics logic"
            data_frac = model.ds[model.conv_frac_names[hyd_type]].astype('float64').values
        sub_data_frac = model.ds[frac_fieldname]
        q_array = model.ds[model.q_names_convective[hyd_type]].astype('float64').values
        q_name = "conv_q_subcolumns_%s" % hyd_type

    if model.num_subcolumns == 1:
        print(f"num_subcolumns == 1 (subcolumn generator turned off); setting subcolumns q (and N micro logic) "
              f"fields for {hyd_type} equal to grid-cell in-cloud mean")
        model.ds[q_name] = xr.DataArray(
            np.tile(np.where(q_array > q_trunc_thresh, q_array / data_frac, 0), (1, 1, 1)),
            dims=model.ds[frac_fieldname].dims)
        if not is_conv:
            model.ds[n_name] = xr.DataArray(
                np.tile(model.ds[model.N_field[hyd_type]].astype('float64').values / data_frac, (1, 1, 1)),
                                            dims=model.ds[frac_fieldname].dims)
    else:
        if qc_flag:

            # First, set `inv_rel_var` if relative variance field is available in mode output (and relevant)
            if model.strat_relvar_name in model.ds.keys():
                print(f"Found relative variance field ({model.strat_relvar_name}) in dataset - using it!")
                inv_rel_var = 1.0 / model.ds[model.strat_relvar_name].values
            if isinstance(inv_rel_var, (float, int)):  # setting as array
                inv_rel_var = np.full(q_array.shape, inv_rel_var)

            q_ic_mean = np.where(q_array > q_trunc_thresh, q_array / data_frac, 0)
            q_ic_mean = np.where(np.isnan(q_ic_mean), 0, q_ic_mean)
            tot_hyd_in_sub = sub_data_frac.sum(axis=0)

            _distribute_cl_q_n_sub_cols = functools.partial(
                _distribute_cl_q_n,
                sub_data_frac=sub_data_frac, inv_rel_var=inv_rel_var, N_columns=model.num_subcolumns,
                tot_hyd_in_sub=tot_hyd_in_sub, q_ic_mean=q_ic_mean,
                seed=seed if parallel else None)

            t_dim = data_frac.shape[0]
            if parallel == 'processes':
                chunksize = chunk if chunk is not None else max(1, t_dim // (os.cpu_count() or 1))
                with ProcessPoolExecutor() as pool:
                    my_tuple = list(tqdm(pool.map(_distribute_cl_q_n_sub_cols, range(t_dim), chunksize=chunksize),
                                         total=t_dim, desc="q distribution"))
            elif parallel:
                print("q distribution (Dask):")
                tt_bag = db.from_sequence(range(t_dim))
                with ProgressBar():
                    my_tuple = tt_bag.map(_distribute_cl_q_n_sub_cols).compute()
            else:
                if seed is not None:
                    np.random.seed(seed)
                my_tuple = list(map(_distribute_cl_q_n_sub_cols, range(t_dim)))

            q_profs = np.stack([x for x in my_tuple], axis=1)

        else:
            q_profs = np.where(q_array > q_trunc_thresh, q_array / data_frac, 0)
            q_profs = np.tile(q_profs, (model.num_subcolumns, 1, 1))
            q_profs = np.where(sub_data_frac, q_profs, 0)
        q_profs = np.where(np.isnan(q_profs), 0, q_profs)
        model.ds[q_name] = xr.DataArray(q_profs, dims=model.ds[frac_fieldname].dims)
        if not is_conv:
            N_profs = np.where(np.isnan(N_profs), 0, N_profs)
            model.ds[n_name] = xr.DataArray(N_profs, dims=model.ds[frac_fieldname].dims)

    model.ds[q_name].attrs["long_name"] = "q in subcolumns"
    model.ds[q_name].attrs["units"] = r"$kg\ kg^{-1}$"
    model.ds[q_name].attrs["Processing method"] = method_str
    if not is_conv:
        model.ds[n_name].attrs["long_name"] = "N in subcolumns"
        model.ds[n_name].attrs["units"] = r"$cm^{-3}$"
        model.ds[n_name].attrs["Processing method"] = method_str

    return model


def set_sub_col_w(model, clubb_kws=None, w_mode="sgs", use_rad_logic=True, ql_w_flux_constraint="auto",
                  method="auto", rank_min_N_subcol=50, tolerance=1e-1, sample_all_voxels=False,
                  parallel=True, chunk=None, sampler_kws=None, seed=None):
    """
    Sets the vertical velocity (w) in each stratiform subcolumn, in the field `strat_w_subcolumns`.

    With `w_mode="sgs"` (sub-grid-scale variability, per CLUBB), w of each voxel is sampled from the double-Gaussian
    PDF that is diagnosed from the CLUBB moments of w (see `emc2.simulator.clubb_utils`), subject to two constraints:
    the mean of w over the subcolumns equals the large-scale w of the grid box, and the liquid water flux, i.e.,
    <w'ql'> (the covariance between w and ql), equals a target. The ql values (`strat_q_subcolumns_cl`) are never
    modified. The constraints can fail (e.g., the target flux is larger than the sampled ql and w can carry), which is
    reported in the flag array.

    Note: Keep in mind that the CLUBB fields are not necessarily fully consistent with the ql of the model output.

    With `w_mode="large_scale"`, the large-scale w of the grid box (`model.w_field`) is used in all the subcolumns, so
    there is no sub-grid-scale variability and no CLUBB fields are required.

    Parameters
    ----------
    model: :py:func: `emc2.core.Model`
        The model, in which the stratiform subcolumn fractions and q must already be generated.
    clubb_kws: dict or None
        CLUBB-specific names (see `emc2.simulator.clubb_utils.calc_double_gaussian_params` and `calc_ql_w_flux`).
        If None, using the `clubb_kws` attribute of the model (if defined). Only used for `w_mode="sgs"`.
    w_mode: str
        "sgs" - sampling w in the subcolumns following the CLUBB PDF (see above).
        "large_scale" - using the large-scale w, `model.w_field`, in all the subcolumns.
        If the model has a single subcolumn, "large_scale" is used.
    use_rad_logic: bool
        Should be the same as used to generate the subcolumn q. If True, ql is uniform among the subcolumns that have
        ql (the radiation scheme logic), so the liquid water flux that CLUBB reports cannot generally be reproduced
        (e.g., it is 0 in an overcast voxel). See `ql_w_flux_constraint`.
    ql_w_flux_constraint: str
        The target liquid water flux: "clubb" - the flux that CLUBB reports (`calc_ql_w_flux`), "zero" - a zero flux
        (w and ql are uncorrelated). If ql is the same in all the subcolumns that have ql (`use_rad_logic=True`), a zero
        flux is equivalent to requiring that the mean of w over the subcolumns that have ql equals the large-scale w,
        which is a much weaker constraint than the flux that CLUBB reports. "auto" uses "zero" if
        `use_rad_logic` and "clubb" otherwise.
    method: str
        The sampler: "rank" (`clubb_utils.generate_ranked_w`: w is drawn first and then paired with ql), "retry"
        (`clubb_utils.generate_constrained_w`: w of the ql subcolumns is redrawn until the flux closes), or "auto" -
        using "rank" if the number of subcolumns is at least `rank_min_N_subcol`, and "retry" otherwise.
    rank_min_N_subcol: int
        See `method`.
    tolerance: float
        Relative error tolerance of the mean and the liquid water flux constraints (see
        `emc2.simulator.clubb_utils.generate_constrained_w`).
    sample_all_voxels: bool
        If False, w is sampled only in the voxels in which there are hydrometeors in at least one subcolumn (other
        voxels are NaN). If True, w is sampled in all voxels (useful for diagnostics; slower).
    parallel: bool or str
        If True or 'dask', use Dask bag for parallelism (supports multi-node HPC via a distributed Dask scheduler).
        If 'processes', use ProcessPoolExecutor (faster on single-node workstations). If False, run serially. The
        time steps are distributed. Not used for `w_mode="large_scale"`.
    chunk: int or None
        When parallel='processes', the chunksize hint for ProcessPoolExecutor.map (how many time steps are batched per
        worker). None auto-sizes to max(1, t_dim // cpu_count()). Ignored when parallel=True or 'dask'.
    sampler_kws: dict or None
        Additional keyword arguments of the sampler (e.g., `std_num_lim`, `buffer_frac`, `max_iter`, or
        `swap_max_N_subcol` for "rank", and `n_draws_budget` for "retry").
    seed: int or None
        Random seed for reproducibility. None (default) gives non-reproducible results. Unlike in the other subcolumn
        functions, the results for a given integer seed are identical for any `parallel` setting (and `chunk`), since
        the random numbers of each voxel are derived from the seed, the time index, and the height index only.

    Returns
    -------
    model: :py:func: `emc2.core.Model`
        The Model object with the following fields added to `model.ds`:

        - `strat_w_subcolumns` [m s-1]: w in each subcolumn (float32).
        - For `w_mode="sgs"` only, per voxel: `strat_w_flag` (int8; -1 - w was not sampled; otherwise a bitmask: 1 - the
          mean constraint is not within tolerance, 2 - the flux constraint is not within tolerance, 4 - the flux target
          is infeasible, 8 - the CLUBB fields are not valid, so the large-scale w is used), `strat_w_mean_rel_error`
          and `strat_w_ql_w_flux_rel_error` (the signed relative errors), and `strat_w_ks` (the scaled
          Kolmogorov-Smirnov statistic of the samples against the target PDF.
    """
    if w_mode not in ("sgs", "large_scale"):
        raise ValueError(f"w_mode must be 'sgs' or 'large_scale'; got {w_mode!r}")
    if method not in ("auto", "rank", "retry"):
        raise ValueError(f"method must be 'auto', 'rank', or 'retry'; got {method!r}")
    if ql_w_flux_constraint not in ("auto", "clubb", "zero"):
        raise ValueError(f"ql_w_flux_constraint must be 'auto', 'clubb', or 'zero'; got {ql_w_flux_constraint!r}")
    q_name = "strat_q_subcolumns_cl"
    if q_name not in model.ds.variables.keys():
        raise KeyError("stratiform cloud water mixing ratio must be generated first!")
    if clubb_kws is None:
        clubb_kws = getattr(model, "clubb_kws", None)

    N_columns = model.num_subcolumns
    dims = model.ds[q_name].dims  # (subcolumn, time, height)
    voxel_dims = dims[1:]
    if w_mode == "sgs" and N_columns == 1:
        print("num_subcolumns == 1 (subcolumn generator turned off); using the large-scale w")
        w_mode = "large_scale"
    t0 = time()

    if w_mode == "large_scale":
        large_scale_w_name = getattr(model, "w_field", "")  # the attribute is not defined in all Model versions
        if large_scale_w_name and large_scale_w_name in model.ds.variables.keys():
            w_mean_name = large_scale_w_name
        elif clubb_kws is not None and clubb_kws.get("w_mean_name") in model.ds.variables.keys():
            w_mean_name = clubb_kws["w_mean_name"]
        else:
            raise ValueError("The large-scale w field is not available; set the model 'w_field' attribute")
        w_mean = model.ds[w_mean_name].transpose(*voxel_dims).values.astype(float)
        w_sub = np.broadcast_to(w_mean, (N_columns,) + w_mean.shape).astype(np.float32)
        model.ds = model.ds.drop_vars(
            [x for x in ("strat_w_flag", "strat_w_mean_rel_error", "strat_w_ql_w_flux_rel_error", "strat_w_ks")
             if x in model.ds.variables.keys()])
        attrs = {"w_mode": w_mode, "large-scale w field": w_mean_name}
    else:
        if clubb_kws is None:
            raise ValueError("CLUBB field names must be provided via the 'clubb_kws' input or the model attribute")
        if ql_w_flux_constraint == "auto":
            ql_w_flux_constraint = "zero" if use_rad_logic else "clubb"
        if method == "auto":
            method = "rank" if N_columns >= rank_min_N_subcol else "retry"
        model = calc_double_gaussian_params(model, clubb_kws=clubb_kws)
        params = {name: model.ds[name].transpose(*voxel_dims).values.astype(float)
                  for name in ("w_gauss_weight1", "w_gauss_mean1", "w_gauss_mean2", "w_gauss_sigma")}
        w_mean_name = clubb_kws["w_mean_name"]
        w_mean = model.ds[w_mean_name].transpose(*voxel_dims).values.astype(float)
        if ql_w_flux_constraint == "clubb":
            model = calc_ql_w_flux(model, clubb_kws=clubb_kws)
            flux_target = model.ds["w_ql_flux"].transpose(*voxel_dims).values.astype(float)
        else:
            flux_target = np.zeros_like(w_mean)

        # The voxels to process
        if sample_all_voxels:
            voxel_mask = np.ones(w_mean.shape, dtype=bool)
        else:
            voxel_mask = np.zeros(w_mean.shape, dtype=bool)
            for hyd_type in model.hyd_types:
                frac_name = "strat_frac_subcolumns_%s" % hyd_type
                if frac_name in model.ds.variables.keys():
                    voxel_mask |= model.ds[frac_name].transpose(*dims).values.any(axis=0)  # any hydrometeor-containing subcol
        print(f"Sampling w ({method} method; {ql_w_flux_constraint} flux target) in {int(voxel_mask.sum())} "
              f"of {voxel_mask.size} voxels")

        root_seed = seed if seed is not None else int(np.random.SeedSequence().entropy)  # the same for all workers
        _set_w_in_time_step = functools.partial(
            _set_sub_col_w_time_step,
            ql_sub=model.ds[q_name].values, voxel_mask=voxel_mask, params=params, w_mean=w_mean,
            flux_target=flux_target, method=method, tolerance=tolerance, root_seed=root_seed,
            sampler_kws=sampler_kws or {})

        t_dim = voxel_mask.shape[0]
        if parallel == 'processes':
            chunksize = chunk if chunk is not None else max(1, t_dim // (os.cpu_count() or 1))
            with ProcessPoolExecutor() as pool:
                my_tuple = list(tqdm(pool.map(_set_w_in_time_step, range(t_dim), chunksize=chunksize),
                                     total=t_dim, desc="w sampling"))
        elif parallel:
            print("w sampling (Dask):")
            tt_bag = db.from_sequence(range(t_dim))
            with ProgressBar():
                my_tuple = tt_bag.map(_set_w_in_time_step).compute()
        else:
            my_tuple = list(map(_set_w_in_time_step, tqdm(range(t_dim), desc="w sampling")))

        w_sub = np.stack([x[0] for x in my_tuple], axis=1)
        flag = np.stack([x[1] for x in my_tuple], axis=0)
        mean_error = np.stack([x[2] for x in my_tuple], axis=0)
        flux_error = np.stack([x[3] for x in my_tuple], axis=0)
        ks = np.stack([x[4] for x in my_tuple], axis=0)
        sampled = flag >= 0
        print(f"Done! total processing time = {time() - t0:.2f}s; both constraints closed in "
              f"{100 * np.mean(flag[sampled] == 0) if sampled.any() else np.nan:.1f}% of the sampled voxels")

        attrs = {"w_mode": w_mode, "w sampling method": method, "ql_w_flux_constraint": ql_w_flux_constraint,
                 "tolerance": tolerance, "sample_all_voxels": int(sample_all_voxels),
                 "seed": -1 if seed is None else seed}
        model.ds["strat_w_flag"] = xr.DataArray(
            flag, dims=voxel_dims,
            attrs={"long_name": "Constraint flag of the w sampling in the subcolumns [stratiform]",
                   "units": "bitmask",
                   "description": "-1: w was not sampled. Otherwise, 1: mean of w not within tolerance, 2: liquid "
                                  "water flux not within tolerance, 4: flux target infeasible, 8: invalid CLUBB "
                                  "fields so the large-scale w is used"})
        model.ds["strat_w_mean_rel_error"] = xr.DataArray(
            mean_error, dims=voxel_dims,
            attrs={"long_name": "Signed relative error of the mean of w in the subcolumns", "units": "1"})
        model.ds["strat_w_ql_w_flux_rel_error"] = xr.DataArray(
            flux_error, dims=voxel_dims,
            attrs={"long_name": "Signed relative error of the liquid water flux (w-ql covariance) in the subcolumns",
                   "units": "1"})
        model.ds["strat_w_ks"] = xr.DataArray(
            ks, dims=voxel_dims,
            attrs={"long_name": "Scaled Kolmogorov-Smirnov statistic of w in the subcolumns vs. the target PDF",
                   "units": "1",
                   "description": "sqrt(N) * D; the median is about 0.83 for independent samples"})

    model.ds["strat_w_subcolumns"] = xr.DataArray(
        w_sub, dims=dims,
        attrs={"long_name": "Vertical velocity in subcolumns [stratiform]", "units": r"$m\ s^{-1}$", **attrs})
    model.ds.attrs["subcolumn_w_mode"] = w_mode

    return model


# ---------------------------------------------------------------------------
# RANDOM SEEDING — two modes, both exposed via the `seed` parameter in the
# public functions (default None = non-reproducible, fully independent draws):
#
# seed=None  No seeding; each run produces different results.  Best for
#            production science runs where statistical independence across
#            timesteps matters.
#
# seed=int, parallel=False  (global seed, serial-only)
#            np.random.seed(seed) is set once before the timestep loop,
#            giving a single contiguous RNG stream.  Consecutive timesteps
#            are statistically independent.  Recommended for testing and
#            bit-for-bit reproducibility checks in serial mode.
#            NOT reproducible with parallel=True/'processes' because
#            Dask threads and subprocesses race on the global RNG state.
#
# seed=int, parallel=True/'processes'  (per-timestep seed)
#            np.random.seed(seed + tt) is called inside each worker so
#            every timestep always draws from the same RNG state regardless
#            of execution order.  Fully reproducible under any parallelism
#            mode; suitable for parallel testing and reproducibility checks.
#            Trade-off: the RNG restarts each timestep, introducing a weak
#            structured correlation across timesteps
#            (worth noting for ensemble studies).
#
# `set_sub_col_w` does not follow these modes: the random numbers of each voxel are derived from the seed, the time
# index, and the height index (numpy SeedSequence), so the results for an integer seed are identical for
# parallel=False, True/'dask', and 'processes'.
# ---------------------------------------------------------------------------


def _randperm(x, size=None):
    if size is None:
        size = len(x)
    return np.random.choice(x, size=int(size), replace=False).astype(int)


def _setxor(x, y):
    first_set = np.setdiff1d(x, y)
    second_set = np.setdiff1d(y, x)
    return np.concatenate([first_set, second_set])


def _allocate_strat_sub_col(tt, conv_profs,
                            full_overcast_cl_ci, data_frac1, data_frac2, N_columns, overlapping_cloud,
                            seed=None):
    if seed is not None:
        np.random.seed(seed + tt)

    strat_profs = np.zeros((2, N_columns, data_frac1.shape[1]), dtype=bool)

    for j in range(data_frac1.shape[1] - 2, -1, -1):
        cld_2_assign = np.array([data_frac1[tt, j], data_frac2[tt, j]])
        I_min = np.argmin(cld_2_assign)
        I_max = np.argmax(cld_2_assign)
        if cld_2_assign[I_max] == 0:
            continue
        if cld_2_assign[I_min] == N_columns:
            strat_profs[:, :, j] = True
            full_overcast_cl_ci += 1
            continue
        elif I_min == I_max:  # This is the case of cl_frac == ci_frac != 1
            I_max = 1
        if overlapping_cloud[tt, j]:
            overlying_locs1 = np.flatnonzero(np.logical_and(strat_profs[0, :, j + 1], ~conv_profs[:, tt, j]))
            overlying_locs2 = np.flatnonzero(np.logical_and(strat_profs[1, :, j + 1], ~conv_profs[:, tt, j]))
            overlying_locs_list = [overlying_locs1, overlying_locs2]
            overlying_num = np.array([len(overlying_locs1), len(overlying_locs2)], dtype=int)
            over_diff = abs(overlying_num[1] - overlying_num[0])
            sorted_idx = np.argsort(overlying_num)
            Iover_min = sorted_idx[0]
            Iover_max = sorted_idx[-1]
            over_unique_lo = _setxor(overlying_locs1, overlying_locs2)

            if overlying_num[Iover_min] > cld_2_assign[I_max]:
                if cld_2_assign[I_max] > 0:
                    rand_locs = _randperm(overlying_num.min(), size=cld_2_assign[I_max])
                    inds = overlying_locs_list[Iover_min][rand_locs[0:cld_2_assign[I_min]]]
                    strat_profs[I_min, inds, j] = True
                    inds = overlying_locs_list[Iover_min][rand_locs]
                    strat_profs[I_max, inds, j] = True
                cld_2_assign = np.zeros(2)
            elif overlying_num[Iover_min] > cld_2_assign[I_min]:  # overlying_num[Iover_min] <= cld_2_assign[I_max]
                if cld_2_assign[I_min] > 0: 
                    rand_locs = _randperm(overlying_num.min(), size=cld_2_assign[I_min])
                    inds = overlying_locs_list[Iover_min][rand_locs]
                    strat_profs[I_min, inds, j] = True
                    inds = overlying_locs_list[Iover_min]
                    strat_profs[I_max, inds, j] = True
                cld_2_assign[I_min] = 0
                cld_2_assign[I_max] -= overlying_num[Iover_min]

                if over_diff > cld_2_assign[I_max]:  # over_n[Iover_min] < cld_2_assign[I_max] < over_n[Iover_max]
                    rand_locs = _randperm(over_diff, size=cld_2_assign[I_max])
                    inds = over_unique_lo[rand_locs]
                    strat_profs[I_max, inds, j] = True
                    cld_2_assign[I_max] = 0.
                else:
                    strat_profs[I_max, over_unique_lo, j] = True
                    cld_2_assign[I_max] -= over_diff
            elif overlying_num[Iover_max] > cld_2_assign[I_min]:
                inds = overlying_locs_list[Iover_min]
                strat_profs[I_min, inds, j] = True
                strat_profs[I_max, inds, j] = True
                cld_2_assign -= overlying_num[Iover_min]

                if over_diff > cld_2_assign[I_max]:
                    rand_locs = _randperm(over_diff, size=cld_2_assign[I_max])
                    inds = over_unique_lo[rand_locs[0:cld_2_assign[I_min]]]
                    strat_profs[I_min, inds, j] = True
                    inds = over_unique_lo[rand_locs]
                    strat_profs[I_max, inds, j] = True
                    cld_2_assign = np.zeros(2)
                else:
                    if cld_2_assign[I_min] > 0:
                        rand_locs = _randperm(over_diff, size=cld_2_assign[I_min])
                        inds = over_unique_lo[rand_locs]
                        strat_profs[I_min, inds, j] = True
                    cld_2_assign[I_min] = 0
                    strat_profs[I_max, over_unique_lo, j] = True
                    cld_2_assign[I_max] -= over_diff
            else:
                inds = overlying_locs_list[Iover_max]
                strat_profs[I_min, inds, j] = True
                strat_profs[I_max, inds, j] = True
                cld_2_assign -= overlying_num[Iover_max]

        if cld_2_assign[I_max] > 0:
            sprof = strat_profs[I_max, :, :]
            free_locs_max = np.where(np.logical_and(~sprof[:, j], ~conv_profs[:, tt, j]))[0]
            free_num = len(free_locs_max)
            rand_locs = _randperm(free_num, size=int(cld_2_assign[I_max]))
            strat_profs[I_max, free_locs_max[rand_locs], j] = True
            if cld_2_assign[I_min] > 0.:
                strat_profs[I_min, free_locs_max[rand_locs[0:cld_2_assign[I_min]]], j] = True

    return full_overcast_cl_ci, strat_profs[0, :, :], strat_profs[1, :, :]


def _allocate_precip_sub_col(tt, cond, N_columns, data_frac, PF_val,
                             precip_exist, full_overcast_pl_pi, overlapping_cloud, seed=None):
    if seed is not None:
        np.random.seed(seed + tt)
    p_strat_profs = np.zeros(
        (N_columns, data_frac[0].shape[1], len(data_frac)), dtype=bool)

    for j in range(data_frac[0].shape[1] - 2, -1, -1):  # loop from 2nd penultimate height to sfc
        all_overlap = True
        for i in range(len(data_frac)):
            all_overlap = np.logical_and(
                all_overlap, data_frac[i][tt, j] == N_columns)
        
        if all_overlap:
            p_strat_profs[:, j, :] = True
            full_overcast_pl_pi += 1
            continue

        PF_per_val = [None] * len(data_frac)  # remaining to allocate per precip class
        for i in range(len(data_frac)):
            PF_per_val[i] = int(data_frac[i][tt, j])
        if overlapping_cloud[tt, j]:  # First allocate to overlying precip (extend vertically)
            overlying_locs = np.where(np.any(p_strat_profs[:, j + 1, :], axis=1))[0]
            overlying_num = len(overlying_locs)
            if overlying_num > PF_val[tt, j]:  # more overlying than the class w/ maximum frac
                rand_locs = _randperm(overlying_num, PF_val[tt, j])
                for i in range(len(data_frac)):
                    if precip_exist[i, tt, j]:
                        p_strat_profs[overlying_locs[rand_locs[:PF_per_val[i]]], j, i] = True
                PF_val[tt, j] = 0
            else:
                rand_locs = np.random.permutation(overlying_num)  # random before loop to ensure max overlap
                for i in range(len(data_frac)):
                    if precip_exist[i, tt, j]:
                        if overlying_num > PF_per_val[i]:  # more overlying than current precip class frac
                            p_strat_profs[overlying_locs[rand_locs[:PF_per_val[i]]], j, i] = True
                            PF_per_val[i] = 0
                        else:
                            p_strat_profs[overlying_locs, j, i] = True
                            PF_per_val[i] -= overlying_num
                PF_val[tt, j] -= overlying_num

        for ii in range(2):  # Second, allocate to cloudy subcol; then to hyd-free subcol
            if PF_val[tt, j] > 0:
                free_locs = np.where(np.logical_and(
                    ~np.any(p_strat_profs[:, j, :], axis=1), cond[ii][:, tt, j]))[0]  # True for remaining allocate
                free_num = len(free_locs)
                if free_num > 0:
                    if free_num > PF_val[tt, j]:
                        rand_locs = _randperm(free_num, PF_val[tt, j])
                        for i in range(len(data_frac)):
                            if precip_exist[i, tt, j]:
                                p_strat_profs[free_locs[rand_locs[:PF_per_val[i]]], j, i] = True
                        PF_val[tt, j] = 0
                    else:
                        rand_locs = np.random.permutation(free_num)  # random before loop to ensure max overlap
                        for i in range(len(data_frac)):
                            if precip_exist[i, tt, j]:
                                if free_num > PF_per_val[i]:  # more free locs than current precip class frac
                                    p_strat_profs[free_locs[rand_locs[:PF_per_val[i]]], j, i] = True
                                    PF_per_val[i] = 0
                                else:
                                    p_strat_profs[free_locs, j, i] = True
                                    PF_per_val[i] -= free_num
                        PF_val[tt, j] -= free_num

    return full_overcast_pl_pi, p_strat_profs


def _distribute_cl_q_n(tt, sub_data_frac, inv_rel_var, N_columns, tot_hyd_in_sub, q_ic_mean, seed=None):
    # Random draws here: np.random.permutation (via _randperm) and np.random.gamma.
    # See the seeding note above _randperm for reproducibility options.
    if seed is not None:
        np.random.seed(seed + tt)
    q_profs = np.zeros((N_columns, q_ic_mean.shape[1]), dtype=float)
    for j in range(q_ic_mean.shape[1]):
        hyd_in_sub_loc = np.where(sub_data_frac[:, tt, j])[0]
        if tot_hyd_in_sub[tt, j] == 1:
            q_profs[hyd_in_sub_loc, j] = q_ic_mean[tt, j]
        elif tot_hyd_in_sub[tt, j] > 1:
            if q_ic_mean[tt, j] == 0:
                print(f"Hydrometeors apparently in grid cell but with truncated mixing ratio values "
                      f"(t_ind={tt}; hgt_ind={j})")
                continue
            alpha = inv_rel_var[tt, j] / q_ic_mean[tt, j]
            a = inv_rel_var[tt, j]
            b = 1 / alpha
            randlocs = np.random.permutation(tot_hyd_in_sub[tt, j])
            rand_gamma_vals = np.random.gamma(a, b, tot_hyd_in_sub[tt, j])  # extra entry 2 prevent indexing issues
            valid_vals = False
            counter_4_valid = 0
            while not valid_vals:  # Finding first index w/ random value sum > cell mean --> randomize up to there
                counter_4_valid += 1
                valid_vals = (q_ic_mean[tt, j] * tot_hyd_in_sub[tt, j] -
                              rand_gamma_vals[:-counter_4_valid].sum()) > 0
            q_profs[hyd_in_sub_loc[randlocs[:-counter_4_valid]], j] = (
                rand_gamma_vals[:-counter_4_valid])
            q_profs[hyd_in_sub_loc[randlocs[-counter_4_valid:]], j] = (
                q_ic_mean[tt, j] * tot_hyd_in_sub[tt, j] -
                np.sum(rand_gamma_vals[:-counter_4_valid])) / float(counter_4_valid)

    return q_profs


def _set_sub_col_w_time_step(tt, ql_sub, voxel_mask, params, w_mean, flux_target, method, tolerance, root_seed,
                             sampler_kws):
    """
    Samples w in the subcolumns of all the voxels of one time step (see `set_sub_col_w`).

    The random numbers of a voxel depend only on `root_seed`, the time index and the height index, so the results do
    not depend on how the time steps are distributed.

    Returns
    -------
    w: ndarray (subcolumn, height) of float32 (NaN where not sampled), flag: int8 (height) (-1 where not sampled),
    mean_rel_error, ql_w_flux_rel_error, scaled KS statistic: float32 (height).
    """
    N_columns, _, N_heights = ql_sub.shape
    sampler = generate_ranked_w if method == "rank" else generate_constrained_w
    w_t = np.full((N_columns, N_heights), np.nan, dtype=np.float32)
    flag_t = np.full(N_heights, -1, dtype=np.int8)
    mean_error_t = np.full(N_heights, np.nan, dtype=np.float32)
    flux_error_t = np.full(N_heights, np.nan, dtype=np.float32)
    ks_t = np.full(N_heights, np.nan, dtype=np.float32)
    for k in np.flatnonzero(voxel_mask[tt]):
        weight1, mean1, mean2, sigma = (params[name][tt, k] for name in
                                        ("w_gauss_weight1", "w_gauss_mean1", "w_gauss_mean2", "w_gauss_sigma"))
        if not np.all(np.isfinite([weight1, mean1, mean2, sigma, w_mean[tt, k], flux_target[tt, k]])) or sigma <= 0:
            # Invalid CLUBB fields: using the large-scale w (NaN if not available)
            w_t[:, k] = w_mean[tt, k]
            flag_t[k] = 8
            continue
        ql_k = np.nan_to_num(ql_sub[:, tt, k])
        ql_locs = np.flatnonzero(ql_k > 0)
        free_locs = np.flatnonzero(~(ql_k > 0))
        w, info = sampler(ql_k[ql_locs], N_columns, w_mean[tt, k], flux_target[tt, k], mean1, sigma, mean2, sigma,
                          weight1, tolerance=tolerance, seed=np.random.SeedSequence([root_seed, tt, k]),
                          **sampler_kws)
        w_t[ql_locs, k] = w[:len(ql_locs)]  # the sampler returns w in the ql-containing subcolumns first
        w_t[free_locs, k] = w[len(ql_locs):]
        flag_t[k] = info["flag"]
        mean_error_t[k] = info["mean_rel_error"]
        flux_error_t[k] = info["ql_w_flux_rel_error"]
        ks_t[k] = calc_scaled_ks_statistic(w, mean1, sigma, mean2, sigma, weight1)
    return w_t, flag_t, mean_error_t, flux_error_t, ks_t
