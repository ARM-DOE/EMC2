"""
Utilities for sampling vertical velocity (w) from the double-Gaussian PDF diagnosed
from CLUBB moments.

References
----------
Larson, V. E., Golaz, J.-C., and Cotton, W. R. (2002): Small-scale and mesoscale variability
in cloudy boundary layers: Joint probability density functions. J. Atmos. Sci., 59, 3519-3539.
"""
import numpy as np
import xarray as xr
from scipy.special import ndtr


def calc_double_gaussian_params_from_moments(w_mean, w_var, w_third, sigma_w_var_tilde=0.4, a_min=0.01, a_max=0.99,
                                             w_var_floor=1e-8):
    """
    Diagnoses the double-Gaussian parameters of w from its first three moments, assuming equal
    normalized widths for both Gaussians (Larson et al., 2002, Appendix A).

    Parameters
    ----------
    w_mean: array_like
        Mean of w [m s-1].
    w_var: array_like
        <w'^2>, the variance of w [m2 s-2], at the same locations as `w_mean`.
    w_third: array_like
        <w'^3>, the third moment of w [m3 s-3], at the same locations as `w_mean`.
    sigma_w_var_tilde: float
        Normalized variance of each Gaussian (0 < value < 1), i.e., width^2 / variance of w.
    a_min: float
        Minimum allowed weight of Gaussian #1 (p. 3537 in Larson et al., 2002).
    a_max: float
        Maximum allowed weight of Gaussian #1 (p. 3537 in Larson et al., 2002).
    w_var_floor: float
        Lower bound for the variance of w [m2 s-2]. Prevents division by zero (or NaNs due to a
        slightly negative variance) in the skewness.

    Returns
    -------
    params: dict of ndarrays
        Arrays shaped as the inputs: 'w_gauss_weight1' (weight of Gaussian #1; the weight of Gaussian #2 is
        1 - weight1), 'w_gauss_mean1' and 'w_gauss_mean2' [m s-1], 'w_gauss_sigma' (width shared by both
        Gaussians) [m s-1], and 'w_skewness'.
    """
    if not 0.0 < sigma_w_var_tilde < 1.0:
        raise ValueError(f"sigma_w_var_tilde must be in (0, 1); got {sigma_w_var_tilde}")
    w_mean = np.asarray(w_mean, dtype=float)
    w_var = np.maximum(np.asarray(w_var, dtype=float), w_var_floor)  # NaNs are propagated
    w_third = np.asarray(w_third, dtype=float)
    SK_w = w_third / w_var ** (3.0 / 2.0)
    a = 0.5 * (1 - SK_w * (1 / (4 * (1 - sigma_w_var_tilde) ** 3.0 + SK_w ** 2.0)) ** 0.5)
    a = np.clip(a, a_min, a_max)  # p. 3537 in Larson et al. (2002)
    w1 = (((1 - a) / a) ** 0.5 * (1 - sigma_w_var_tilde) ** 0.5 *
          w_var ** 0.5 + w_mean)  # eq. A17 in Larson et al. (2002)
    w2 = (-(a / (1 - a)) ** 0.5 * (1 - sigma_w_var_tilde) ** 0.5 *
          w_var ** 0.5 + w_mean)  # eq. A18 in Larson et al. (2002)
    sigma_w = np.sqrt(sigma_w_var_tilde) * w_var ** 0.5  # Gaussian width
    return {
        "w_gauss_weight1": a,
        "w_gauss_mean1": w1,
        "w_gauss_mean2": w2,
        "w_gauss_sigma": sigma_w,
        "w_skewness": SK_w}


def _coord_direction(ds, dim):
    """
    Returns the direction of the coordinate of dimension `dim`: 1 (increasing), -1 (decreasing), or None if it
    cannot be determined (no numeric coordinate, fewer than 2 elements, or equal end points).
    """
    if dim not in ds.coords:
        return None
    values = ds[dim].values
    if values.size < 2 or not np.issubdtype(values.dtype, np.number) or values[-1] == values[0]:
        return None
    return 1 if values[-1] > values[0] else -1


def interface_field_to_levels(model, field_name, interface_dim, like):
    """
    Averages a field defined on height interfaces onto height (center) levels. Each level gets the mean of
    the interface values just below and above it.

    Parameters
    ----------
    model: :py:func: `emc2.core.Model`
        The model object, the dataset of which holds the fields.
    field_name: str
        Name of the field on the height interfaces.
    interface_dim: str
        Name of the height-interface dimension.
    like: xarray.DataArray
        A field on height levels, which determines the dimension order (and size of the height dimension) of
        the output.

    Returns
    -------
    values: ndarray
        The field on height levels, with the dimension order of `like`.
    """
    da = model.ds[field_name]
    if da.sizes[interface_dim] != like.sizes[model.height_dim] + 1:
        raise ValueError(f"'{field_name}' must have one more level along '{interface_dim}' than "
                         f"'{like.name}' along '{model.height_dim}'")
    interface_direction = _coord_direction(model.ds, interface_dim)
    height_direction = _coord_direction(model.ds, model.height_dim)
    if interface_direction is not None and height_direction is not None and interface_direction != height_direction:
        raise ValueError(f"The coordinates of '{interface_dim}' and '{model.height_dim}' are ordered in opposite "
                         f"vertical directions, so averaging '{field_name}' onto '{model.height_dim}' would pair "
                         f"the wrong levels. Flip one of them first (see `Model._flip_vertical_dims`).")
    da = da.transpose(*[interface_dim if d == model.height_dim else d for d in like.dims])
    axis = da.get_axis_num(interface_dim)
    return 0.5 * (np.take(da.values, range(0, da.shape[axis] - 1), axis=axis) +
                  np.take(da.values, range(1, da.shape[axis]), axis=axis))


def calc_double_gaussian_params(model, clubb_kws=None, sigma_w_var_tilde=0.4, a_min=0.01, a_max=0.99,
                                w_var_floor=1e-8):
    """
    Diagnoses the double-Gaussian parameters of w from its first three moments, assuming equal
    normalized widths for both Gaussians (Larson et al., 2002, Appendix A). The variance and third
    moment, which are defined on height interfaces, are averaged onto height (center) levels.

    Parameters
    ----------
    model: :py:func: `emc2.core.Model`
        The model with the CLUBB moment fields.
    clubb_kws: dict or None
        CLUBB-specific names. Keys:

        - 'w_var_name': <w'^2> field name (on height interfaces) [m2 s-2].
        - 'w_third_name': <w'^3> field name (on height interfaces) [m3 s-3].
        - 'w_mean_name': mean w field name (on height levels) [m s-1].
        - 'interface_dim': name of the height-interface dimension.

        If None, using the `clubb_kws` attribute of the model (if defined).
    sigma_w_var_tilde: float
        Normalized variance of each Gaussian (0 < value < 1), i.e., width^2 / variance of w.
    a_min: float
        Minimum allowed weight of Gaussian #1 (p. 3537 in Larson et al., 2002).
    a_max: float
        Maximum allowed weight of Gaussian #1 (p. 3537 in Larson et al., 2002).
    w_var_floor: float
        Lower bound for the variance of w [m2 s-2]. Prevents division by zero (or NaNs due to a
        slightly negative variance) in the skewness.

    Returns
    -------
    model: :py:func: `emc2.core.Model`
        The Model object with the following fields added to `model.ds`: 'w_gauss_weight1' (weight of
        Gaussian #1; the weight of Gaussian #2 is 1 - weight1), 'w_gauss_mean1' and 'w_gauss_mean2'
        [m s-1], 'w_gauss_sigma' (width shared by both Gaussians) [m s-1], and 'w_skewness'.
    """
    if clubb_kws is None:
        clubb_kws = getattr(model, "clubb_kws", None)
    if clubb_kws is None:
        raise ValueError("CLUBB field names must be provided via the 'clubb_kws' input or the model attribute")

    interface_dim = clubb_kws["interface_dim"]
    w_mean = model.ds[clubb_kws["w_mean_name"]]
    moments = {key: interface_field_to_levels(model, clubb_kws[key], interface_dim, w_mean)
               for key in ("w_var_name", "w_third_name")}

    out = calc_double_gaussian_params_from_moments(w_mean.values, moments["w_var_name"], moments["w_third_name"],
                                                   sigma_w_var_tilde, a_min, a_max, w_var_floor)
    for key, vals in out.items():
        model.ds[key] = xr.DataArray(vals, dims=w_mean.dims, coords=w_mean.coords)
    return model


def calc_ql_w_flux(model, clubb_kws=None):
    """
    Calculates the turbulent flux of in-cloud liquid water, <w'ql'> (the covariance between w and the cloud liquid
    water mixing ratio, kinematic form), on height (center) levels. The model field, which is defined on height
    interfaces, is converted to <w'ql'> and averaged onto height levels.
    Parameters
    ----------
    model: :py:func: `emc2.core.Model`
        The model with the liquid water flux field.
    clubb_kws: dict or None
        CLUBB-specific names. Keys used here:

        - 'w_mean_name': mean w field name (on height levels), which sets the output dimensions.
        - 'interface_dim': name of the height-interface dimension.
        - 'w_ql_flux_name': name of the liquid water flux field (on height interfaces).
        - 'w_ql_flux_conversion': factor that converts the field to <w'ql'> [m s-1 kg kg-1].

        If None, using the `clubb_kws` attribute of the model (if defined).

    Returns
    -------
    model: :py:func: `emc2.core.Model`
        The Model object with the field 'w_ql_flux' [m s-1 kg kg-1] added to `model.ds`.
    """
    if clubb_kws is None:
        clubb_kws = getattr(model, "clubb_kws", None)
    if clubb_kws is None:
        raise ValueError("CLUBB field names must be provided via the 'clubb_kws' input or the model attribute")
    missing = [key for key in ("w_ql_flux_name", "w_ql_flux_conversion") if clubb_kws.get(key) is None]
    if missing:
        raise ValueError(f"The liquid water flux cannot be calculated; missing 'clubb_kws' entries: {missing}")

    w_mean = model.ds[clubb_kws["w_mean_name"]]
    flux = (interface_field_to_levels(model, clubb_kws["w_ql_flux_name"], clubb_kws["interface_dim"], w_mean) *
            clubb_kws["w_ql_flux_conversion"])
    model.ds["w_ql_flux"] = xr.DataArray(
        flux, dims=w_mean.dims, coords=w_mean.coords,
        attrs={"long_name": "Turbulent flux of in-cloud liquid water (covariance of w and ql)",
               "units": "m s-1 kg kg-1",
               "source_field": clubb_kws["w_ql_flux_name"]})
    return model


def generate_double_normal_samples(n_samples, mean1=0, std1=1, mean2=0, std2=1, weight1=0.5, seed=None):
    """
    Generates samples from a double (mixture) normal distribution. Each sample is drawn from the
    first normal distribution with probability `weight1`, and otherwise from the second one.

    Parameters
    ----------
    n_samples: int
        Number of samples to generate.
    mean1: float
        Mean of the first normal distribution.
    std1: float
        Standard deviation of the first normal distribution.
    mean2: float
        Mean of the second normal distribution.
    std2: float
        Standard deviation of the second normal distribution.
    weight1: float
        Weight of the first normal distribution (between 0 and 1). The weight of the second
        distribution is 1 - `weight1`.
    seed: int, numpy.random.Generator, or None
        Random seed for reproducibility. If a `Generator` is input, it is used (and advanced) directly,
        which allows sharing a single random stream across multiple calls.

    Returns
    -------
    samples: ndarray of shape (n_samples,)
        Samples from the double normal distribution.
    """
    rng = np.random.default_rng(seed)
    mixture_indicators = rng.binomial(1, weight1, n_samples)  # 1 - first distribution, 0 - second distribution
    samples1 = rng.normal(mean1, std1, n_samples)
    samples2 = rng.normal(mean2, std2, n_samples)
    samples = mixture_indicators * samples1 + (1 - mixture_indicators) * samples2
    return samples


def _parse_outlier_range(max_outlier_mag_or_range):
    """
    Parses the outlier constraint into minimum and maximum bounds.

    Parameters
    ----------
    max_outlier_mag_or_range: float, or 2-element list or tuple
        If a float, a symmetric magnitude constraint around zero, i.e., [-magnitude, +magnitude].
        If a 2-element list or tuple, an explicit [min, max] range.

    Returns
    -------
    outlier_min, outlier_max: float
        Minimum and maximum allowed values.
    """
    if isinstance(max_outlier_mag_or_range, (list, tuple)) and len(max_outlier_mag_or_range) == 2:
        outlier_min, outlier_max = max_outlier_mag_or_range
        return float(outlier_min), float(outlier_max)
    else:
        magnitude = float(max_outlier_mag_or_range)
        return -magnitude, magnitude


def set_min_max_outlier(mean1, std1, mean2, std2, weight1, std_num_lim=None, use_resolved_dist=False):
    """
    Calculates the allowed range (outlier limits) of a double normal distribution, along with the
    mean and standard deviation of the whole distribution.

    Parameters
    ----------
    mean1: float
        Mean of the first normal distribution.
    std1: float
        Standard deviation of the first normal distribution.
    mean2: float
        Mean of the second normal distribution.
    std2: float
        Standard deviation of the second normal distribution.
    weight1: float
        Weight of the first normal distribution (between 0 and 1).
    std_num_lim: float or None
        Number of standard deviations from the mean allowed as the outlier limit. If None, using 4.
    use_resolved_dist: bool
        If True, the limits are `std_num_lim` standard deviations of the whole distribution from its mean.
        If False, the limits are `std_num_lim` standard deviations from the means of the individual
        distributions, i.e., the lowest and highest of the two ranges are used. This is useful given
        extreme weight conditions, in which the limits of the whole distribution would overlook the mode
        with the smaller weight.

    Returns
    -------
    min_max_outlier: list
        The [min, max] outlier limits.
    dist_mean: float
        Mean of the whole distribution.
    dist_std: float
        Standard deviation of the whole distribution.
    """
    weight2 = 1 - weight1
    dist_mean = mean1 * weight1 + mean2 * weight2
    dist_std = np.sqrt(weight1 * (std1 ** 2.0 + (mean1 - dist_mean) ** 2) +
                       weight2 * (std2 ** 2.0 + (mean2 - dist_mean) ** 2))
    if std_num_lim is None:
        std_num_lim = 4
    if use_resolved_dist:
        min_max_outlier = [dist_mean - std_num_lim * dist_std, dist_mean + std_num_lim * dist_std]
    else:
        min_max_outlier = [np.minimum(mean1 - std_num_lim * std1, mean2 - std_num_lim * std2),
                           np.maximum(mean1 + std_num_lim * std1, mean2 + std_num_lim * std2)]
    return min_max_outlier, dist_mean, dist_std


def _calc_rel_error(actual, target):
    """
    Calculates the signed relative error (actual - target) / |target|. If the target is zero, the
    (absolute) difference is returned.
    """
    diff = actual - target
    return diff / abs(target) if target != 0 else diff


def _close_sum_residual(w, required_sum, outlier_min, outlier_max, rng):
    """
    Closes the residual between the sum of `w` and `required_sum`. The minimal number of randomly selected samples
    that have headroom (in the direction of the residual) toward the outlier limit are shifted, each in proportion
    to its headroom. Thus, samples are not pushed beyond the outlier limits. If the total headroom is smaller than
    the residual, all headroom is used and the remaining residual is left as is.

    Parameters
    ----------
    w: ndarray
        The samples (modified in place).
    required_sum: float
        The sum that `w` should have.
    outlier_min: float
        Minimum allowed value.
    outlier_max: float
        Maximum allowed value.
    rng: numpy.random.Generator
        Random number generator, used to select the samples.

    Returns
    -------
    w: ndarray
        The adjusted samples.
    """
    residual = required_sum - np.sum(w)
    if residual == 0:
        return w
    headroom = np.maximum((outlier_max - w) if residual > 0 else (w - outlier_min), 0.0)
    order = rng.permutation(len(w))
    n_used = min(int(np.searchsorted(np.cumsum(headroom[order]), abs(residual))) + 1, len(w))
    used = order[:n_used]
    total_headroom = np.sum(headroom[used])
    if total_headroom > 0:
        w[used] += np.sign(residual) * min(abs(residual) / total_headroom, 1.0) * headroom[used]
    return w


def _generate_samples_with_target_mean(n_samples, target_mean, mean1, std1, mean2, std2, weight1,
                                       outlier_min, outlier_max, rng, buffer_size):
    """
    Generates samples with a mean of `target_mean`. All samples are drawn from the double normal distribution.
    The buffer samples are then shifted (by a constant, so their shape is preserved) to the mean that they require
    for the mean constraint to hold. Any residual (e.g., due to clipping the buffer to the outlier limits) is
    closed by `_close_sum_residual`.
    """
    buffer_size = int(min(max(buffer_size, 1), n_samples))
    w_free = generate_double_normal_samples(n_samples - buffer_size, mean1, std1, mean2, std2, weight1, seed=rng)
    required_buffer_mean = (n_samples * target_mean - np.sum(w_free)) / buffer_size
    w_buffer = generate_double_normal_samples(buffer_size, mean1, std1, mean2, std2, weight1, seed=rng)
    w_buffer += required_buffer_mean - np.mean(w_buffer)  # shifting to the required mean
    w_samples = np.concatenate([w_free, np.clip(w_buffer, outlier_min, outlier_max)])
    return _close_sum_residual(w_samples, n_samples * target_mean, outlier_min, outlier_max, rng)


def generate_constrained_w(ql, N_subcol, target_mean_w, target_ql_w_flux, mean1=0, std1=1, mean2=0, std2=1,
                           weight1=0.5, max_outlier_mag_or_range=None, std_num_lim=None, tolerance=1e-1,
                           n_draws_budget=10000, buffer_frac=0.05, seed=None):
    """
    Generates `N_subcol` samples of the vertical velocity w (the absolute vertical motion in each subcolumn) from a
    double normal distribution, subject to two constraints:

    1. The mean of the samples equals `target_mean_w`, the grid-box mean of w (e.g., WLARGE).
    2. The liquid water flux, <w'ql'>, equals `target_ql_w_flux`. Following Larson et al. (2002), it is
       mean(w * ql) - mean(w) * mean(ql), i.e., sum(w' * ql') / N_subcol, where the primes denote deviations from
       the means over all subcolumns (the grid-box means), and ql is 0 in the subcolumns that do not have ql. A zero
       flux means that w and ql are uncorrelated.

    The ql values are treated as ground truth and are never modified. The ql constraint is resolved first:
    the `N_ql_subcol` samples that correspond to ql are drawn from the distribution, and the draw is repeated (up
    to a maximum number of attempts, which depends on `N_ql_subcol` and `n_draws_budget`) until the liquid water
    flux is within `tolerance` and the mean required from the remaining samples is feasible (i.e., within the outlier
    limits). The mean constraint is then resolved with the remaining `N_subcol - N_ql_subcol` samples (ql-free
    subcolumns), all of which but a buffer follow the distribution. The size of the buffer depends on `N_subcol`
    only, and any residual that the
    buffer cannot absorb is closed by shifting the minimal number of samples that have headroom to the outlier
    limit (so the mean constraint closes whenever the outlier limits allow it).

    Parameters
    ----------
    ql: array_like
        The `N_ql_subcol` (0 <= N_ql_subcol <= N_subcol) positive ql values (e.g., of subcolumns with non-zero ql).
    N_subcol: int
        Total number of w samples to generate (i.e., number of subcolumns).
    target_mean_w: float
        Target mean of all `N_subcol` samples, i.e., the grid-box mean of w (e.g., WLARGE) [m s-1].
    target_ql_w_flux: float
        Target liquid water flux, mean(w * ql) - mean(w) * mean(ql) [m s-1 kg kg-1] (see above). If there are no ql
        values, there is no ql constraint and the input is ignored.
    mean1: float
        Mean of the first normal distribution.
    std1: float
        Standard deviation of the first normal distribution.
    mean2: float
        Mean of the second normal distribution.
    std2: float
        Standard deviation of the second normal distribution.
    weight1: float
        Weight of the first normal distribution (between 0 and 1).
    max_outlier_mag_or_range: None, float, or 2-element list or tuple
        If None, the limits are calculated from the distribution parameters using `set_min_max_outlier` (with
        `std_num_lim`). If a float, the maximum allowed magnitude of w. If a 2-element list or tuple, the allowed
        [min, max] range of w. Applied to the buffer samples and to the feasibility check.
    std_num_lim: float
        Number of standard deviations used to calculate the outlier limits when `max_outlier_mag_or_range` is None.
    tolerance: float
        Relative error tolerance of both constraints. For the liquid water flux, the error is relative to the
        magnitude of `target_ql_w_flux`, or, if the target is 0, normalized by std(ql) * std(w) (the largest
        possible flux magnitude). Similarly, if `target_mean_w` is 0, the error of the mean is normalized by
        std(w).
    n_draws_budget: int
        Maximum number of w samples that can be drawn for the ql constraint. The maximum number of attempts is
        `n_draws_budget / N_ql_subcol` (at least one), so that the computational cost per column is bounded.
    buffer_frac: float
        Fraction of `N_subcol` used as the number of buffer samples that are set to satisfy the mean constraint (at
        least 2, and at most the number of ql-free samples).
    seed: int, numpy.random.Generator, or None
        Random seed for reproducibility, or a `Generator` that is used (and advanced) directly.

    Returns
    -------
    w_samples: ndarray of shape (N_subcol,)
        The w samples. The first `N_ql_subcol` samples correspond to `ql`.
    constraint_info: dict
        Information on the constraint satisfaction:

        - 'flag': int bitmask (0 - both constraints are within tolerance). 1 - the mean constraint is not within
          tolerance, 2 - the liquid water flux constraint is not within tolerance, 4 - the flux target is infeasible
          given the outlier limits (in which case only a single attempt is made).
        - 'mean_rel_error': signed relative error of the mean, regardless of the tolerance (see `tolerance`).
        - 'ql_w_flux_rel_error': signed relative error of the liquid water flux (see `tolerance`), regardless of
          the tolerance. NaN if there are no ql values.
        - 'ql_w_flux_norm_error': the liquid water flux error normalized by std(ql) * std(w), which is robust to
          small flux targets. NaN under the same condition as above. It does not affect the flag.
        - 'actual_mean_w' and 'actual_ql_w_flux': the achieved values (the flux is calculated with the achieved mean
          of w, not with `target_mean_w`; the two are the same when the mean constraint closes).
        - 'attempts': number of attempts used for the ql constraint.
        - 'outliers_count': number of samples outside the outlier limits.
    """
    rng = np.random.default_rng(seed)
    ql = np.asarray(ql, dtype=float)
    N_ql_subcol = len(ql)
    n_remaining = N_subcol - N_ql_subcol
    min_max_outlier, _, dist_std = set_min_max_outlier(mean1, std1, mean2, std2, weight1, std_num_lim)
    if max_outlier_mag_or_range is None:
        max_outlier_mag_or_range = min_max_outlier
    outlier_min, outlier_max = _parse_outlier_range(max_outlier_mag_or_range)

    # The liquid water flux is mean(w * ql) - mean(w) * mean(ql) (ql is 0 in subcolumns without ql), as in Larson et al.
    # (2002). While drawing the ql subcolumns, the mean of all samples is not known yet, so `target_mean_w` is used;
    # the achieved flux is evaluated with the achieved mean (they are the same if the mean constraint closes).
    ql_mean = np.sum(ql) / N_subcol
    ql_std = np.sqrt(max(np.sum(ql ** 2) / N_subcol - ql_mean ** 2, 0.0))
    flux_scale = ql_std * dist_std  # the largest possible flux magnitude (perfect w-ql correlation)
    # The ql-weighted sum (of the ql subcolumns) that is equivalent to the flux target for a mean of `target_mean_w`
    target_weighted_sum = N_subcol * (target_ql_w_flux + ql_mean * target_mean_w)

    def _ql_w_flux(weighted_sum, mean_w):
        """The liquid water flux, given the sum of ql * w and the mean of w over all subcolumns."""
        return weighted_sum / N_subcol - ql_mean * mean_w

    def _ql_constraint_error(weighted_sum, mean_w):
        """Relative error of the liquid water flux, given the sum of ql * w and the mean of w."""
        diff = _ql_w_flux(weighted_sum, mean_w) - target_ql_w_flux
        scale = abs(target_ql_w_flux) if target_ql_w_flux != 0 else flux_scale
        return diff / scale if scale > 0 else diff

    def _mean_rel_error(mean_w):
        """Relative error of the mean; for a zero target, normalized by std(w)."""
        if target_mean_w == 0 and dist_std > 0:
            return mean_w / dist_std
        return _calc_rel_error(mean_w, target_mean_w)

    # Step 1: resolve the ql constraint (samples that correspond to ql)
    attempts = 0
    infeasible = False
    w_ql = np.zeros(0)
    if N_ql_subcol > 0:
        infeasible = not (np.sum(ql) * outlier_min <= target_weighted_sum <= np.sum(ql) * outlier_max)
        # Limiting the number of iterations
        max_attempts = 1 if infeasible else max(int(n_draws_budget / N_ql_subcol), 1)
        best_score = (True, np.inf, np.inf)
        for attempts in range(1, max_attempts + 1):
            w_candidate = generate_double_normal_samples(N_ql_subcol, mean1, std1, mean2, std2, weight1, seed=rng)
            # If there are no ql-free samples, the draw is the whole sample, so its own mean sets the flux. Otherwise,
            # the ql-free samples will make the mean of all samples `target_mean_w`.
            candidate_mean = np.mean(w_candidate) if n_remaining == 0 else target_mean_w
            ql_rel_error = _ql_constraint_error(np.sum(ql * w_candidate), candidate_mean)
            # The draw also has to leave a feasible mean for the ql-free samples (or satisfy the mean if none are left)
            if n_remaining > 0:
                # The mean that the ql-free samples need to have for the mean of all samples to be `target_mean_w`
                required_mean = (N_subcol * target_mean_w - np.sum(w_candidate)) / n_remaining
                # How far (as a fraction of the allowed range) the required mean is outside the outlier limits
                if required_mean < outlier_min:
                    mean_violation = (outlier_min - required_mean) / (outlier_max - outlier_min)
                elif required_mean > outlier_max:
                    mean_violation = (required_mean - outlier_max) / (outlier_max - outlier_min)
                else:
                    mean_violation = 0.0
                mean_ok = mean_violation == 0.0
            else:
                mean_violation = abs(_mean_rel_error(np.mean(w_candidate)))
                mean_ok = mean_violation < tolerance
            if abs(ql_rel_error) < tolerance and mean_ok:
                w_ql = w_candidate
                break
            # Otherwise, keeping the best draw. The ql constraint takes precedence over the mean constraint.
            score = (abs(ql_rel_error) >= tolerance, mean_violation, abs(ql_rel_error))
            if score < best_score:
                w_ql, best_score = w_candidate, score

    # Step 2: resolve the mean constraint (with the remaining, ql-free samples)
    if n_remaining > 0:
        required_remaining_mean = (N_subcol * target_mean_w - np.sum(w_ql)) / n_remaining
        w_remaining = _generate_samples_with_target_mean(n_remaining, required_remaining_mean, mean1, std1, mean2,
                                                         std2, weight1, outlier_min, outlier_max, rng,
                                                         buffer_size=max(2, int(round(buffer_frac * N_subcol))))
        w_samples = np.concatenate([w_ql, w_remaining])
    else:
        w_samples = w_ql

    actual_mean_w = np.mean(w_samples)
    actual_weighted_sum = np.sum(ql * w_samples[:N_ql_subcol])
    actual_ql_w_flux = _ql_w_flux(actual_weighted_sum, actual_mean_w)
    mean_rel_error = _mean_rel_error(actual_mean_w)
    if N_ql_subcol > 0:
        ql_rel_error = _ql_constraint_error(actual_weighted_sum, actual_mean_w)
        ql_w_flux_norm_error = (actual_ql_w_flux - target_ql_w_flux) / flux_scale if flux_scale > 0 else np.nan
    else:  # without ql values the flux is 0 by definition, so there is no ql constraint to evaluate
        ql_rel_error, ql_w_flux_norm_error = np.nan, np.nan
    ql_unmet = N_ql_subcol > 0 and abs(ql_rel_error) >= tolerance
    flag = (1 if abs(mean_rel_error) >= tolerance else 0) | (2 if ql_unmet else 0) | (4 if infeasible else 0)
    constraint_info = {
        'flag': flag,
        'mean_rel_error': mean_rel_error,
        'ql_w_flux_rel_error': ql_rel_error,
        'ql_w_flux_norm_error': ql_w_flux_norm_error,
        'actual_mean_w': actual_mean_w,
        'actual_ql_w_flux': actual_ql_w_flux,
        'attempts': attempts,
        'outliers_count': int(np.sum((w_samples < outlier_min) | (w_samples > outlier_max)))}
    return w_samples, constraint_info


def calc_scaled_ks_statistic(w, mean1, std1, mean2, std2, weight1):
    """
    Calculates the Kolmogorov-Smirnov statistic of the samples `w` against the CDF of a double normal distribution,
    multiplied by sqrt(N), where N is the number of samples.

    The statistic itself shrinks as 1 / sqrt(N) even for perfect samples, so the scaled statistic can be compared
    between sample sizes. For independent samples from the distribution, its median is about 0.83 (the Kolmogorov
    distribution), and values above about 1.36 are significant at the 5% level. Note that the mean (and a flux)
    constraint can make the samples closer to the distribution than random samples are (values below 0.83).

    Parameters
    ----------
    w: array_like
        The samples.
    mean1: float
        Mean of the first normal distribution.
    std1: float
        Standard deviation of the first normal distribution (must be positive).
    mean2: float
        Mean of the second normal distribution.
    std2: float
        Standard deviation of the second normal distribution (must be positive).
    weight1: float
        Weight of the first normal distribution (between 0 and 1).

    Returns
    -------
    scaled_ks: float
        sqrt(N) * D, where D is the maximum absolute difference between the empirical and the target CDFs.
    """
    w = np.sort(np.asarray(w, dtype=float))
    n_samples = len(w)
    # The target (theoretical) CDF of the double normal distribution at each of the sorted samples (`ndtr` is the
    # standard normal CDF)
    cdf = weight1 * ndtr((w - mean1) / std1) + (1 - weight1) * ndtr((w - mean2) / std2)
    # The empirical CDF of the samples is a staircase that jumps from (i - 1) / N to i / N at the i-th smallest sample
    # (i = 1, ..., N). Its largest distance from the target CDF is therefore found at the samples: just after a jump
    # (i / N - cdf) or just before it (cdf - (i - 1) / N). D is the larger of the two. It is the same D that
    # `scipy.stats.kstest(w, target_cdf)` returns.
    rank = np.arange(1, n_samples + 1)
    d_stat = max(np.max(rank / n_samples - cdf), np.max(cdf - (rank - 1) / n_samples))
    return np.sqrt(n_samples) * d_stat


def _swap_w_to_reduce_flux_residual(w, ql, residual, close_enough, max_swaps):
    """
    Moves the liquid water flux closer to its target by swapping pairs of w values between subcolumns.
    In each iteration, all the possible swaps (of a single w value) are evaluated and the one that brings the flux
    closest to target is made, as long as it makes the flux closer. Swapping only exchanges w values, so the set
    of w values (and hence their mean and distribution) does not change; only their pairing with ql does.

    The flux is sum(ql * w) / N_subcol - mean(ql) * mean(w) (Larson et al., 2002), and mean(w) does not change when
    swapping. Therefore, changing sum(ql * w) by some amount changes the flux by that amount divided by N_subcol,
    and the iteration is done in terms of the sum (see `residual`).

    Parameters
    ----------
    w: ndarray of shape (N_subcol,)
        The w values (the first `len(ql)` correspond to `ql`-containing subcolumns; the others to subcolumns without ql).
    ql: ndarray of shape (N_ql_subcol,)
        The ql subcolumn values.
    residual: float
        The amount by which sum(ql * w) still has to change for the flux to reach its target, i.e., the required
        sum(ql * w) minus its current value, which is N_subcol * (target flux - current flux). Positive: the sum has
        to increase (ql has to be paired with larger w values); negative: it has to decrease.
    close_enough: float
        The residual magnitude below which the iteration stops.
    max_swaps: int
        Maximum number of swaps.

    Returns
    -------
    w: ndarray
        The w values after the swaps.
    residual: float
        The residual after the swaps.
    n_swaps: int
        The number of swaps made.
    """
    w = w.copy()
    N_ql_subcol = len(ql)
    ql_all = np.zeros(len(w))
    ql_all[:N_ql_subcol] = ql
    n_swaps = 0
    # Each iteration makes one w value swap. The loop stops when the residual is small enough, when the maximum number of
    # swaps was made, or when no swap improves the residual (a local optimum).
    while n_swaps < max_swaps and abs(residual) > close_enough:
        # Swapping w[i] (a ql subcolumn) with w[j] (any subcolumn) replaces ql[i] * w[i] + ql_all[j] * w[j] with
        # ql[i] * w[j] + ql_all[j] * w[i] in sum(ql * w), i.e., it changes the sum by (ql[i] - ql_all[j]) * (w[j] - w[i]).
        # `change[i, j]` holds this for all the pairs at once (rows: ql subcolumns; columns: all subcolumns).
        change = (ql[:, None] - ql_all[None, :]) * (w[None, :] - w[:N_ql_subcol, None])
        # After a swap the residual becomes (residual - change), so the best swap makes it the closest to 0
        i, j = np.unravel_index(np.argmin(np.abs(residual - change)), change.shape)
        if abs(residual - change[i, j]) >= abs(residual):  # even the best swap does not improve the residual
            break
        w[i], w[j] = w[j], w[i]
        residual -= change[i, j]
        n_swaps += 1
    return w, residual, n_swaps


def generate_ranked_w(ql, N_subcol, target_mean_w, target_ql_w_flux, mean1=0, std1=1, mean2=0, std2=1,
                      weight1=0.5, max_outlier_mag_or_range=None, std_num_lim=None, tolerance=1e-1,
                      buffer_frac=0.05, max_iter=50, swap_max_N_subcol=500, max_swaps=25, seed=None):
    """
    Generates `N_subcol` samples of the vertical velocity w from a double normal distribution (same constraints and
    flag convention as `generate_constrained_w`), but resolves the liquid water flux constraint by pairing,
    instead of by redrawing:

    1. The w values of all `N_subcol` subcolumns are drawn from the distribution subject to the mean constraint only
       (`generate_constrained_w` without ql values).
    2. The w values are paired with the subcolumns (the ql values are not modified). The subcolumns are ranked by
       the score rho * (standardized ql) + sqrt(1 - rho ** 2) * (random noise), where ql is 0 in the subcolumns
       without ql, and the sorted w values are assigned in that order, such that rho is the correlation of the
       score with ql. The liquid water flux (Larson et al., 2002), which increases with rho, is matched to the target
       by bisection on rho (-1: the largest w pairs with the smallest ql; 1: the largest w pairs with the largest ql).
       The score is the standard construction of a variable with a prescribed correlation to another one(e.g., see
       Trefethen and Bau III, 1997, ch. 7, https://doi.org/10.1137/1.9780898719574): for a 
       standardized X and independent standardized noise e, Z = rho * X + sqrt(1 - rho ** 2) * e has unit variance
       and a correlation of rho with X (a 2x2 Cholesky factor; the basis of Gaussian-copula sampling). Assigning the
       sorted values in the order of Z is similar in spirit to the rank-reordering of Iman and Conover (1982,
       https://doi.org/10.1080/03610918208812265). The correlation between the assigned w and ql is not rho, but a
       monotonic function of it that depends on the shapes of the two distributions, hence the bisection. This
       specific scheme is a design choice of this module (it was not taken from a reference), and any monotonic
       interpolation between a random and a sorted ordering would do.
    3. If `N_subcol` is at most `swap_max_N_subcol`, and the flux is still not within tolerance, pairs of w values
       are swapped (each time using the swap that reduces the flux error the most). This is needed for small
       `N_subcol`, in which the flux changes in coarse steps with rho.

    The set of w values, and hence the mean and the distribution of w, is the same for any flux target (only the
    pairing with ql changes). Therefore, the mean constraint is resolved before the pairing, and only the flux can
    remain unmet.

    Parameters
    ----------
    ql: array_like
        The `N_ql_subcol` (0 <= N_ql_subcol <= N_subcol) positive ql values (e.g., of subcolumns with non-zero ql).
    N_subcol: int
        Total number of w samples to generate (i.e., number of subcolumns).
    target_mean_w: float
        Target mean of all `N_subcol` samples, i.e., the grid-box mean of w (e.g., WLARGE) [m s-1].
    target_ql_w_flux: float
        Target liquid water flux, mean(w * ql) - mean(w) * mean(ql) [m s-1 kg kg-1]. If there are no ql values, there
        is no ql constraint and the input is ignored.
    mean1, std1, mean2, std2, weight1: float
        Parameters of the double normal distribution (see `generate_constrained_w`).
    max_outlier_mag_or_range, std_num_lim: None, float, or 2-element list or tuple
        Outlier limits that are used to resolve the mean constraint (see `generate_constrained_w`).
    tolerance: float
        Relative error tolerance of both constraints (see `generate_constrained_w`).
    buffer_frac: float
        Fraction of `N_subcol` used as the number of buffer samples that are set to satisfy the mean constraint.
    max_iter: int
        Maximum number of bisection iterations on rho.
    swap_max_N_subcol: int
        The swap refinement is applied only if `N_subcol` is at most this number (the refinement uses an array
        of size N_ql_subcol x N_subcol). Setting to 0 turns the refinement off.
    max_swaps: int
        Maximum number of swaps in the swap refinement. This is a safety cap: the refinement stops earlier when the
        flux is within tolerance or no swap improves it, which takes about 0-2 swaps on average for E3SMv3 output (10,
        30, 50, and 100 gave the same closure in tests, so 25 is well above what is needed).
    seed: int, numpy.random.Generator, or None
        Random seed for reproducibility, or a `Generator` that is used (and advanced) directly.

    Returns
    -------
    w_samples: ndarray of shape (N_subcol,)
        The w samples. The first `N_ql_subcol` samples correspond to `ql`.
    constraint_info: dict
        Information on the constraint satisfaction, with the same keys and meaning as in `generate_constrained_w`,
        except for the following:

        - 'flag': bit 4 is set if the flux target is outside the range that the pairing of the w values can reach
          (in which case the closest end of the range is used). This includes a nonzero flux target in the case of
          identical ql in all the subcolumns, for which the flux is 0.
        - 'attempts': number of bisection iterations.
        - 'rho': the correlation parameter that was used (NaN if not applicable).
        - 'n_swaps': number of swaps.
    """
    rng = np.random.default_rng(seed)
    ql = np.asarray(ql, dtype=float)
    N_ql_subcol = len(ql)

    # Step 1: generate the w values of all the subcolumns, subject to the mean constraint only
    w_all, mean_info = generate_constrained_w(
        np.zeros(0), N_subcol, target_mean_w, 0.0, mean1, std1, mean2, std2, weight1,
        max_outlier_mag_or_range=max_outlier_mag_or_range, std_num_lim=std_num_lim, tolerance=tolerance,
        buffer_frac=buffer_frac, seed=rng)
    w_sorted = np.sort(w_all)
    mean_w = mean_info['actual_mean_w']  # the pairing does not change the mean
    mean_flag = mean_info['flag'] & 1

    # The liquid water flux is mean(w * ql) - mean(w) * mean(ql) (ql is 0 in subcolumns without ql), as in Larson et al.
    # (2002). Its largest possible magnitude is std(ql) * std(w) (perfect correlation).
    ql_all = np.zeros(N_subcol)
    ql_all[:N_ql_subcol] = ql
    ql_mean = np.sum(ql) / N_subcol
    ql_std = np.sqrt(max(np.sum(ql ** 2) / N_subcol - ql_mean ** 2, 0.0))
    _, _, dist_std = set_min_max_outlier(mean1, std1, mean2, std2, weight1, std_num_lim)
    flux_bound = ql_std * dist_std
    flux_scale = abs(target_ql_w_flux) if target_ql_w_flux != 0 else flux_bound  # the scale of the relative error
    close_enough = 0.1 * tolerance * flux_scale  # the flux error at which the search stops

    def _flux(w_assigned):
        return np.sum(ql * w_assigned[:N_ql_subcol]) / N_subcol - ql_mean * mean_w

    def _finalize(w_assigned, actual_flux, infeasible, rho, n_iter, n_swaps):
        diff = actual_flux - target_ql_w_flux
        rel_error = diff / flux_scale if flux_scale > 0 else diff
        flag = mean_flag | (2 if abs(rel_error) >= tolerance else 0) | (4 if infeasible else 0)
        return w_assigned, {
            'flag': flag,
            'mean_rel_error': mean_info['mean_rel_error'],
            'ql_w_flux_rel_error': rel_error,
            'ql_w_flux_norm_error': diff / flux_bound if flux_bound > 0 else np.nan,
            'actual_mean_w': mean_w,
            'actual_ql_w_flux': actual_flux,
            'attempts': n_iter,
            'outliers_count': mean_info['outliers_count'],
            'rho': rho,
            'n_swaps': n_swaps}

    if N_ql_subcol == 0:  # without ql values the flux is 0 by definition, so there is no ql constraint to evaluate
        w_assigned, info = _finalize(rng.permutation(w_sorted), 0.0, False, np.nan, 0, 0)
        info['ql_w_flux_rel_error'], info['ql_w_flux_norm_error'] = np.nan, np.nan
        info['flag'] = mean_flag
        return w_assigned, info
    if ql_std == 0:  # identical ql in all the subcolumns: the flux is 0 for any pairing
        return _finalize(rng.permutation(w_sorted), 0.0, target_ql_w_flux != 0, np.nan, 0, 0)

    ql_standardized = (ql_all - ql_mean) / ql_std
    # The score of a subcolumn is rho * ql_standardized + sqrt(1 - rho ** 2) * noise (see the docstring): it has a unit
    # variance and a correlation of rho with ql, whatever the distribution of ql is.
    # The noise is needed for two reasons. (1) Without it, the ranking is the same for any rho > 0 (sorted) and for any
    # rho < 0 (anti-sorted), so only the two extreme fluxes could be reached. The noise makes the pairing change
    # gradually from random (rho = 0) to sorted (|rho| = 1). (2) ql has many ties (e.g., all the subcolumns without ql),
    # which the noise breaks randomly instead of by subcolumn index (which would pair w with the subcolumn order).
    # It is drawn once, so the flux varies smoothly with rho.
    noise = rng.standard_normal(N_subcol)

    def _assign(rho):
        # The subcolumns with higher scores get higher w values. rho = 1 pairs the largest w with the largest ql,
        # rho = -1 pairs the largest w with the smallest ql, and rho = 0 is a random pairing.
        w_assigned = np.empty(N_subcol)
        w_assigned[np.argsort(rho * ql_standardized + np.sqrt(1 - rho ** 2) * noise)] = w_sorted
        return w_assigned

    # The flux that the pairing can reach is between the fluxes of the anti-sorted and the sorted pairings
    w_min, w_max = _assign(-1.0), _assign(1.0)
    flux_min, flux_max = _flux(w_min), _flux(w_max)
    if not flux_min <= target_ql_w_flux <= flux_max:  # unreachable: using the closest end of the range
        below = target_ql_w_flux < flux_min
        return _finalize(w_min if below else w_max, flux_min if below else flux_max, True,
                         -1.0 if below else 1.0, 0, 0)

    # Bisection on rho (keeping the best result)
    lo, hi = -1.0, 1.0
    best_error, w_best, flux_best, rho_best = np.inf, None, None, np.nan
    n_iter = 0
    for n_iter in range(1, max_iter + 1):
        rho = 0.5 * (lo + hi)
        w_assigned = _assign(rho)
        actual_flux = _flux(w_assigned)
        error = abs(actual_flux - target_ql_w_flux)
        if error < best_error:
            best_error, w_best, flux_best, rho_best = error, w_assigned, actual_flux, rho
        if error <= close_enough:
            break
        lo, hi = (lo, rho) if actual_flux > target_ql_w_flux else (rho, hi)

    # Swap refinement (small N_subcol, in which the flux changes in coarse steps with rho)
    n_swaps = 0
    if best_error >= tolerance * flux_scale and N_subcol <= swap_max_N_subcol:
        residual = N_subcol * (target_ql_w_flux - flux_best)
        w_best, _, n_swaps = _swap_w_to_reduce_flux_residual(
            w_best, ql, residual, close_enough=N_subcol * close_enough, max_swaps=max_swaps)
        flux_best = _flux(w_best)
    return _finalize(w_best, flux_best, False, rho_best, n_iter, n_swaps)
