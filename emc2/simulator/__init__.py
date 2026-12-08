"""
===============================
emc2.simulator (emc2.simulator)
===============================

This module contains all of the calculations used by the radar/lidar
simulator in EMC^2.

.. autosummary::
    :toctree: generated/

    attenuation.calc_radar_atm_attenuation
    attenuation.calc_theory_beta_m
    attenuation.calc_radar_Ze_min
    classification.lidar_classify_phase
    classification.radar_classify_phase
    classification.lidar_emulate_cosp_phase
    classification.calculate_phase_ratio
    psd.calc_mu_lambda
    psd.calc_and_set_psd_params
    psd.calc_velocity_nssl
    radar_moments.calc_total_reflectivity
    radar_moments.accumulate_attenuation
    radar_moments.calc_radar_empirical
    radar_moments.calc_radar_bulk
    radar_moments.calc_radar_micro
    radar_moments.calc_radar_moments
    radar_moments.add_w_to_Vd
    lidar_moments.calc_total_alpha_beta
    lidar_moments.calc_LDR_and_ext
    lidar_moments.accumulate_OD
    lidar_moments.calc_lidar_empirical
    lidar_moments.calc_lidar_bulk
    lidar_moments.calc_lidar_micro
    lidar_moments.calc_lidar_moments
    main.make_simulated_data
    subcolumn.set_convective_sub_col_frac
    subcolumn.set_stratiform_sub_col_frac
    subcolumn.set_precip_sub_col_frac
    subcolumn.set_q_n
    subcolumn.set_sub_col_w
    clubb_utils.calc_double_gaussian_params
    clubb_utils.calc_double_gaussian_params_from_moments
    clubb_utils.calc_ql_w_flux
    clubb_utils.generate_double_normal_samples
    clubb_utils.generate_constrained_w
    clubb_utils.generate_ranked_w
    clubb_utils.calc_scaled_ks_statistic
    clubb_utils.set_min_max_outlier
"""

from . import attenuation
from . import classification
from . import clubb_utils
from . import radar_moments
from . import lidar_moments
from . import psd
from . import subcolumn
from . import main
