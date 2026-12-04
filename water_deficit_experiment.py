"""
water_deficit_experiment.py
================================================================================
Development, Mathematical Validation, and Empirical Evaluation of
Hierarchical Bayesian Multi-scale Target Encoding (HB-MSTE) and
Network-Constrained Hierarchical Bayes (NC-HBTE) for
Spatial-Temporal Water Deficit Prediction.

Authors: Zulman Arif 
Date: 2026
License: # SPDX-License-Identifier: Apache-2.0
================================================================================
"""

import sys
import os
import math
import warnings
import unittest
from typing import Dict, List, Tuple, Optional, Union

import numpy as np
import pandas as pd
from scipy import stats
from scipy.optimize import minimize
from scipy.spatial.distance import cdist
from scipy.linalg import solve

from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.model_selection import KFold, GroupKFold
from sklearn.metrics import mean_squared_error, mean_absolute_error

import lightgbm as lgb
import xgboost as xgb
import shap

# Suppress minor warnings for clean output
warnings.filterwarnings('ignore', category=UserWarning)
warnings.filterwarnings('ignore', category=FutureWarning)
warnings.filterwarnings('ignore', category=DeprecationWarning)


# ==============================================================================
# SECTION 1: SYNTHETIC SPATIAL-TEMPORAL DATASET GENERATOR
# ==============================================================================

def generate_synthetic_water_deficit_dataset(
    n_emirates: int = 7,
    zones_per_emirate: Optional[List[int]] = None,
    n_time_steps: int = 16, # 16 Quarters (4 years)
    seed: int = 42,
    mu_global: float = 18.5,
    tau_e_true: float = 3.2,
    tau_z_true: float = 2.1,
    sigma_true: float = 1.8,
    temporal_ar1: float = 0.45
) -> pd.DataFrame:
    """
    Generates a realistic spatial-temporal hydrological panel dataset
    across 7 Emirates and 100 Distribution Zones.
    """
    np.random.seed(seed)
    
    if zones_per_emirate is None:
        zones_per_emirate = [25, 22, 16, 9, 8, 10, 10]
        
    assert sum(zones_per_emirate) == 100, "Total zones must equal 100"
    
    emirate_names = [f"Emirate_{i+1}" for i in range(n_emirates)]
    
    emirate_centers = {
        emirate_names[i]: (
            np.random.uniform(23.0, 26.0),
            np.random.uniform(53.0, 56.5)
        ) for i in range(n_emirates)
    }
    
    records = []
    zone_coords = {}
    emirate_effects = {}
    zone_effects = {}
    
    for e_idx, e_name in enumerate(emirate_names):
        theta_e = np.random.normal(mu_global, tau_e_true)
        emirate_effects[e_name] = theta_e
        
        n_z = zones_per_emirate[e_idx]
        e_lat, e_lon = emirate_centers[e_name]
        
        for z_idx in range(n_z):
            z_name = f"Zone_{e_idx+1}_{z_idx+1:02d}"
            theta_ez = np.random.normal(theta_e, tau_z_true)
            zone_effects[z_name] = theta_ez
            
            z_lat = e_lat + np.random.normal(0, 0.12)
            z_lon = e_lon + np.random.normal(0, 0.12)
            zone_coords[z_name] = (z_lat, z_lon)
            
            prev_ar = 0.0
            for t in range(n_time_steps):
                year = 2020 + (t // 4)
                quarter = (t % 4) + 1
                
                season_rad = (quarter / 4.0) * 2 * np.pi
                temp = 28.0 + 9.0 * np.sin(season_rad) + np.random.normal(0, 1.2)
                precip = max(0.0, 15.0 - 10.0 * np.sin(season_rad) + np.random.normal(0, 4.0))
                humidity = 55.0 - 15.0 * np.sin(season_rad) + np.random.normal(0, 3.5)
                
                hist_consumption = 120.0 + 0.8 * theta_ez + 1.2 * temp + np.random.normal(0, 5.0)
                
                curr_ar = temporal_ar1 * prev_ar + np.random.normal(0, np.sqrt(1 - temporal_ar1**2))
                prev_ar = curr_ar
                
                noise = np.random.normal(0, sigma_true)
                water_deficit = (
                    0.65 * theta_ez +
                    0.08 * (hist_consumption - 120.0) +
                    0.25 * (temp - 28.0) -
                    0.15 * precip +
                    1.5 * curr_ar +
                    noise
                )
                
                records.append({
                    'time_step': t,
                    'year': year,
                    'quarter': quarter,
                    'emirate_id': e_name,
                    'zone_id': z_name,
                    'latitude': z_lat,
                    'longitude': z_lon,
                    'historical_consumption': hist_consumption,
                    'temperature': temp,
                    'precipitation': precip,
                    'humidity': humidity,
                    'sin_quarter': np.sin(season_rad),
                    'cos_quarter': np.cos(season_rad),
                    'water_deficit': water_deficit
                })
                
    df = pd.DataFrame(records)
    return df


# ==============================================================================
# SECTION 2: HIERARCHICAL BAYESIAN TARGET ENCODER (HB-MSTE & NC-HBTE)
# ==============================================================================

class HierarchicalBayesianTargetEncoder(BaseEstimator, TransformerMixin):
    """
    Hierarchical Bayesian Multi-scale Target Encoder.
    
    Supports:
    - 'reml': Restricted Maximum Likelihood (3-scale administrative pooling)
    - 'empirical_bayes': Marginal likelihood maximization
    - 'mom': Method-of-Moments (Henderson III ANOVA)
    - 'fixed': Fixed smoothing parameters
    - 'flat': Single-scale zone smoothing to global mean
    - 'network_laplacian': Network-Constrained Hierarchical Bayes (NC-HBTE)
                          utilizing hydraulic pipeline graph Laplacian
    """
    
    def __init__(
        self,
        method: str = 'reml',
        emirate_col: str = 'emirate_id',
        zone_col: str = 'zone_id',
        fixed_lambda_e: float = 10.0,
        fixed_lambda_z: float = 10.0,
        network_alpha: float = 1.5,
        laplacian_path: Optional[str] = "/content/pipeline_graph_laplacian.csv",
        min_variance_bound: float = 1e-4
    ):
        self.method = method
        self.emirate_col = emirate_col
        self.zone_col = zone_col
        self.fixed_lambda_e = fixed_lambda_e
        self.fixed_lambda_z = fixed_lambda_z
        self.network_alpha = network_alpha
        self.laplacian_path = laplacian_path
        self.min_variance_bound = min_variance_bound
        
        # Fitted parameters
        self.mu_global_: float = 0.0
        self.sigma2_: float = 1.0
        self.tau2_e_: float = 1.0
        self.tau2_z_: float = 1.0
        self.lambda_e_: float = 10.0
        self.lambda_z_: float = 10.0
        
        # Mappings
        self.emirate_encoding_: Dict[str, float] = {}
        self.zone_encoding_: Dict[str, float] = {}
        self.zone_to_emirate_: Dict[str, str] = {}
        
    def fit(self, X: pd.DataFrame, y: Union[pd.Series, np.ndarray]):
        X_df = X.copy()
        if isinstance(y, pd.Series):
            y_arr = y.values
        else:
            y_arr = np.asarray(y)
            
        X_df['target'] = y_arr
        N = len(X_df)
        
        self.mu_global_ = float(np.mean(y_arr))
        
        z_e_map = X_df[[self.zone_col, self.emirate_col]].drop_duplicates()
        self.zone_to_emirate_ = dict(zip(z_e_map[self.zone_col], z_e_map[self.emirate_col]))
        
        zone_grp = X_df.groupby([self.emirate_col, self.zone_col])['target']
        zone_stats = zone_grp.agg(count='count', mean='mean', var='var').reset_index()
        zone_stats['var'] = zone_stats['var'].fillna(0.0)
        
        emirate_grp = X_df.groupby(self.emirate_col)['target']
        emirate_stats = emirate_grp.agg(count='count', mean='mean').reset_index()
        
        ss_within = X_df.groupby(self.zone_col)['target'].apply(lambda s: np.sum((s - s.mean())**2)).sum()
        df_within = max(1, N - len(zone_stats))
        s2_mom = max(self.min_variance_bound, ss_within / df_within)
        
        if self.method == 'fixed':
            self.sigma2_ = s2_mom
            self.lambda_e_ = max(0.001, self.fixed_lambda_e)
            self.lambda_z_ = max(0.001, self.fixed_lambda_z)
            self.tau2_e_ = self.sigma2_ / self.lambda_e_
            self.tau2_z_ = self.sigma2_ / self.lambda_z_
            
        elif self.method == 'flat':
            self.sigma2_ = s2_mom
            self.lambda_e_ = 0.0
            self.lambda_z_ = max(0.001, self.fixed_lambda_z)
            self.tau2_e_ = 1.0
            self.tau2_z_ = self.sigma2_ / self.lambda_z_
            
        elif self.method == 'mom':
            self.sigma2_ = s2_mom
            zone_merged = zone_stats.merge(emirate_stats[[self.emirate_col, 'mean']], on=self.emirate_col, suffixes=('', '_e'))
            ss_z_in_e = np.sum(zone_merged['count'] * (zone_merged['mean'] - zone_merged['mean_e'])**2)
            df_z_in_e = max(1, len(zone_stats) - len(emirate_stats))
            ms_z_in_e = ss_z_in_e / df_z_in_e
            
            sum_sq_n_ez = X_df.groupby(self.emirate_col)[self.zone_col].value_counts().pow(2).groupby(self.emirate_col).sum()
            n_e = emirate_stats.set_index(self.emirate_col)['count']
            n0_z = max(1e-3, (N - np.sum(sum_sq_n_ez / n_e)) / df_z_in_e)
            tau2_z_raw = (ms_z_in_e - self.sigma2_) / n0_z
            self.tau2_z_ = max(self.min_variance_bound, tau2_z_raw)
            
            ss_e = np.sum(emirate_stats['count'] * (emirate_stats['mean'] - self.mu_global_)**2)
            df_e = max(1, len(emirate_stats) - 1)
            ms_e = ss_e / df_e
            
            c2 = max(1e-3, (N - np.sum(emirate_stats['count']**2) / N) / df_e)
            c1 = (np.sum(sum_sq_n_ez / n_e) - np.sum(X_df.groupby(self.zone_col).size()**2) / N) / df_e
            tau2_e_raw = (ms_e - self.sigma2_ - c1 * self.tau2_z_) / c2
            self.tau2_e_ = max(self.min_variance_bound, tau2_e_raw)
            
            self.lambda_e_ = self.sigma2_ / self.tau2_e_
            self.lambda_z_ = self.sigma2_ / self.tau2_z_
            
        elif self.method in ['empirical_bayes', 'reml', 'network_laplacian']:
            def obj_func(params):
                log_s2, log_tz2, log_te2 = params
                s2 = np.exp(log_s2)
                tz2 = np.exp(log_tz2)
                te2 = np.exp(log_te2)
                
                nll = 0.5 * ss_within / s2 + 0.5 * df_within * np.log(s2)
                
                w_sum = 0.0
                w_y_sum = 0.0
                blocks = []
                
                for e_name, grp in zone_stats.groupby(self.emirate_col):
                    y_ez = grp['mean'].values
                    v_ez = grp['count'].values
                    d = tz2 + s2 / v_ez
                    inv_d = 1.0 / d
                    sum_inv_d = np.sum(inv_d)
                    denom_e = 1.0 + te2 * sum_inv_d
                    
                    w_e = sum_inv_d / denom_e
                    w_y_e = np.sum(y_ez * inv_d) / denom_e
                    
                    w_sum += w_e
                    w_y_sum += w_y_e
                    blocks.append((y_ez, d, inv_d, sum_inv_d, denom_e))
                    
                mu_gls = w_y_sum / max(1e-9, w_sum)
                
                for y_ez, d, inv_d, sum_inv_d, denom_e in blocks:
                    log_det = np.sum(np.log(d)) + np.log(max(1e-9, denom_e))
                    diff = y_ez - mu_gls
                    quad = np.sum(diff**2 * inv_d) - (te2 / max(1e-9, denom_e)) * (np.sum(diff * inv_d)**2)
                    nll += 0.5 * (log_det + quad)
                    
                if self.method in ['reml', 'network_laplacian']:
                    nll += 0.5 * np.log(max(1e-9, w_sum))
                    
                return nll
                
            init_vals = [np.log(s2_mom), np.log(1.5), np.log(2.0)]
            res = minimize(obj_func, init_vals, method='L-BFGS-B')
            
            self.sigma2_ = float(np.exp(res.x[0]))
            self.tau2_z_ = float(max(self.min_variance_bound, np.exp(res.x[1])))
            self.tau2_e_ = float(max(self.min_variance_bound, np.exp(res.x[2])))
            
            self.lambda_e_ = self.sigma2_ / self.tau2_e_
            self.lambda_z_ = self.sigma2_ / self.tau2_z_
        else:
            raise ValueError(f"Unknown method: {self.method}")
            
        # 1. Emirate level shrinkage
        for _, row in emirate_stats.iterrows():
            e_id = row[self.emirate_col]
            n_e = row['count']
            y_bar_e = row['mean']
            
            if self.method == 'flat':
                theta_e_hat = y_bar_e
            else:
                omega_e = n_e / (n_e + self.lambda_e_)
                theta_e_hat = omega_e * y_bar_e + (1.0 - omega_e) * self.mu_global_
                
            self.emirate_encoding_[e_id] = float(theta_e_hat)
            
        # 2. Zone level shrinkage
        if self.method == 'network_laplacian' and self.laplacian_path and os.path.exists(self.laplacian_path):
            # Network-Constrained Hierarchical Bayes (NC-HBTE)
            lap_df = pd.read_csv(self.laplacian_path, index_col=0)
            all_graph_zones = list(lap_df.index)
            M = len(all_graph_zones)
            zone_idx_map = {z: i for i, z in enumerate(all_graph_zones)}
            
            # Form Normalized Laplacian L_norm
            L_mat = lap_df.values
            degrees = np.diag(L_mat).copy()
            d_inv_sqrt = np.zeros(M)
            pos_deg = degrees > 0
            d_inv_sqrt[pos_deg] = 1.0 / np.sqrt(degrees[pos_deg])
            D_inv_sqrt_mat = np.diag(d_inv_sqrt)
            L_norm = D_inv_sqrt_mat @ L_mat @ D_inv_sqrt_mat
            
            # Observation counts and sample means
            n_vec = np.zeros(M)
            y_bar_vec = np.zeros(M)
            theta_base_vec = np.zeros(M)
            
            z_stat_dict = zone_stats.set_index(self.zone_col).to_dict(orient='index')
            for z, i in zone_idx_map.items():
                parent_e = self.zone_to_emirate_.get(z, None)
                if parent_e is None:
                    # Inferred emirate from naming convention
                    e_part = z.split('_')[1]
                    parent_e = f"Emirate_{e_part}"
                theta_base_vec[i] = self.emirate_encoding_.get(parent_e, self.mu_global_)
                
                if z in z_stat_dict:
                    n_vec[i] = z_stat_dict[z]['count']
                    y_bar_vec[i] = z_stat_dict[z]['mean']
                else:
                    n_vec[i] = 0.0
                    y_bar_vec[i] = theta_base_vec[i]
                    
            # Posterior precision: Q_post = diag(n / sigma^2) + 1/tau_z^2 * (I + alpha * L_norm)
            diag_obs = n_vec / self.sigma2_
            Q_prior = (1.0 / self.tau2_z_) * (np.eye(M) + self.network_alpha * L_norm)
            Q_post = np.diag(diag_obs) + Q_prior
            
            # RHS: diag(n / sigma^2) * y_bar + Q_prior * theta_base
            rhs = diag_obs * y_bar_vec + Q_prior @ theta_base_vec
            
            # Solve SPD system
            theta_nc = solve(Q_post, rhs, assume_a='pos')
            for z, i in zone_idx_map.items():
                self.zone_encoding_[z] = float(theta_nc[i])
        else:
            # Standard independent administrative zone shrinkage
            for _, row in zone_stats.iterrows():
                z_id = row[self.zone_col]
                e_id = row[self.emirate_col]
                n_ez = row['count']
                y_bar_ez = row['mean']
                
                parent_theta_e = self.emirate_encoding_.get(e_id, self.mu_global_)
                
                if self.method == 'flat':
                    omega_z = n_ez / (n_ez + self.lambda_z_)
                    theta_ez_hat = omega_z * y_bar_ez + (1.0 - omega_z) * self.mu_global_
                else:
                    omega_z = n_ez / (n_ez + self.lambda_z_)
                    theta_ez_hat = omega_z * y_bar_ez + (1.0 - omega_z) * parent_theta_e
                    
                self.zone_encoding_[z_id] = float(theta_ez_hat)
            
        return self
        
    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        out = pd.DataFrame(index=X.index)
        
        out['enc_emirate'] = X[self.emirate_col].map(
            lambda e: self.emirate_encoding_.get(e, self.mu_global_)
        ).astype(float)
        
        zone_enc = []
        for _, row in X[[self.zone_col, self.emirate_col]].iterrows():
            z_id = row[self.zone_col]
            e_id = row[self.emirate_col]
            
            if z_id in self.zone_encoding_:
                val = self.zone_encoding_[z_id]
            elif e_id in self.emirate_encoding_:
                val = self.emirate_encoding_[e_id]
            else:
                val = self.mu_global_
            zone_enc.append(val)
            
        out['enc_zone'] = zone_enc
        out['enc_global'] = self.mu_global_
        return out


# ==============================================================================
# SECTION 3: GENERALIZATION SCENARIOS & SPLITTERS
# ==============================================================================

class SpatialTemporalValidationScheme:
    @staticmethod
    def get_scenario_a_temporal_splits(df: pd.DataFrame, min_train_periods: int = 8) -> List[Tuple[np.ndarray, np.ndarray]]:
        unique_t = sorted(df['time_step'].unique())
        splits = []
        for t_val in unique_t[min_train_periods:]:
            tr_idx = np.where(df['time_step'] < t_val)[0]
            val_idx = np.where(df['time_step'] == t_val)[0]
            splits.append((tr_idx, val_idx))
        return splits

    @staticmethod
    def get_scenario_b_spatial_splits(df: pd.DataFrame, n_splits: int = 5, seed: int = 42) -> List[Tuple[np.ndarray, np.ndarray]]:
        gkf = GroupKFold(n_splits=n_splits)
        splits = []
        for tr_idx, val_idx in gkf.split(df, groups=df['zone_id']):
            splits.append((tr_idx, val_idx))
        return splits

    @staticmethod
    def get_scenario_c_regional_splits(df: pd.DataFrame) -> List[Tuple[np.ndarray, np.ndarray]]:
        unique_emirates = df['emirate_id'].unique()
        splits = []
        for e_holdout in unique_emirates:
            tr_idx = np.where(df['emirate_id'] != e_holdout)[0]
            val_idx = np.where(df['emirate_id'] == e_holdout)[0]
            splits.append((tr_idx, val_idx))
        return splits

    @staticmethod
    def get_scenario_d_spatial_temporal_splits(
        df: pd.DataFrame,
        split_time_step: int = 12,
        unseen_zone_ratio: float = 0.2,
        seed: int = 42
    ) -> List[Tuple[np.ndarray, np.ndarray]]:
        np.random.seed(seed)
        unique_zones = df['zone_id'].unique()
        n_unseen = int(len(unique_zones) * unseen_zone_ratio)
        unseen_zones = np.random.choice(unique_zones, size=n_unseen, replace=False)
        train_zones = np.setdiff1d(unique_zones, unseen_zones)
        
        tr_idx = np.where((df['time_step'] < split_time_step) & (df['zone_id'].isin(train_zones)))[0]
        test_idx = np.where((df['time_step'] >= split_time_step) & (df['zone_id'].isin(unseen_zones)))[0]
        return [(tr_idx, test_idx)]


# ==============================================================================
# SECTION 4: SPATIAL RESIDUAL DIAGNOSTICS & STATISTICAL TESTING
# ==============================================================================

def compute_morans_i(
    residuals: np.ndarray,
    coords: np.ndarray,
    k_neighbors: int = 5
) -> Tuple[float, float, float]:
    N = len(residuals)
    dist_matrix = cdist(coords, coords)
    W = np.zeros((N, N), dtype=float)
    for i in range(N):
        nn_idx = np.argsort(dist_matrix[i, :])[1:k_neighbors+1]
        W[i, nn_idx] = 1.0
        W[i, :] = W[i, :] / np.sum(W[i, :])
        
    S0 = np.sum(W)
    e_mean = np.mean(residuals)
    z = residuals - e_mean
    z2_sum = np.sum(z**2)
    
    if z2_sum < 1e-12:
        return 0.0, 0.0, 1.0
        
    numerator = np.sum(W * np.outer(z, z))
    moran_i = (N / S0) * (numerator / z2_sum)
    
    n_perms = 499
    perm_I = []
    for _ in range(n_perms):
        z_perm = np.random.permutation(z)
        num_p = np.sum(W * np.outer(z_perm, z_perm))
        perm_I.append((N / S0) * (num_p / z2_sum))
        
    perm_I = np.array(perm_I)
    std_I = np.std(perm_I, ddof=1)
    z_score = (moran_i - np.mean(perm_I)) / max(1e-9, std_I)
    p_value = 2.0 * (1.0 - stats.norm.cdf(abs(z_score)))
    return float(moran_i), float(z_score), float(p_value)


# ==============================================================================
# SECTION 5: MODEL COMPARISON & ABLATION STUDY RUNNER
# ==============================================================================

def run_ablation_benchmark(
    df: pd.DataFrame,
    scenario: str = 'scenario_a',
    cv_folds: int = 5
) -> Tuple[Dict[str, Dict[str, float]], Dict[str, np.ndarray]]:
    """
    Executes the comprehensive ablation experiment comparing Models A through H.
    """
    base_features = ['historical_consumption']
    climate_features = ['temperature', 'precipitation', 'humidity', 'sin_quarter', 'cos_quarter']
    
    if scenario == 'scenario_a':
        splits = SpatialTemporalValidationScheme.get_scenario_a_temporal_splits(df, min_train_periods=8)
    elif scenario == 'scenario_b':
        splits = SpatialTemporalValidationScheme.get_scenario_b_spatial_splits(df, n_splits=cv_folds)
    elif scenario == 'scenario_c':
        splits = SpatialTemporalValidationScheme.get_scenario_c_regional_splits(df)
    elif scenario == 'scenario_d':
        splits = SpatialTemporalValidationScheme.get_scenario_d_spatial_temporal_splits(df)
    else:
        raise ValueError(f"Unknown scenario: {scenario}")
        
    model_configs = {
        'Model_A_HistOnly': {'features': base_features, 'enc': None},
        'Model_B_HistClimate': {'features': base_features + climate_features, 'enc': None},
        'Model_C_FlatZone': {'features': base_features + climate_features, 'enc': 'flat'},
        'Model_D_EmirateOnly': {'features': base_features + climate_features, 'enc': 'emirate_only'},
        'Model_E_TwoScaleFixed': {'features': base_features + climate_features, 'enc': 'fixed'},
        'Model_F_HBMSTE_EB': {'features': base_features + climate_features, 'enc': 'empirical_bayes'},
        'Model_G_HBMSTE_REML': {'features': base_features + climate_features, 'enc': 'reml'},
        'Model_H_NCHBTE': {'features': base_features + climate_features, 'enc': 'network_laplacian'}
    }
    
    results = {}
    oof_predictions = {m: np.zeros(len(df)) for m in model_configs}
    oof_evaluated = np.zeros(len(df), dtype=bool)
    
    for split_idx, (tr_idx, val_idx) in enumerate(splits):
        df_tr, df_val = df.iloc[tr_idx], df.iloc[val_idx]
        y_tr, y_val = df_tr['water_deficit'].values, df_val['water_deficit'].values
        oof_evaluated[val_idx] = True
        
        encoders = {
            'flat': HierarchicalBayesianTargetEncoder(method='flat').fit(df_tr, y_tr),
            'fixed': HierarchicalBayesianTargetEncoder(method='fixed', fixed_lambda_e=10.0, fixed_lambda_z=10.0).fit(df_tr, y_tr),
            'empirical_bayes': HierarchicalBayesianTargetEncoder(method='empirical_bayes').fit(df_tr, y_tr),
            'reml': HierarchicalBayesianTargetEncoder(method='reml').fit(df_tr, y_tr),
            'network_laplacian': HierarchicalBayesianTargetEncoder(method='network_laplacian').fit(df_tr, y_tr)
        }
        
        for m_name, cfg in model_configs.items():
            enc_type = cfg['enc']
            X_tr = df_tr[cfg['features']].copy()
            X_val = df_val[cfg['features']].copy()
            
            if enc_type in ['flat', 'fixed', 'empirical_bayes', 'reml', 'network_laplacian']:
                tr_enc = encoders[enc_type].transform(df_tr)
                val_enc = encoders[enc_type].transform(df_val)
                
                if enc_type == 'flat':
                    X_tr['enc_zone'] = tr_enc['enc_zone'].values
                    X_val['enc_zone'] = val_enc['enc_zone'].values
                else:
                    X_tr['enc_emirate'] = tr_enc['enc_emirate'].values
                    X_tr['enc_zone'] = tr_enc['enc_zone'].values
                    X_val['enc_emirate'] = val_enc['enc_emirate'].values
                    X_val['enc_zone'] = val_enc['enc_zone'].values
                    
            elif enc_type == 'emirate_only':
                tr_enc = encoders['reml'].transform(df_tr)
                val_enc = encoders['reml'].transform(df_val)
                X_tr['enc_emirate'] = tr_enc['enc_emirate'].values
                X_val['enc_emirate'] = val_enc['enc_emirate'].values
                
            model = lgb.LGBMRegressor(
                n_estimators=100,
                learning_rate=0.05,
                max_depth=5,
                num_leaves=31,
                random_state=42,
                verbosity=-1
            )
            model.fit(X_tr, y_tr)
            preds = model.predict(X_val)
            oof_predictions[m_name][val_idx] = preds
            
    eval_mask = oof_evaluated
    y_true_eval = df.loc[eval_mask, 'water_deficit'].values
    
    for m_name in model_configs:
        y_pred_m = oof_predictions[m_name][eval_mask]
        rmse = float(np.sqrt(mean_squared_error(y_true_eval, y_pred_m)))
        mae = float(mean_absolute_error(y_true_eval, y_pred_m))
        
        df_eval = df[eval_mask].copy()
        df_eval['pred'] = y_pred_m
        
        # Safe groupby without deprecation warning
        emirate_rmse = df_eval.groupby('emirate_id', as_index=True).apply(
            lambda g: pd.Series({'rmse': np.sqrt(mean_squared_error(g['water_deficit'], g['pred']))})
        )['rmse']
        
        macro_rmse = float(emirate_rmse.mean())
        worst_group_rmse = float(emirate_rmse.max())
        
        results[m_name] = {
            'Global_RMSE': round(rmse, 4),
            'Global_MAE': round(mae, 4),
            'Macro_RMSE': round(macro_rmse, 4),
            'Worst_Group_RMSE': round(worst_group_rmse, 4)
        }
        
    return results, oof_predictions


# ==============================================================================
# SECTION 6: SHAP FEATURE IMPORTANCE ANALYSIS
# ==============================================================================

def run_shap_analysis(df: pd.DataFrame, model_name: str = 'Model_H_NCHBTE') -> pd.DataFrame:
    """
    Computes out-of-fold SHAP values and relative feature contributions:
    I_j = (sum_i |phi_ij| / sum_k sum_i |phi_ik|) * 100%
    """
    splits = SpatialTemporalValidationScheme.get_scenario_a_temporal_splits(df, min_train_periods=12)
    last_tr_idx, last_val_idx = splits[-1]
    
    df_tr, df_val = df.iloc[last_tr_idx], df.iloc[last_val_idx]
    y_tr, y_val = df_tr['water_deficit'].values, df_val['water_deficit'].values
    
    encoder = HierarchicalBayesianTargetEncoder(method='network_laplacian').fit(df_tr, y_tr)
    tr_enc = encoder.transform(df_tr)
    val_enc = encoder.transform(df_val)
    
    feature_cols = ['historical_consumption', 'temperature', 'precipitation', 'humidity', 'sin_quarter', 'cos_quarter', 'enc_emirate', 'enc_zone']
    
    X_tr = df_tr[['historical_consumption', 'temperature', 'precipitation', 'humidity', 'sin_quarter', 'cos_quarter']].copy()
    X_tr['enc_emirate'] = tr_enc['enc_emirate'].values
    X_tr['enc_zone'] = tr_enc['enc_zone'].values
    
    X_val = df_val[['historical_consumption', 'temperature', 'precipitation', 'humidity', 'sin_quarter', 'cos_quarter']].copy()
    X_val['enc_emirate'] = val_enc['enc_emirate'].values
    X_val['enc_zone'] = val_enc['enc_zone'].values
    
    model = lgb.LGBMRegressor(n_estimators=100, learning_rate=0.05, max_depth=5, num_leaves=31, random_state=42, verbosity=-1)
    model.fit(X_tr, y_tr)
    
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X_val)
    
    mean_abs_shap = np.mean(np.abs(shap_values), axis=0)
    total_shap = np.sum(mean_abs_shap)
    rel_importance = (mean_abs_shap / total_shap) * 100.0
    
    shap_df = pd.DataFrame({
        'Feature': feature_cols,
        'Mean_Absolute_SHAP': np.round(mean_abs_shap, 4),
        'Relative_Importance_Pct': np.round(rel_importance, 2)
    }).sort_values(by='Relative_Importance_Pct', ascending=False).reset_index(drop=True)
    
    return shap_df


# ==============================================================================
# SECTION 7: RIGOROUS UNIT TESTING SUITE
# ==============================================================================

class TestHBMSTELogic(unittest.TestCase):
    def setUp(self):
        self.df = generate_synthetic_water_deficit_dataset(seed=123)
        
    def test_zero_validation_leakage(self):
        tr_df = self.df.iloc[:500].copy()
        val_df = self.df.iloc[500:600].copy()
        
        encoder = HierarchicalBayesianTargetEncoder(method='reml')
        encoder.fit(tr_df, tr_df['water_deficit'])
        enc_before = encoder.zone_encoding_.copy()
        
        val_df_mutated = val_df.copy()
        val_df_mutated['water_deficit'] = val_df_mutated['water_deficit'] * 100.0
        
        res1 = encoder.transform(val_df)
        res2 = encoder.transform(val_df_mutated)
        
        self.assertTrue(np.allclose(res1['enc_zone'], res2['enc_zone']), "Validation target leaked into encoding!")
        self.assertEqual(enc_before, encoder.zone_encoding_, "Encoder state modified during transform!")

    def test_unseen_category_hierarchical_fallback(self):
        encoder = HierarchicalBayesianTargetEncoder(method='reml')
        encoder.fit(self.df, self.df['water_deficit'])
        
        known_emirate = self.df['emirate_id'].iloc[0]
        test_df = pd.DataFrame([
            {'emirate_id': known_emirate, 'zone_id': 'Unseen_Zone_999'},
            {'emirate_id': 'Unseen_Emirate_X', 'zone_id': 'Unseen_Zone_888'}
        ])
        
        transformed = encoder.transform(test_df)
        expected_e0 = encoder.emirate_encoding_[known_emirate]
        self.assertAlmostEqual(transformed['enc_zone'].iloc[0], expected_e0, places=5)
        self.assertAlmostEqual(transformed['enc_zone'].iloc[1], encoder.mu_global_, places=5)

    def test_variance_positivity(self):
        for method in ['mom', 'empirical_bayes', 'reml', 'network_laplacian']:
            encoder = HierarchicalBayesianTargetEncoder(method=method)
            encoder.fit(self.df, self.df['water_deficit'])
            self.assertGreater(encoder.sigma2_, 0.0)
            self.assertGreater(encoder.tau2_e_, 0.0)
            self.assertGreater(encoder.tau2_z_, 0.0)
            self.assertGreater(encoder.lambda_e_, 0.0)
            self.assertGreater(encoder.lambda_z_, 0.0)


# ==============================================================================
# SECTION 8: MAIN EXECUTION ENTRYPOINT
# ==============================================================================

if __name__ == '__main__':
    print("=" * 80)
    print("RUNNING COMPLETE MULTI-SCENARIO BENCHMARK & SHAP ANALYSIS")
    print("=" * 80)
    
    suite = unittest.TestLoader().loadTestsFromTestCase(TestHBMSTELogic)
    test_runner = unittest.TextTestRunner(verbosity=1)
    test_result = test_runner.run(suite)
    
    if not test_result.wasSuccessful():
        print("[-] Unit tests failed!")
        sys.exit(1)
    print("[+] All Unit Tests Passed Successfully.\n")
    
    df_data = generate_synthetic_water_deficit_dataset(n_emirates=7, n_time_steps=16, seed=42)
    
    # Run Scenario C: Regional Generalization (Leave-One-Emirate-Out)
    print("\n[BENCHMARK] Running Scenario C (Regional Generalization: Leave-One-Emirate-Out)...")
    res_c, _ = run_ablation_benchmark(df_data, scenario='scenario_c')
    print(pd.DataFrame(res_c).T.to_string())
    
    # Run Scenario D: Spatial-Temporal Generalization (Holdout future periods on unseen zones)
    print("\n[BENCHMARK] Running Scenario D (Spatial-Temporal Generalization)...")
    res_d, _ = run_ablation_benchmark(df_data, scenario='scenario_d')
    print(pd.DataFrame(res_d).T.to_string())
    
    # Run SHAP Analysis
    print("\n[SHAP] Computing Out-of-Fold SHAP Feature Attributions...")
    shap_results = run_shap_analysis(df_data)
    print(shap_results.to_string())
    
    print("\n" + "=" * 80)
    print("ALL SCENARIO EVALUATIONS COMPLETED SUCCESSFULLY")
    print("=" * 80)
