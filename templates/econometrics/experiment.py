"""
Econometric Simulation Framework: Administrative Completeness and Causal Inference Validity

This experiment investigates whether researchers inappropriately conflate administrative data 
completeness with population validity for causal inference claims. We simulate various data 
generating processes that exhibit:
1. Endogenous entry/exit from administrative observation
2. Time-varying composition effects
3. Selection into administrative boundaries

We then apply standard DiD estimators and diagnostic tools to assess the validity of causal claims.
"""

import argparse
import os
import json
import numpy as np
import pandas as pd
from scipy import stats
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass
import warnings
warnings.filterwarnings('ignore')

# Set random seed for reproducibility
np.random.seed(42)


@dataclass
class SimulationConfig:
    """Configuration for simulation parameters"""
    n_units: int = 500           # Number of potential units
    n_periods: int = 20          # Number of time periods
    treatment_period: int = 10   # When treatment begins
    true_ate: float = 0.5        # True average treatment effect
    selection_strength: float = 0.3  # How strongly selection affects entry/exit
    composition_effect: float = 0.2  # Strength of composition changes


class AdministrativeDataDGP:
    """
    Data Generating Processes for Administrative Data with Various Selection Issues
    
    This class implements several DGPs that demonstrate the gap between 
    administrative completeness and population validity for causal inference.
    """
    
    def __init__(self, config: SimulationConfig):
        self.config = config
        
    def generate_baseline_panel(self) -> pd.DataFrame:
        """
        Generate a balanced panel with no selection issues (ideal case).
        This serves as the benchmark for comparison.
        """
        n = self.config.n_units
        T = self.config.n_periods
        t_treat = self.config.treatment_period
        ate = self.config.true_ate
        
        # Unit and time indices
        units = np.repeat(np.arange(n), T)
        times = np.tile(np.arange(T), n)
        
        # Unit fixed effects
        alpha_i = np.repeat(np.random.normal(0, 1, n), T)
        
        # Time fixed effects
        delta_t = np.tile(np.random.normal(0, 0.5, T), n)
        
        # Treatment assignment (half treated, half control)
        treated = np.repeat(np.random.binomial(1, 0.5, n), T)
        post = (times >= t_treat).astype(int)
        
        # Outcome: Y = alpha_i + delta_t + ate * D + epsilon
        D = treated * post
        epsilon = np.random.normal(0, 1, n * T)
        Y = alpha_i + delta_t + ate * D + epsilon
        
        return pd.DataFrame({
            'unit': units,
            'time': times,
            'treated': treated,
            'post': post,
            'D': D,
            'Y': Y,
            'in_sample': np.ones(n * T, dtype=int)
        })
    
    def generate_endogenous_entry(self) -> pd.DataFrame:
        """
        DGP with endogenous entry into administrative observation.
        
        Units with higher potential outcomes are more likely to enter the 
        administrative frame (e.g., more productive firms register, 
        higher-earning workers appear in tax records).
        """
        n = self.config.n_units
        T = self.config.n_periods
        t_treat = self.config.treatment_period
        ate = self.config.true_ate
        sel = self.config.selection_strength
        
        data_list = []
        
        for i in range(n):
            # Unit characteristics
            alpha_i = np.random.normal(0, 1)
            treated = np.random.binomial(1, 0.5)
            
            # Latent quality affects both outcomes and entry
            quality = np.random.normal(0, 1)
            
            for t in range(T):
                delta_t = np.random.normal(0, 0.5)
                post = int(t >= t_treat)
                D = treated * post
                
                # True potential outcome
                epsilon = np.random.normal(0, 1)
                Y_potential = alpha_i + delta_t + ate * D + epsilon
                
                # Entry probability depends on quality and potential outcome
                # Higher quality units more likely to be in administrative data
                entry_prob = 1 / (1 + np.exp(-(quality + sel * Y_potential)))
                in_sample = np.random.binomial(1, entry_prob)
                
                data_list.append({
                    'unit': i,
                    'time': t,
                    'treated': treated,
                    'post': post,
                    'D': D,
                    'Y': Y_potential,
                    'in_sample': in_sample,
                    'quality': quality
                })
        
        return pd.DataFrame(data_list)
    
    def generate_endogenous_exit(self) -> pd.DataFrame:
        """
        DGP with endogenous exit from administrative observation.
        
        Treatment causes some units to exit (e.g., policy causes firm closure,
        workers leave formal employment, municipalities merge).
        """
        n = self.config.n_units
        T = self.config.n_periods
        t_treat = self.config.treatment_period
        ate = self.config.true_ate
        sel = self.config.selection_strength
        
        data_list = []
        
        for i in range(n):
            alpha_i = np.random.normal(0, 1)
            treated = np.random.binomial(1, 0.5)
            
            # Track if unit has exited
            exited = False
            
            for t in range(T):
                delta_t = np.random.normal(0, 0.5)
                post = int(t >= t_treat)
                D = treated * post
                
                epsilon = np.random.normal(0, 1)
                Y_potential = alpha_i + delta_t + ate * D + epsilon
                
                # Exit probability: treated units with low outcomes more likely to exit
                if not exited and t >= t_treat and treated:
                    # Negative selection: low-outcome treated units exit
                    exit_prob = sel * (1 / (1 + np.exp(Y_potential)))
                    exited = np.random.binomial(1, exit_prob)
                
                in_sample = 0 if exited else 1
                
                data_list.append({
                    'unit': i,
                    'time': t,
                    'treated': treated,
                    'post': post,
                    'D': D,
                    'Y': Y_potential,
                    'in_sample': in_sample
                })
        
        return pd.DataFrame(data_list)
    
    def generate_composition_change(self) -> pd.DataFrame:
        """
        DGP where the composition of the administrative population changes over time.
        
        The "complete" administrative population at each time period represents
        different underlying populations (e.g., changing firm registries,
        evolving patent system eligibility).
        """
        n = self.config.n_units
        T = self.config.n_periods
        t_treat = self.config.treatment_period
        ate = self.config.true_ate
        comp = self.config.composition_effect
        
        data_list = []
        
        for i in range(n):
            alpha_i = np.random.normal(0, 1)
            treated = np.random.binomial(1, 0.5)
            
            # Cohort: when unit enters the population
            cohort = np.random.choice(T, p=np.ones(T)/T)
            
            # Cohort effect: later cohorts have different characteristics
            cohort_effect = comp * (cohort - T/2) / T
            
            for t in range(T):
                if t < cohort:
                    continue  # Unit not yet in population
                    
                delta_t = np.random.normal(0, 0.5)
                post = int(t >= t_treat)
                D = treated * post
                
                # Outcome depends on cohort (composition effect)
                epsilon = np.random.normal(0, 1)
                Y = alpha_i + delta_t + cohort_effect + ate * D + epsilon
                
                # Duration in sample affects exit probability
                duration = t - cohort
                exit_prob = 0.02 * duration  # Increasing exit hazard
                if np.random.binomial(1, min(exit_prob, 0.3)):
                    continue
                
                data_list.append({
                    'unit': i,
                    'time': t,
                    'treated': treated,
                    'post': post,
                    'D': D,
                    'Y': Y,
                    'in_sample': 1,
                    'cohort': cohort
                })
        
        return pd.DataFrame(data_list)
    
    def generate_boundary_change(self) -> pd.DataFrame:
        """
        DGP where administrative boundaries change over time.
        
        Simulates situations like municipal mergers/splits, changing firm 
        registration requirements, or evolving definitions of formal employment.
        """
        n = self.config.n_units
        T = self.config.n_periods
        t_treat = self.config.treatment_period
        ate = self.config.true_ate
        
        data_list = []
        
        # Some units merge at treatment time (simulating boundary changes)
        merge_pairs = [(2*i, 2*i+1) for i in range(n//4)]
        merged_units = set([u for pair in merge_pairs for u in pair])
        
        for i in range(n):
            alpha_i = np.random.normal(0, 1)
            treated = np.random.binomial(1, 0.5)
            
            for t in range(T):
                delta_t = np.random.normal(0, 0.5)
                post = int(t >= t_treat)
                D = treated * post
                
                epsilon = np.random.normal(0, 1)
                Y = alpha_i + delta_t + ate * D + epsilon
                
                # Handle mergers at treatment time
                if i in merged_units and t >= t_treat:
                    # Only keep the first unit in merged pairs
                    if i % 2 == 1:
                        continue
                    # Merged unit has combined outcome
                    Y = Y + np.random.normal(0, 0.5)
                
                data_list.append({
                    'unit': i,
                    'time': t,
                    'treated': treated,
                    'post': post,
                    'D': D,
                    'Y': Y,
                    'in_sample': 1
                })
        
        return pd.DataFrame(data_list)


class DiDEstimators:
    """
    Difference-in-Differences Estimators
    
    Implements both naive TWFE and more robust estimation approaches.
    """
    
    @staticmethod
    def naive_twfe(df: pd.DataFrame) -> Dict:
        """
        Naive Two-Way Fixed Effects estimator using within transformation.
        
        Y_it = alpha_i + delta_t + beta * D_it + epsilon_it
        
        This is the standard approach that may be biased with composition changes.
        Uses the within transformation to avoid large dummy matrices.
        """
        # Filter to observed sample
        df_obs = df[df['in_sample'] == 1].copy()
        
        if len(df_obs) < 10:
            return {'estimate': np.nan, 'se': np.nan, 't_stat': np.nan, 
                    'n_obs': len(df_obs), 'n_units': df_obs['unit'].nunique()}
        
        try:
            # Within transformation (demean by unit and time)
            # First demean by unit
            unit_means = df_obs.groupby('unit')[['Y', 'D']].transform('mean')
            df_obs['Y_demean_unit'] = df_obs['Y'] - unit_means['Y']
            df_obs['D_demean_unit'] = df_obs['D'] - unit_means['D']
            
            # Then demean by time
            time_means = df_obs.groupby('time')[['Y_demean_unit', 'D_demean_unit']].transform('mean')
            df_obs['Y_within'] = df_obs['Y_demean_unit'] - time_means['Y_demean_unit']
            df_obs['D_within'] = df_obs['D_demean_unit'] - time_means['D_demean_unit']
            
            # Add back overall means
            Y_within = df_obs['Y_within'].values
            D_within = df_obs['D_within'].values
            
            # OLS on within-transformed data
            # beta = Cov(D_within, Y_within) / Var(D_within)
            var_D = np.var(D_within)
            if var_D < 1e-10:
                return {'estimate': np.nan, 'se': np.nan, 't_stat': np.nan, 
                        'n_obs': len(df_obs), 'n_units': df_obs['unit'].nunique()}
            
            beta = np.cov(D_within, Y_within)[0, 1] / var_D
            
            # Residuals and standard error
            residuals = Y_within - beta * D_within
            n = len(df_obs)
            n_units = df_obs['unit'].nunique()
            n_times = df_obs['time'].nunique()
            dof = n - n_units - n_times  # Degrees of freedom
            
            if dof <= 0:
                dof = 1
            
            # Clustered standard error (by unit)
            cluster_resid = df_obs.groupby('unit').apply(
                lambda g: np.sum(g['D_within'].values * (g['Y_within'].values - beta * g['D_within'].values))
            ).values
            
            se = np.sqrt(np.sum(cluster_resid**2)) / (np.sum(D_within**2) + 1e-10)
            
            return {
                'estimate': beta,
                'se': se,
                't_stat': beta / se if se > 0 else np.nan,
                'n_obs': len(df_obs),
                'n_units': n_units
            }
        except Exception as e:
            return {'estimate': np.nan, 'se': np.nan, 't_stat': np.nan, 
                    'n_obs': len(df_obs), 'n_units': df_obs['unit'].nunique()}
    
    @staticmethod
    def simple_did(df: pd.DataFrame) -> Dict:
        """
        Simple 2x2 DiD estimator using group means.
        
        beta = (Y_treat_post - Y_treat_pre) - (Y_control_post - Y_control_pre)
        """
        df_obs = df[df['in_sample'] == 1].copy()
        
        # Calculate group means
        means = df_obs.groupby(['treated', 'post'])['Y'].agg(['mean', 'std', 'count'])
        
        try:
            y_11 = means.loc[(1, 1), 'mean']  # Treated, post
            y_10 = means.loc[(1, 0), 'mean']  # Treated, pre
            y_01 = means.loc[(0, 1), 'mean']  # Control, post
            y_00 = means.loc[(0, 0), 'mean']  # Control, pre
            
            estimate = (y_11 - y_10) - (y_01 - y_00)
            
            # Approximate SE using delta method
            n_11 = means.loc[(1, 1), 'count']
            n_10 = means.loc[(1, 0), 'count']
            n_01 = means.loc[(0, 1), 'count']
            n_00 = means.loc[(0, 0), 'count']
            
            var_11 = means.loc[(1, 1), 'std']**2 / n_11
            var_10 = means.loc[(1, 0), 'std']**2 / n_10
            var_01 = means.loc[(0, 1), 'std']**2 / n_01
            var_00 = means.loc[(0, 0), 'std']**2 / n_00
            
            se = np.sqrt(var_11 + var_10 + var_01 + var_00)
            
            return {
                'estimate': estimate,
                'se': se,
                't_stat': estimate / se if se > 0 else np.nan,
                'n_obs': len(df_obs)
            }
        except:
            return {'estimate': np.nan, 'se': np.nan, 't_stat': np.nan, 'n_obs': len(df_obs)}
    
    @staticmethod
    def balanced_panel_did(df: pd.DataFrame) -> Dict:
        """
        DiD estimated only on balanced panel (units observed in all periods).
        
        This addresses composition issues by restricting to stable sample.
        """
        df_obs = df[df['in_sample'] == 1].copy()
        
        # Find units observed in all periods
        periods_per_unit = df_obs.groupby('unit')['time'].nunique()
        max_periods = df_obs['time'].nunique()
        balanced_units = periods_per_unit[periods_per_unit == max_periods].index
        
        df_balanced = df_obs[df_obs['unit'].isin(balanced_units)]
        
        if len(df_balanced) == 0:
            return {'estimate': np.nan, 'se': np.nan, 't_stat': np.nan, 
                    'n_obs': 0, 'n_units': 0, 'pct_sample': 0}
        
        # Run simple DiD on balanced panel
        result = DiDEstimators.simple_did(df_balanced)
        result['n_units'] = len(balanced_units)
        result['pct_sample'] = len(balanced_units) / df_obs['unit'].nunique() * 100
        
        return result


class DiagnosticTools:
    """
    Diagnostic Tools for Assessing Administrative Data Validity
    
    These tools help researchers identify potential issues with using
    administratively complete data for causal inference.
    """
    
    @staticmethod
    def composition_stability_test(df: pd.DataFrame) -> Dict:
        """
        Test whether sample composition is stable over time.
        
        Examines if sample sizes vary systematically with treatment timing.
        """
        df_obs = df[df['in_sample'] == 1].copy()
        
        # Sample size by time period
        n_by_time = df_obs.groupby('time').size()
        
        # Split into pre and post treatment
        t_treat = df['time'][df['post'] == 1].min()
        n_pre = n_by_time[n_by_time.index < t_treat]
        n_post = n_by_time[n_by_time.index >= t_treat]
        
        # Test for difference in means
        t_stat, p_value = stats.ttest_ind(n_pre, n_post)
        
        # Coefficient of variation
        cv = n_by_time.std() / n_by_time.mean()
        
        return {
            'mean_n_pre': n_pre.mean(),
            'mean_n_post': n_post.mean(),
            'pct_change': (n_post.mean() - n_pre.mean()) / n_pre.mean() * 100,
            't_stat': t_stat,
            'p_value': p_value,
            'cv': cv,
            'stable': p_value > 0.05 and cv < 0.1
        }
    
    @staticmethod
    def entry_exit_analysis(df: pd.DataFrame) -> Dict:
        """
        Analyze entry and exit patterns relative to treatment.
        
        Identifies if units are entering/exiting systematically around treatment.
        """
        df_obs = df[df['in_sample'] == 1].copy()
        t_treat = df['time'][df['post'] == 1].min()
        
        # First and last observation per unit
        unit_spans = df_obs.groupby('unit')['time'].agg(['min', 'max'])
        
        # Entry analysis
        entries_pre = (unit_spans['min'] < t_treat).sum()
        entries_post = (unit_spans['min'] >= t_treat).sum()
        
        # Exit analysis
        max_time = df_obs['time'].max()
        exits_before_end = (unit_spans['max'] < max_time).sum()
        exits_around_treat = ((unit_spans['max'] >= t_treat - 2) & 
                             (unit_spans['max'] <= t_treat + 2)).sum()
        
        # Entry/exit by treatment status
        df_first = df_obs.groupby('unit').first()
        treated_entry_post = ((unit_spans['min'] >= t_treat) & 
                             (df_first['treated'] == 1)).sum()
        control_entry_post = ((unit_spans['min'] >= t_treat) & 
                             (df_first['treated'] == 0)).sum()
        
        return {
            'total_units': len(unit_spans),
            'entries_pre_treatment': entries_pre,
            'entries_post_treatment': entries_post,
            'exits_before_end': exits_before_end,
            'exits_around_treatment': exits_around_treat,
            'treated_entry_post': treated_entry_post,
            'control_entry_post': control_entry_post,
            'differential_entry': treated_entry_post - control_entry_post
        }
    
    @staticmethod
    def parallel_trends_test(df: pd.DataFrame) -> Dict:
        """
        Test for parallel pre-trends between treated and control groups.
        
        Estimates event-study coefficients and tests joint significance.
        """
        df_obs = df[df['in_sample'] == 1].copy()
        t_treat = df['time'][df['post'] == 1].min()
        
        # Create relative time variable
        df_obs['rel_time'] = df_obs['time'] - t_treat
        
        # Focus on pre-period
        df_pre = df_obs[df_obs['rel_time'] < 0].copy()
        
        if len(df_pre) == 0:
            return {'parallel_trends': None, 'p_value': None}
        
        # Estimate pre-trend differences
        pre_diffs = []
        for t in df_pre['rel_time'].unique():
            df_t = df_pre[df_pre['rel_time'] == t]
            treat_mean = df_t[df_t['treated'] == 1]['Y'].mean()
            control_mean = df_t[df_t['treated'] == 0]['Y'].mean()
            if not np.isnan(treat_mean) and not np.isnan(control_mean):
                pre_diffs.append(treat_mean - control_mean)
        
        if len(pre_diffs) < 2:
            return {'parallel_trends': None, 'p_value': None}
        
        # Test if pre-differences are constant (no differential trend)
        pre_diffs = np.array(pre_diffs)
        deviations = pre_diffs - pre_diffs.mean()
        
        # F-test for joint significance of deviations
        f_stat = np.sum(deviations**2) / (len(deviations) * np.var(deviations) + 1e-10)
        p_value = 1 - stats.f.cdf(f_stat, len(deviations)-1, len(deviations))
        
        return {
            'parallel_trends': p_value > 0.05,
            'p_value': p_value,
            'pre_trend_variation': np.std(pre_diffs),
            'mean_pre_diff': np.mean(pre_diffs)
        }
    
    @staticmethod
    def boundary_sensitivity_analysis(df: pd.DataFrame, 
                                      restrictions: List[str] = None) -> Dict:
        """
        Assess sensitivity of estimates to sample restrictions.
        
        Shows how results change under alternative definitions of the sample.
        """
        results = {}
        
        # Full sample
        results['full_sample'] = DiDEstimators.naive_twfe(df)
        
        # Balanced panel only
        results['balanced_panel'] = DiDEstimators.balanced_panel_did(df)
        
        # Excluding late entrants
        df_obs = df[df['in_sample'] == 1].copy()
        t_treat = df['time'][df['post'] == 1].min()
        early_units = df_obs[df_obs['time'] < t_treat]['unit'].unique()
        df_early = df[df['unit'].isin(early_units)]
        results['early_units_only'] = DiDEstimators.naive_twfe(df_early)
        
        # Excluding early exiters
        max_time = df_obs['time'].max()
        unit_last = df_obs.groupby('unit')['time'].max()
        survivors = unit_last[unit_last == max_time].index
        df_survivors = df[df['unit'].isin(survivors)]
        results['survivors_only'] = DiDEstimators.naive_twfe(df_survivors)
        
        # Calculate sensitivity metrics
        estimates = [r['estimate'] for r in results.values() if not np.isnan(r['estimate'])]
        if len(estimates) > 1:
            results['sensitivity'] = {
                'range': max(estimates) - min(estimates),
                'cv': np.std(estimates) / np.mean(estimates) if np.mean(estimates) != 0 else np.nan,
                'robust': (max(estimates) - min(estimates)) < 0.5 * np.mean(np.abs(estimates))
            }
        
        return results


def run_simulation(config: SimulationConfig, dgp_name: str, n_sims: int = 100, base_seed: int = 42) -> Dict:
    """
    Run Monte Carlo simulation for a given DGP.
    
    Returns distribution of estimates and diagnostic results.
    """
    dgp = AdministrativeDataDGP(config)
    
    # Select DGP
    dgp_methods = {
        'baseline': dgp.generate_baseline_panel,
        'endogenous_entry': dgp.generate_endogenous_entry,
        'endogenous_exit': dgp.generate_endogenous_exit,
        'composition_change': dgp.generate_composition_change,
        'boundary_change': dgp.generate_boundary_change
    }
    
    generate_data = dgp_methods[dgp_name]
    
    # Storage for results
    twfe_estimates = []
    simple_did_estimates = []
    balanced_estimates = []
    composition_tests = []
    parallel_tests = []
    
    for sim in range(n_sims):
        np.random.seed(base_seed + sim)
        
        # Generate data
        df = generate_data()
        
        # Estimate
        twfe_result = DiDEstimators.naive_twfe(df)
        simple_result = DiDEstimators.simple_did(df)
        balanced_result = DiDEstimators.balanced_panel_did(df)
        
        twfe_estimates.append(twfe_result['estimate'])
        simple_did_estimates.append(simple_result['estimate'])
        balanced_estimates.append(balanced_result['estimate'])
        
        # Diagnostics
        comp_test = DiagnosticTools.composition_stability_test(df)
        par_test = DiagnosticTools.parallel_trends_test(df)
        
        composition_tests.append(comp_test['stable'] if comp_test['stable'] is not None else False)
        parallel_tests.append(par_test['parallel_trends'] if par_test['parallel_trends'] is not None else False)
    
    # Compile results
    twfe_estimates = np.array([e for e in twfe_estimates if not np.isnan(e)])
    simple_did_estimates = np.array([e for e in simple_did_estimates if not np.isnan(e)])
    balanced_estimates = np.array([e for e in balanced_estimates if not np.isnan(e)])
    
    return {
        'dgp': dgp_name,
        'true_ate': config.true_ate,
        'twfe': {
            'mean': np.mean(twfe_estimates) if len(twfe_estimates) > 0 else np.nan,
            'std': np.std(twfe_estimates) if len(twfe_estimates) > 0 else np.nan,
            'bias': np.mean(twfe_estimates) - config.true_ate if len(twfe_estimates) > 0 else np.nan,
            'rmse': np.sqrt(np.mean((twfe_estimates - config.true_ate)**2)) if len(twfe_estimates) > 0 else np.nan,
            'coverage_95': np.mean(np.abs(twfe_estimates - config.true_ate) < 1.96 * np.std(twfe_estimates)) if len(twfe_estimates) > 0 else np.nan
        },
        'simple_did': {
            'mean': np.mean(simple_did_estimates) if len(simple_did_estimates) > 0 else np.nan,
            'std': np.std(simple_did_estimates) if len(simple_did_estimates) > 0 else np.nan,
            'bias': np.mean(simple_did_estimates) - config.true_ate if len(simple_did_estimates) > 0 else np.nan,
            'rmse': np.sqrt(np.mean((simple_did_estimates - config.true_ate)**2)) if len(simple_did_estimates) > 0 else np.nan
        },
        'balanced_panel': {
            'mean': np.mean(balanced_estimates) if len(balanced_estimates) > 0 else np.nan,
            'std': np.std(balanced_estimates) if len(balanced_estimates) > 0 else np.nan,
            'bias': np.mean(balanced_estimates) - config.true_ate if len(balanced_estimates) > 0 else np.nan,
            'rmse': np.sqrt(np.mean((balanced_estimates - config.true_ate)**2)) if len(balanced_estimates) > 0 else np.nan
        },
        'diagnostics': {
            'composition_stable_pct': np.mean(composition_tests) * 100,
            'parallel_trends_pct': np.mean(parallel_tests) * 100
        },
        'estimates_raw': {
            'twfe': twfe_estimates.tolist(),
            'simple_did': simple_did_estimates.tolist(),
            'balanced': balanced_estimates.tolist()
        }
    }


def run(out_dir: str, dgp_type: str, seed_offset: int):
    """
    Main run function for a single DGP configuration.
    """
    os.makedirs(out_dir, exist_ok=True)
    
    # Configuration
    config = SimulationConfig(
        n_units=500,
        n_periods=20,
        treatment_period=10,
        true_ate=0.5,
        selection_strength=0.3,
        composition_effect=0.2
    )
    
    base_seed = 42 + seed_offset * 1000
    
    # Run simulation
    results = run_simulation(config, dgp_type, n_sims=100, base_seed=base_seed)
    
    # Save results
    with open(os.path.join(out_dir, f"final_info_{dgp_type}_{seed_offset}.json"), "w") as f:
        # Convert numpy arrays to lists for JSON serialization
        results_serializable = {k: v for k, v in results.items() if k != 'estimates_raw'}
        json.dump(results_serializable, f, indent=2)
    
    # Also save raw estimates for plotting
    np.savez(
        os.path.join(out_dir, f"estimates_{dgp_type}_{seed_offset}.npz"),
        twfe=results['estimates_raw']['twfe'],
        simple_did=results['estimates_raw']['simple_did'],
        balanced=results['estimates_raw']['balanced'],
        true_ate=config.true_ate
    )
    
    print(f"DGP: {dgp_type}")
    print(f"  True ATE: {config.true_ate}")
    print(f"  TWFE Bias: {results['twfe']['bias']:.4f}")
    print(f"  TWFE RMSE: {results['twfe']['rmse']:.4f}")
    print(f"  Balanced Panel Bias: {results['balanced_panel']['bias']:.4f}")
    print(f"  Composition Stable: {results['diagnostics']['composition_stable_pct']:.1f}%")
    
    return results


# Parse arguments
parser = argparse.ArgumentParser(description="Run econometric simulation experiment")
parser.add_argument("--out_dir", type=str, default="run_0", help="Output directory")
args = parser.parse_args()


if __name__ == "__main__":
    # DGPs to test
    dgp_types = [
        'baseline',
        'endogenous_entry', 
        'endogenous_exit',
        'composition_change',
        'boundary_change'
    ]
    
    # Number of seeds per DGP
    num_seeds = {dgp: 3 for dgp in dgp_types}
    
    out_dir = args.out_dir
    all_results = {}
    final_infos = {}
    
    for dgp_type in dgp_types:
        final_info_list = []
        for seed_offset in range(num_seeds[dgp_type]):
            print(f"\nRunning {dgp_type} with seed offset {seed_offset}")
            result = run(out_dir, dgp_type, seed_offset)
            all_results[f"{dgp_type}_{seed_offset}"] = result
            final_info_list.append({
                'twfe_bias': result['twfe']['bias'],
                'twfe_rmse': result['twfe']['rmse'],
                'balanced_bias': result['balanced_panel']['bias'],
                'balanced_rmse': result['balanced_panel']['rmse'],
                'composition_stable_pct': result['diagnostics']['composition_stable_pct']
            })
        
        # Aggregate across seeds
        final_info_dict = {
            k: [d[k] for d in final_info_list] for k in final_info_list[0].keys()
        }
        means = {f"{k}_mean": np.mean(v) for k, v in final_info_dict.items()}
        stderrs = {
            f"{k}_stderr": np.std(v) / np.sqrt(len(v)) for k, v in final_info_dict.items()
        }
        final_infos[dgp_type] = {
            "means": means,
            "stderrs": stderrs,
            "final_info_dict": final_info_dict,
        }
    
    # Save final aggregated results
    with open(os.path.join(out_dir, "final_info.json"), "w") as f:
        json.dump(final_infos, f, indent=2)
    
    with open(os.path.join(out_dir, "all_results.json"), "w") as f:
        json.dump(all_results, f, indent=2)
    
    print("\n" + "="*60)
    print("SUMMARY OF RESULTS")
    print("="*60)
    for dgp_type in dgp_types:
        info = final_infos[dgp_type]['means']
        print(f"\n{dgp_type.upper()}")
        print(f"  TWFE Bias: {info['twfe_bias_mean']:.4f} (RMSE: {info['twfe_rmse_mean']:.4f})")
        print(f"  Balanced Bias: {info['balanced_bias_mean']:.4f} (RMSE: {info['balanced_rmse_mean']:.4f})")
        print(f"  Composition Stable: {info['composition_stable_pct_mean']:.1f}%")
