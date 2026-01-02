"""
Visualization for Administrative Completeness and Causal Inference Validity Experiments

Generates plots showing:
1. Bias across different DGPs
2. Distribution of estimates vs true ATE
3. Diagnostic tool performance
4. Sensitivity analysis results
"""

import os
import json
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from pathlib import Path

# Style settings
plt.style.use('seaborn-v0_8-whitegrid')
plt.rcParams['font.family'] = 'serif'
plt.rcParams['font.size'] = 11
plt.rcParams['axes.labelsize'] = 12
plt.rcParams['axes.titlesize'] = 13
plt.rcParams['legend.fontsize'] = 10
plt.rcParams['figure.figsize'] = (10, 6)

# Labels for runs - MODIFY THIS for your experiments
labels = {
    "run_0": "Baseline",
}

# DGP display names
dgp_names = {
    'baseline': 'No Selection\n(Ideal Case)',
    'endogenous_entry': 'Endogenous\nEntry',
    'endogenous_exit': 'Endogenous\nExit',
    'composition_change': 'Composition\nChange',
    'boundary_change': 'Boundary\nChange'
}

# Color scheme
colors = {
    'twfe': '#2ecc71',      # Green
    'simple_did': '#3498db', # Blue  
    'balanced': '#e74c3c',   # Red
    'true': '#2c3e50'        # Dark gray
}


def load_results(run_dir: str) -> dict:
    """Load results from a run directory."""
    results_path = os.path.join(run_dir, "final_info.json")
    if os.path.exists(results_path):
        with open(results_path, 'r') as f:
            return json.load(f)
    return None


def load_all_results(run_dir: str) -> dict:
    """Load detailed results including raw estimates."""
    results_path = os.path.join(run_dir, "all_results.json")
    if os.path.exists(results_path):
        with open(results_path, 'r') as f:
            return json.load(f)
    return None


def plot_bias_comparison(results: dict, save_path: str):
    """
    Plot bias comparison across DGPs for different estimators.
    
    This is the key figure showing that naive TWFE is biased when
    administrative completeness != population validity.
    """
    fig, ax = plt.subplots(figsize=(12, 7))
    
    dgps = list(results.keys())
    x = np.arange(len(dgps))
    width = 0.25
    
    # Extract biases
    twfe_bias = [results[dgp]['means']['twfe_bias_mean'] for dgp in dgps]
    balanced_bias = [results[dgp]['means']['balanced_bias_mean'] for dgp in dgps]
    
    # Error bars (standard errors)
    twfe_err = [results[dgp]['stderrs']['twfe_bias_stderr'] for dgp in dgps]
    balanced_err = [results[dgp]['stderrs']['balanced_bias_stderr'] for dgp in dgps]
    
    # Plot bars
    bars1 = ax.bar(x - width/2, twfe_bias, width, label='Naive TWFE', 
                   color=colors['twfe'], yerr=twfe_err, capsize=5, alpha=0.8)
    bars2 = ax.bar(x + width/2, balanced_bias, width, label='Balanced Panel DiD',
                   color=colors['balanced'], yerr=balanced_err, capsize=5, alpha=0.8)
    
    # Add horizontal line at zero (no bias)
    ax.axhline(y=0, color=colors['true'], linestyle='--', linewidth=2, label='No Bias')
    
    # Labels and formatting
    ax.set_xlabel('Data Generating Process', fontsize=12)
    ax.set_ylabel('Bias (Estimate - True ATE)', fontsize=12)
    ax.set_title('Estimator Bias Across Different Administrative Data Selection Mechanisms', 
                 fontsize=14, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels([dgp_names.get(dgp, dgp) for dgp in dgps])
    ax.legend(loc='upper right')
    
    # Add value labels on bars
    for bar, val in zip(bars1, twfe_bias):
        height = bar.get_height()
        ax.annotate(f'{val:.3f}',
                   xy=(bar.get_x() + bar.get_width()/2, height),
                   xytext=(0, 3 if height >= 0 else -15),
                   textcoords="offset points",
                   ha='center', va='bottom' if height >= 0 else 'top',
                   fontsize=9)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved: {save_path}")


def plot_rmse_comparison(results: dict, save_path: str):
    """
    Plot RMSE comparison across DGPs.
    """
    fig, ax = plt.subplots(figsize=(12, 7))
    
    dgps = list(results.keys())
    x = np.arange(len(dgps))
    width = 0.25
    
    twfe_rmse = [results[dgp]['means']['twfe_rmse_mean'] for dgp in dgps]
    balanced_rmse = [results[dgp]['means']['balanced_rmse_mean'] for dgp in dgps]
    
    bars1 = ax.bar(x - width/2, twfe_rmse, width, label='Naive TWFE',
                   color=colors['twfe'], alpha=0.8)
    bars2 = ax.bar(x + width/2, balanced_rmse, width, label='Balanced Panel DiD',
                   color=colors['balanced'], alpha=0.8)
    
    ax.set_xlabel('Data Generating Process', fontsize=12)
    ax.set_ylabel('Root Mean Squared Error', fontsize=12)
    ax.set_title('Estimator RMSE Across Different Selection Mechanisms', 
                 fontsize=14, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels([dgp_names.get(dgp, dgp) for dgp in dgps])
    ax.legend(loc='upper right')
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved: {save_path}")


def plot_diagnostic_performance(results: dict, save_path: str):
    """
    Plot diagnostic tool performance across DGPs.
    
    Shows whether the composition stability test correctly identifies
    problematic cases.
    """
    fig, ax = plt.subplots(figsize=(10, 6))
    
    dgps = list(results.keys())
    x = np.arange(len(dgps))
    
    # Composition stability percentage
    comp_stable = [results[dgp]['means']['composition_stable_pct_mean'] for dgp in dgps]
    
    # Color bars based on whether DGP has selection issues
    bar_colors = [colors['twfe'] if dgp == 'baseline' else colors['balanced'] for dgp in dgps]
    
    bars = ax.bar(x, comp_stable, color=bar_colors, alpha=0.8, edgecolor='black')
    
    # Add threshold line at 50%
    ax.axhline(y=50, color='red', linestyle='--', linewidth=2, 
               label='Detection Threshold')
    
    ax.set_xlabel('Data Generating Process', fontsize=12)
    ax.set_ylabel('% Simulations Passing Composition Stability Test', fontsize=12)
    ax.set_title('Diagnostic Tool Performance: Detecting Selection Issues', 
                 fontsize=14, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels([dgp_names.get(dgp, dgp) for dgp in dgps])
    ax.set_ylim(0, 105)
    ax.legend()
    
    # Add interpretation text
    ax.text(0.02, 0.98, 'Higher = More simulations appear stable\n(Baseline should be high, others low)', 
            transform=ax.transAxes, fontsize=9, verticalalignment='top',
            bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved: {save_path}")


def plot_estimate_distributions(run_dir: str, save_path: str):
    """
    Plot distribution of estimates for each DGP.
    
    Shows how estimates are distributed relative to true ATE.
    """
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    axes = axes.flatten()
    
    dgp_types = ['baseline', 'endogenous_entry', 'endogenous_exit', 
                 'composition_change', 'boundary_change']
    
    for idx, dgp in enumerate(dgp_types):
        ax = axes[idx]
        
        # Try to load raw estimates
        npz_path = os.path.join(run_dir, f"estimates_{dgp}_0.npz")
        if os.path.exists(npz_path):
            data = np.load(npz_path)
            twfe_est = data['twfe']
            balanced_est = data['balanced']
            true_ate = float(data['true_ate'])
            
            # Plot histograms
            ax.hist(twfe_est, bins=20, alpha=0.6, color=colors['twfe'], 
                   label='TWFE', density=True)
            ax.hist(balanced_est, bins=20, alpha=0.6, color=colors['balanced'],
                   label='Balanced', density=True)
            
            # True ATE line
            ax.axvline(x=true_ate, color=colors['true'], linestyle='--', 
                      linewidth=2, label=f'True ATE = {true_ate}')
            
            # Mean estimate lines
            ax.axvline(x=np.mean(twfe_est), color=colors['twfe'], 
                      linestyle=':', linewidth=2)
            ax.axvline(x=np.mean(balanced_est), color=colors['balanced'],
                      linestyle=':', linewidth=2)
        
        ax.set_title(dgp_names.get(dgp, dgp), fontsize=11)
        ax.set_xlabel('Estimate')
        ax.set_ylabel('Density')
        if idx == 0:
            ax.legend(loc='upper right', fontsize=8)
    
    # Hide extra subplot
    axes[5].axis('off')
    
    fig.suptitle('Distribution of Estimates Across Monte Carlo Simulations', 
                 fontsize=14, fontweight='bold', y=1.02)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved: {save_path}")


def plot_selection_strength_sensitivity(save_path: str):
    """
    Plot sensitivity of bias to selection strength parameter.
    
    This shows how bias increases with stronger selection.
    """
    from experiment import SimulationConfig, run_simulation
    
    fig, ax = plt.subplots(figsize=(10, 6))
    
    selection_strengths = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5]
    twfe_biases = []
    balanced_biases = []
    
    for sel in selection_strengths:
        config = SimulationConfig(
            n_units=300,
            n_periods=20,
            treatment_period=10,
            true_ate=0.5,
            selection_strength=sel,
            composition_effect=0.2
        )
        
        # Run fewer simulations for this sensitivity analysis
        results = run_simulation(config, 'endogenous_entry', n_sims=50)
        twfe_biases.append(results['twfe']['bias'])
        balanced_biases.append(results['balanced_panel']['bias'])
    
    ax.plot(selection_strengths, twfe_biases, 'o-', color=colors['twfe'],
            linewidth=2, markersize=8, label='Naive TWFE')
    ax.plot(selection_strengths, balanced_biases, 's-', color=colors['balanced'],
            linewidth=2, markersize=8, label='Balanced Panel DiD')
    ax.axhline(y=0, color=colors['true'], linestyle='--', linewidth=2, label='No Bias')
    
    ax.set_xlabel('Selection Strength Parameter', fontsize=12)
    ax.set_ylabel('Bias', fontsize=12)
    ax.set_title('Sensitivity of Estimator Bias to Selection Intensity\n(Endogenous Entry DGP)',
                 fontsize=14, fontweight='bold')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved: {save_path}")


def plot_summary_table(results: dict, save_path: str):
    """
    Create a summary table figure showing key results.
    """
    fig, ax = plt.subplots(figsize=(14, 8))
    ax.axis('off')
    
    # Prepare table data
    dgps = list(results.keys())
    
    columns = ['DGP', 'TWFE Bias', 'TWFE RMSE', 'Balanced Bias', 'Balanced RMSE', 
               'Comp. Stable %']
    
    table_data = []
    for dgp in dgps:
        row = [
            dgp_names.get(dgp, dgp).replace('\n', ' '),
            f"{results[dgp]['means']['twfe_bias_mean']:.4f}",
            f"{results[dgp]['means']['twfe_rmse_mean']:.4f}",
            f"{results[dgp]['means']['balanced_bias_mean']:.4f}",
            f"{results[dgp]['means']['balanced_rmse_mean']:.4f}",
            f"{results[dgp]['means']['composition_stable_pct_mean']:.1f}%"
        ]
        table_data.append(row)
    
    table = ax.table(
        cellText=table_data,
        colLabels=columns,
        cellLoc='center',
        loc='center',
        colColours=['lightsteelblue'] * len(columns)
    )
    
    table.auto_set_font_size(False)
    table.set_fontsize(11)
    table.scale(1.2, 1.8)
    
    # Color cells based on bias magnitude
    for i, row in enumerate(table_data):
        twfe_bias = float(row[1])
        balanced_bias = float(row[3])
        
        # Highlight high bias cells
        if abs(twfe_bias) > 0.05:
            table[(i+1, 1)].set_facecolor('#ffcccc')
        else:
            table[(i+1, 1)].set_facecolor('#ccffcc')
            
        if abs(balanced_bias) > 0.05:
            table[(i+1, 3)].set_facecolor('#ffcccc')
        else:
            table[(i+1, 3)].set_facecolor('#ccffcc')
    
    ax.set_title('Summary of Simulation Results\nAdministrative Completeness vs. Causal Validity',
                 fontsize=14, fontweight='bold', pad=20)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved: {save_path}")


def plot_conceptual_diagram(save_path: str):
    """
    Create a conceptual diagram illustrating the key distinction between
    administrative completeness and population validity.
    """
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    
    # Left panel: Administrative completeness
    ax1 = axes[0]
    ax1.set_xlim(0, 10)
    ax1.set_ylim(0, 10)
    
    # Draw administrative boundary
    admin_rect = plt.Rectangle((1, 1), 8, 8, fill=False, edgecolor='blue', 
                                linewidth=3, linestyle='-')
    ax1.add_patch(admin_rect)
    
    # Draw units inside (observed)
    np.random.seed(42)
    x_in = np.random.uniform(1.5, 8.5, 30)
    y_in = np.random.uniform(1.5, 8.5, 30)
    ax1.scatter(x_in, y_in, s=100, c='blue', alpha=0.6, label='Observed Units')
    
    # Draw units outside (unobserved)
    x_out = np.random.uniform(0.2, 0.8, 5).tolist() + np.random.uniform(9.2, 9.8, 5).tolist()
    y_out = np.random.uniform(1, 9, 10).tolist()
    ax1.scatter(x_out, y_out, s=100, c='red', alpha=0.6, marker='x', 
               linewidths=2, label='Unobserved Units')
    
    ax1.set_title('Administrative Completeness\n"All units in the registry"', 
                  fontsize=12, fontweight='bold')
    ax1.set_xlabel('Administrative Boundary', fontsize=10)
    ax1.legend(loc='lower right')
    ax1.axis('off')
    
    # Right panel: Target population for causal inference
    ax2 = axes[1]
    ax2.set_xlim(0, 10)
    ax2.set_ylim(0, 10)
    
    # Draw true causal population (larger)
    from matplotlib.patches import Ellipse
    ellipse = Ellipse((5, 5), 9, 8, fill=False, edgecolor='green', 
                      linewidth=3, linestyle='--')
    ax2.add_patch(ellipse)
    
    # Draw administrative boundary (smaller, shifted)
    admin_rect2 = plt.Rectangle((2, 2), 5, 5, fill=False, edgecolor='blue',
                                 linewidth=3, linestyle='-')
    ax2.add_patch(admin_rect2)
    
    # Units
    x_both = np.random.uniform(2.5, 6.5, 20)
    y_both = np.random.uniform(2.5, 6.5, 20)
    ax2.scatter(x_both, y_both, s=100, c='blue', alpha=0.6, label='Observed (in both)')
    
    x_causal_only = np.random.uniform(0.8, 1.8, 8).tolist() + np.random.uniform(7.2, 9, 8).tolist()
    y_causal_only = np.random.uniform(1.5, 8.5, 16).tolist()
    ax2.scatter(x_causal_only, y_causal_only, s=100, c='green', alpha=0.6,
               marker='^', label='Target population only')
    
    ax2.set_title('Target Population for Causal Inference\n"All units where causal mechanism applies"',
                  fontsize=12, fontweight='bold')
    ax2.legend(loc='lower right')
    ax2.axis('off')
    
    # Add annotations
    ax1.annotate('Selection\ninto registry', xy=(0.5, 5), fontsize=10, ha='center',
                bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))
    ax2.annotate('Causal\nmechanism\nscope', xy=(9, 5), fontsize=10, ha='center',
                bbox=dict(boxstyle='round', facecolor='lightgreen', alpha=0.8))
    
    fig.suptitle('Administrative Completeness ≠ Population Validity for Causal Inference',
                 fontsize=14, fontweight='bold', y=1.02)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved: {save_path}")


if __name__ == "__main__":
    # Find all run directories
    run_dirs = [d for d in os.listdir('.') if d.startswith('run_')]
    
    if not run_dirs:
        print("No run directories found. Running with run_0 as default.")
        run_dirs = ['run_0']
    
    # Use the first run directory for main plots
    main_run = run_dirs[0]
    
    # Load results
    results = load_results(main_run)
    all_results = load_all_results(main_run)
    
    if results is None:
        print(f"No results found in {main_run}. Please run experiment.py first.")
    else:
        # Generate all plots
        print("\nGenerating plots...")
        
        # Main comparison plots
        plot_bias_comparison(results, "bias_comparison.png")
        plot_rmse_comparison(results, "rmse_comparison.png")
        plot_diagnostic_performance(results, "diagnostic_performance.png")
        
        # Distribution plots
        plot_estimate_distributions(main_run, "estimate_distributions.png")
        
        # Summary table
        plot_summary_table(results, "summary_table.png")
        
        # Conceptual diagram
        plot_conceptual_diagram("conceptual_diagram.png")
        
        # Sensitivity analysis (if time permits)
        try:
            print("\nRunning sensitivity analysis (this may take a moment)...")
            plot_selection_strength_sensitivity("sensitivity_analysis.png")
        except Exception as e:
            print(f"Skipping sensitivity analysis: {e}")
        
        print("\nAll plots generated successfully!")
