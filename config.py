"""
Configuration file for US Tariff Policy Analysis Project
"""
import os
from pathlib import Path

# Project Paths
PROJECT_ROOT = Path(__file__).parent
DATA_DIR = PROJECT_ROOT / "Tariff Data"
KAGGLE_DATA = DATA_DIR / "kaggle" / "Tariff Calculations plus Population.csv"
PROCESSED_DIR = PROJECT_ROOT / "Data_Processed"
FIGURES_DIR = PROJECT_ROOT / "Figures"
REPORTS_DIR = PROJECT_ROOT / "Reports"
ANALYSIS_DIR = PROJECT_ROOT / "Analysis"
MODELS_DIR = PROJECT_ROOT / "Models"

# Create directories if not exist
for dir_path in [PROCESSED_DIR, FIGURES_DIR, REPORTS_DIR, ANALYSIS_DIR, MODELS_DIR]:
    dir_path.mkdir(exist_ok=True)

# Figure subdirectories for each question
Q1_FIG_DIR = FIGURES_DIR / "Q1_Soybean"
Q2_FIG_DIR = FIGURES_DIR / "Q2_Automobile"
Q3_FIG_DIR = FIGURES_DIR / "Q3_Semiconductor"
Q4_FIG_DIR = FIGURES_DIR / "Q4_Revenue"
Q5_FIG_DIR = FIGURES_DIR / "Q5_Macroeconomic"

for fig_dir in [Q1_FIG_DIR, Q2_FIG_DIR, Q3_FIG_DIR, Q4_FIG_DIR, Q5_FIG_DIR]:
    fig_dir.mkdir(exist_ok=True)

# Visualization Settings
VIZ_CONFIG = {
    'style': 'seaborn-v0_8-darkgrid',
    'context': 'paper',
    'palette': 'viridis',
    'font_family': 'Times New Roman',
    'figure_dpi': 300,
    'figure_format': 'png',
    'default_figsize': (12, 8),
}

# Country Codes and Names
MAJOR_EXPORTERS = {
    'soybean': ['United States', 'Brazil', 'Argentina'],
    'automobile': ['Japan', 'Germany', 'South Korea', 'Mexico', 'Canada'],
    'semiconductor': ['Taiwan', 'South Korea', 'China', 'Japan', 'Netherlands'],
}

MAJOR_IMPORTERS = {
    'soybean': ['China', 'European Union', 'Mexico'],
    'automobile': ['United States', 'China', 'Germany'],
    'semiconductor': ['United States', 'China', 'European Union'],
}

# Economic Parameters (Initial Estimates)
ELASTICITY_PARAMS = {
    'soybean_substitution': 3.5,  # Armington elasticity
    'soybean_demand': -0.4,  # Price elasticity of demand
    'auto_price': -1.2,
    'chip_price': -0.8,
}

# Tariff Scenarios
TARIFF_SCENARIOS = {
    'baseline_2024': 0.0244,  # 2.44%
    'trump_2025_baseline': 0.10,  # 10% baseline
    'trump_2025_china': 0.34,  # 34% on China (mid-point of 11-50%)
    'trump_2025_high': 0.2011,  # 20.11% weighted average
}

# Simulation Parameters
SIMULATION_CONFIG = {
    'monte_carlo_runs': 10000,
    'bootstrap_samples': 5000,
    'forecast_horizon': 48,  # months
    'random_seed': 42,
}

# Model Parameters
MODEL_CONFIG = {
    'test_size': 0.2,
    'cv_folds': 5,
    'max_iter': 10000,
    'early_stopping': True,
}

# Colors for consistent visualization
COUNTRY_COLORS = {
    'China': '#E63946',
    'United States': '#1D3557',
    'Brazil': '#2A9D8F',
    'Argentina': '#E9C46A',
    'Japan': '#F4A261',
    'Germany': '#264653',
    'Mexico': '#E76F51',
    'Canada': '#8AB17D',
    'South Korea': '#457B9D',
    'Taiwan': '#A8DADC',
}

# Sector-specific settings
SECTOR_CONFIG = {
    'soybean': {
        'hs_codes': ['1201'],  # Soybeans HS Code
        'unit': 'million tons',
        'value_unit': 'billion USD',
    },
    'automobile': {
        'hs_codes': ['8703', '8704'],  # Passenger cars and Motor vehicles
        'unit': 'thousand units',
        'value_unit': 'billion USD',
    },
    'semiconductor': {
        'hs_codes': ['8542'],  # Electronic integrated circuits
        'unit': 'million units',
        'value_unit': 'billion USD',
        'tiers': ['high-end', 'mid-end', 'low-end'],
    },
}

# SwanLab Configuration (if using)
SWANLAB_CONFIG = {
    'project_name': 'US-Tariff-Policy-Analysis',
    'experiment_name': 'baseline',
    'log_interval': 100,
}

print(f"✅ Configuration loaded successfully")
print(f"📁 Project Root: {PROJECT_ROOT}")
print(f"📊 Data Directory: {DATA_DIR}")
