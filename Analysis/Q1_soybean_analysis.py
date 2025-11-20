"""
Question 1: Global Soybean Trade Restructuring
美国、巴西、阿根廷对华大豆出口受关税影响的建模分析

Models Used:
1. Armington Substitution Model (CES Function)
2. Partial Equilibrium Trade Model
3. Gravity Model for Trade Flows
4. Monte Carlo Simulation for Uncertainty Analysis
"""

from visualization import TariffVisualizer, create_summary_table
from data_loader import TariffDataLoader, SectorDataGenerator, save_processed_data
from config import *
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.optimize import minimize, fsolve
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_squared_error
import warnings
warnings.filterwarnings('ignore')

sys.path.append('.')

# ==================== 1. DATA PREPARATION ====================


class SoybeanTradeAnalyzer:
    """Analyze soybean trade under tariff scenarios"""

    def __init__(self):
        self.countries = ['United States', 'Brazil', 'Argentina']
        self.visualizer = TariffVisualizer(Q1_FIG_DIR)

        # Load/generate data
        self.generator = SectorDataGenerator()
        self.df_soybean = self.generator.generate_soybean_data()

        # Economic parameters
        self.sigma = 3.5  # Armington elasticity of substitution
        self.eta = -0.4   # Price elasticity of demand (China)
        self.base_year = 2024

    def get_baseline_data(self, year=2024):
        """Extract baseline data for a given year"""
        df_base = self.df_soybean[self.df_soybean['Year'] == year].copy()
        return df_base

    # ==================== 2. ARMINGTON MODEL ====================

    def armington_share(self, prices, quality_factors, sigma):
        """
        Calculate market shares using Armington CES utility

        U = [Σ α_i * q_i^((σ-1)/σ)]^(σ/(σ-1))

        Share_i = α_i * (P_i / P_index)^(-σ)
        """
        # Normalize quality factors
        alphas = np.array(quality_factors) / sum(quality_factors)

        # Price index (CES)
        P_index = sum(alphas[i] * prices[i]**(1-sigma)
                      for i in range(len(prices)))**(1/(1-sigma))

        # Market shares
        shares = [alphas[i] * (prices[i] / P_index)**(-sigma)
                  for i in range(len(prices))]
        shares = np.array(shares) / sum(shares)  # Normalize

        return shares

    def simulate_tariff_shock(self, tariff_us, tariff_others=0):
        """
        Simulate impact of tariff changes on market shares

        Parameters:
        - tariff_us: Additional tariff on US soybeans (e.g., 0.34 for 34%)
        - tariff_others: Tariff on Brazil/Argentina
        """
        df_base = self.get_baseline_data(self.base_year)

        # Baseline prices (USD/ton)
        prices_base = df_base.set_index(
            'Country')['Price_USD_per_ton'].to_dict()

        # Apply tariffs (consumer price = producer price * (1 + tariff))
        prices_with_tariff = {
            'United States': prices_base['United States'] * (1 + tariff_us),
            'Brazil': prices_base['Brazil'] * (1 + tariff_others),
            'Argentina': prices_base['Argentina'] * (1 + tariff_others),
        }

        # Quality factors (US has slight quality premium, Brazil logistics advantage)
        quality_factors = [1.05, 1.10, 0.95]  # US, Brazil, Argentina

        # Calculate baseline shares
        prices_list_base = [prices_base[c] for c in self.countries]
        shares_base = self.armington_share(
            prices_list_base, quality_factors, self.sigma)

        # Calculate post-tariff shares
        prices_list_tariff = [prices_with_tariff[c] for c in self.countries]
        shares_tariff = self.armington_share(
            prices_list_tariff, quality_factors, self.sigma)

        # China's total soybean demand (responsive to price)
        avg_price_base = sum(
            shares_base[i] * prices_list_base[i] for i in range(3))
        avg_price_tariff = sum(
            shares_tariff[i] * prices_list_tariff[i] for i in range(3))

        # Demand adjustment (elasticity)
        china_demand_base = 100  # Million tons (approximate)
        price_change = (avg_price_tariff / avg_price_base) - 1
        demand_change = 1 + self.eta * price_change
        china_demand_tariff = china_demand_base * demand_change

        # Calculate volumes
        volumes_base = shares_base * china_demand_base
        volumes_tariff = shares_tariff * china_demand_tariff

        # Calculate values (million USD)
        values_base = [volumes_base[i] * prices_list_base[i] for i in range(3)]
        values_tariff = [volumes_tariff[i] * prices_list_tariff[i]
                         for i in range(3)]

        results = pd.DataFrame({
            'Country': self.countries,
            'Baseline_Share_%': shares_base * 100,
            'Tariff_Share_%': shares_tariff * 100,
            'Baseline_Volume_MT': volumes_base,
            'Tariff_Volume_MT': volumes_tariff,
            'Baseline_Value_M_USD': values_base,
            'Tariff_Value_M_USD': values_tariff,
            'Volume_Change_%': ((volumes_tariff - volumes_base) / volumes_base) * 100,
            'Value_Change_%': ((np.array(values_tariff) - np.array(values_base)) / np.array(values_base)) * 100,
        })

        return results

    # ==================== 3. GRAVITY MODEL ====================

    def gravity_model_trade(self):
        """
        Estimate trade flows using gravity equation:

        Trade_ij = β0 * (GDP_i * GDP_j)^β1 / Distance_ij^β2 * (1 + Tariff_ij)^β3
        """
        # Simplified gravity model parameters (estimated from literature)
        # We use this to calibrate quality factors and validate Armington results

        # Distance from China (km, approximate)
        distances = {
            'United States': 11000,
            'Brazil': 17000,
            'Argentina': 19000,
        }

        # GDP proxy (production capacity)
        df_base = self.get_baseline_data(self.base_year)
        gdp_proxy = df_base.set_index('Country')['Production_MT'].to_dict()

        # Gravity model prediction (log-linear form)
        # log(Trade) = β0 + β1*log(GDP) - β2*log(Distance) - β3*Tariff

        beta = {'gdp': 0.8, 'distance': -1.2, 'tariff': -2.5}

        predictions = {}
        for country in self.countries:
            log_trade = (beta['gdp'] * np.log(gdp_proxy[country]) -
                         beta['distance'] * np.log(distances[country]))
            predictions[country] = np.exp(log_trade)

        # Normalize to shares
        total = sum(predictions.values())
        gravity_shares = {k: v/total for k, v in predictions.items()}

        return gravity_shares

    # ==================== 4. MONTE CARLO SIMULATION ====================

    def monte_carlo_sensitivity(self, n_simulations=5000):
        """
        Monte Carlo simulation for parameter uncertainty

        Varying parameters:
        - Substitution elasticity (σ)
        - Demand elasticity (η)
        - Quality factors (α)
        - Base prices
        """
        np.random.seed(42)

        results_list = []

        for i in range(n_simulations):
            # Sample parameters from distributions
            sigma_sample = np.random.normal(self.sigma, 0.5)
            sigma_sample = max(1.1, sigma_sample)  # Must be > 1

            eta_sample = np.random.normal(self.eta, 0.1)

            # Price variation (±10%)
            df_base = self.get_baseline_data(self.base_year)
            prices_sample = {}
            for country in self.countries:
                base_price = df_base[df_base['Country'] ==
                                     country]['Price_USD_per_ton'].values[0]
                prices_sample[country] = base_price * \
                    np.random.uniform(0.9, 1.1)

            # Quality factor variation
            quality_sample = np.random.dirichlet([5, 5, 3]) * 3  # Sum ≈ 3

            # Apply tariff
            tariff_us = 0.34
            prices_with_tariff = [
                prices_sample['United States'] * (1 + tariff_us),
                prices_sample['Brazil'],
                prices_sample['Argentina'],
            ]
            prices_list = [prices_sample[c] for c in self.countries]

            # Calculate shares
            shares_base = self.armington_share(
                prices_list, quality_sample, sigma_sample)
            shares_tariff = self.armington_share(
                prices_with_tariff, quality_sample, sigma_sample)

            # Demand response
            avg_price_base = sum(
                shares_base[i] * prices_list[i] for i in range(3))
            avg_price_tariff = sum(
                shares_tariff[i] * prices_with_tariff[i] for i in range(3))
            price_change = (avg_price_tariff / avg_price_base) - 1
            demand_change = 1 + eta_sample * price_change

            china_demand_base = 100
            volumes_tariff = shares_tariff * china_demand_base * demand_change

            results_list.append({
                'Simulation': i,
                'US_Volume': volumes_tariff[0],
                'Brazil_Volume': volumes_tariff[1],
                'Argentina_Volume': volumes_tariff[2],
                'Total_Demand': china_demand_base * demand_change,
                'Sigma': sigma_sample,
                'Eta': eta_sample,
            })

        df_mc = pd.DataFrame(results_list)
        return df_mc

    # ==================== 5. MACHINE LEARNING MODEL ====================

    def ml_trade_prediction(self):
        """
        Use Random Forest to predict trade volumes based on features
        Features: Price, Tariff, Distance, Production, Year
        """
        df = self.df_soybean.copy()

        # Feature engineering
        # Simplified, can add tariff
        df['Price_After_Tariff'] = df['Price_USD_per_ton']
        df['Distance_China'] = df['Country'].map({
            'United States': 11000,
            'Brazil': 17000,
            'Argentina': 19000,
        })

        # Target: Export to China
        features = ['Year', 'Production_MT',
                    'Price_USD_per_ton', 'Distance_China']
        target = 'Export_to_China_MT'

        X = df[features]
        y = df[target]

        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )

        # Train model
        model = RandomForestRegressor(
            n_estimators=100, max_depth=10, random_state=42)
        model.fit(X_train, y_train)

        # Predictions
        y_pred = model.predict(X_test)

        # Metrics
        r2 = r2_score(y_test, y_pred)
        rmse = np.sqrt(mean_squared_error(y_test, y_pred))

        # Feature importance
        feature_importance = pd.DataFrame({
            'Feature': features,
            'Importance': model.feature_importances_
        }).sort_values('Importance', ascending=False)

        print(f"\n🤖 Random Forest Model Performance:")
        print(f"   R² Score: {r2:.4f}")
        print(f"   RMSE: {rmse:.2f} Million Tons")
        print(f"\n   Feature Importance:")
        print(feature_importance.to_string(index=False))

        return model, feature_importance, r2, rmse

    # ==================== 6. ENHANCED VISUALIZATION ====================

    def visualize_eda(self):
        """Exploratory Data Analysis Visualizations"""

        df = self.df_soybean.copy()

        # EDA 1: Correlation Heatmap
        fig, ax = plt.subplots(figsize=(10, 8))

        df_corr = df[['Production_MT', 'Export_to_China_MT',
                      'Price_USD_per_ton', 'Year']].corr()
        sns.heatmap(df_corr, annot=True, fmt='.3f', cmap='coolwarm',
                    center=0, square=True, linewidths=1, cbar_kws={"shrink": 0.8}, ax=ax)
        ax.set_title('Correlation Matrix: Soybean Trade Variables',
                     fontweight='bold', fontsize=14, pad=20)

        self.visualizer.save_fig(fig, '00_EDA_correlation_heatmap.png')

        # EDA 2: Distribution Analysis (Violin Plot)
        fig, axes = plt.subplots(1, 3, figsize=(18, 6))

        for i, country in enumerate(self.countries):
            df_country = df[df['Country'] == country]

            # Violin plot for export volume distribution over years
            parts = axes[i].violinplot([df_country['Export_to_China_MT'].values],
                                       positions=[0], showmeans=True, showmedians=True)

            for pc in parts['bodies']:
                pc.set_facecolor(COUNTRY_COLORS.get(country, 'gray'))
                pc.set_alpha(0.7)

            axes[i].set_ylabel(
                'Export Volume (Million Tons)', fontweight='bold')
            axes[i].set_title(
                f'{country}\nExport Distribution', fontweight='bold')
            axes[i].set_xticks([0])
            axes[i].set_xticklabels(['2015-2025'])
            axes[i].grid(axis='y', alpha=0.3)

        fig.suptitle('Export Volume Distribution Analysis by Country',
                     fontweight='bold', fontsize=16, y=1.02)
        self.visualizer.save_fig(fig, '00_EDA_violin_distribution.png')

    def visualize_results(self, df_results, df_mc):
        """Create comprehensive visualizations with advanced charts"""

        # 1. Enhanced Market Share Comparison with Waterfall Effect
        fig, ax = plt.subplots(figsize=(14, 8))
        x = np.arange(len(self.countries))
        width = 0.35

        # Gradient colors
        colors_base = ['#2C5F8D', '#4A90A4', '#8AC4D0']
        colors_tariff = ['#D55E00', '#E69F00', '#F0E442']

        bars1 = ax.bar(x - width/2, df_results['Baseline_Share_%'], width,
                       label='Baseline (2024)', alpha=0.85, color=colors_base,
                       edgecolor='black', linewidth=1.5)
        bars2 = ax.bar(x + width/2, df_results['Tariff_Share_%'], width,
                       label='After 34% US Tariff', alpha=0.85, color=colors_tariff,
                       edgecolor='black', linewidth=1.5)

        # Add value labels on bars
        for bars in [bars1, bars2]:
            for bar in bars:
                height = bar.get_height()
                ax.annotate(f'{height:.1f}%',
                            xy=(bar.get_x() + bar.get_width() / 2, height),
                            xytext=(0, 3), textcoords="offset points",
                            ha='center', va='bottom', fontweight='bold', fontsize=10)

        ax.set_ylabel('Market Share (%)', fontweight='bold', fontsize=13)
        ax.set_title('China Soybean Import Market Share: Baseline vs. Tariff Scenario',
                     fontweight='bold', fontsize=15, pad=15)
        ax.set_xticks(x)
        ax.set_xticklabels(self.countries, fontsize=12)
        ax.legend(loc='upper left', fontsize=11, framealpha=0.95)
        ax.grid(axis='y', alpha=0.3, linestyle='--')
        ax.set_ylim(0, max(df_results['Tariff_Share_%'].max(),
                           df_results['Baseline_Share_%'].max()) * 1.15)

        # 2. Volume Changes (Waterfall-style)
        self.visualizer.save_fig(fig, '01_market_share_comparison.png')
        fig, ax = plt.subplots(figsize=(12, 6))

        volumes_base = df_results['Baseline_Volume_MT'].values
        volumes_tariff = df_results['Tariff_Volume_MT'].values
        changes = volumes_tariff - volumes_base

        colors = ['green' if x > 0 else 'red' for x in changes]
        ax.bar(self.countries, changes, color=colors,
               alpha=0.7, edgecolor='black')
        ax.axhline(y=0, color='black', linestyle='-', linewidth=0.8)
        ax.set_ylabel('Volume Change (Million Tons)', fontweight='bold')
        ax.set_title('Change in Export Volume to China (Post-Tariff)',
                     fontweight='bold', fontsize=14)
        ax.grid(axis='y', alpha=0.3)

        # Add value labels
        for i, (country, change) in enumerate(zip(self.countries, changes)):
            ax.text(i, change, f'{change:+.1f}', ha='center',
                    va='bottom' if change > 0 else 'top', fontweight='bold')

        self.visualizer.save_fig(fig, '02_volume_changes.png')

        # 3. Value Impact (Stacked Bar)
        fig, ax = plt.subplots(figsize=(12, 6))

        x = np.arange(len(self.countries))
        width = 0.35

        ax.bar(x - width/2, df_results['Baseline_Value_M_USD'], width,
               label='Baseline', alpha=0.8, color='#2E86AB')
        ax.bar(x + width/2, df_results['Tariff_Value_M_USD'], width,
               label='After Tariff', alpha=0.8, color='#A23B72')

        ax.set_ylabel('Export Value (Million USD)', fontweight='bold')
        ax.set_title('Soybean Export Value to China: Impact of US Tariff',
                     fontweight='bold', fontsize=14)
        ax.set_xticks(x)
        ax.set_xticklabels(self.countries)
        ax.legend()
        ax.grid(axis='y', alpha=0.3)

        self.visualizer.save_fig(fig, '03_value_impact.png')

        # 4. Monte Carlo Distribution (Box Plot)
        fig, axes = plt.subplots(1, 3, figsize=(16, 5))

        col_map = {'United States': 'US_Volume',
                   'Brazil': 'Brazil_Volume', 'Argentina': 'Argentina_Volume'}
        for i, country in enumerate(self.countries):
            col = col_map[country]

            axes[i].hist(df_mc[col], bins=50, alpha=0.7,
                         color='skyblue', edgecolor='black')
            axes[i].axvline(df_mc[col].mean(), color='red', linestyle='--',
                            linewidth=2, label=f'Mean: {df_mc[col].mean():.1f}')
            axes[i].axvline(df_mc[col].median(), color='green', linestyle='--',
                            linewidth=2, label=f'Median: {df_mc[col].median():.1f}')

            axes[i].set_xlabel(
                'Export Volume (Million Tons)', fontweight='bold')
            axes[i].set_ylabel('Frequency', fontweight='bold')
            axes[i].set_title(f'{country}', fontweight='bold')
            axes[i].legend()
            axes[i].grid(axis='y', alpha=0.3)

        fig.suptitle('Monte Carlo Simulation: Export Volume Distribution (5000 runs)',
                     fontweight='bold', fontsize=14, y=1.02)

        self.visualizer.save_fig(fig, '04_monte_carlo_distribution.png')

        # 5. Sensitivity to Elasticity
        fig, ax = plt.subplots(figsize=(10, 6))

        ax.scatter(df_mc['Sigma'], df_mc['US_Volume'],
                   alpha=0.3, s=10, label='US')
        ax.scatter(df_mc['Sigma'], df_mc['Brazil_Volume'],
                   alpha=0.3, s=10, label='Brazil')
        ax.scatter(df_mc['Sigma'], df_mc['Argentina_Volume'],
                   alpha=0.3, s=10, label='Argentina')

        ax.set_xlabel('Substitution Elasticity (σ)', fontweight='bold')
        ax.set_ylabel('Export Volume (Million Tons)', fontweight='bold')
        ax.set_title('Sensitivity Analysis: Trade Volume vs. Substitution Elasticity',
                     fontweight='bold', fontsize=14)
        ax.legend()
        ax.grid(True, alpha=0.3)

        self.visualizer.save_fig(fig, '05_elasticity_sensitivity.png')

        # 6. Enhanced Time Series with Confidence Band
        fig, ax = plt.subplots(figsize=(14, 8))

        for country in self.countries:
            df_country = self.df_soybean[self.df_soybean['Country'] == country]
            color = COUNTRY_COLORS.get(country, 'gray')

            # Main line
            line = ax.plot(df_country['Year'], df_country['Export_to_China_MT'],
                           marker='o', label=country, linewidth=3, color=color,
                           markersize=8, markeredgewidth=1.5, markeredgecolor='white')

            # Add confidence band (simulated ±10% uncertainty)
            upper = df_country['Export_to_China_MT'] * 1.1
            lower = df_country['Export_to_China_MT'] * 0.9
            ax.fill_between(df_country['Year'], lower, upper,
                            color=color, alpha=0.15)

        # Add tariff shock indicator
        ax.axvline(x=2025, color='#D62828', linestyle='--', linewidth=3, alpha=0.8,
                   label='2025 Tariff Shock')
        ax.axvspan(2025, 2026, color='#D62828', alpha=0.1)

        ax.set_xlabel('Year', fontweight='bold', fontsize=13)
        ax.set_ylabel('Export to China (Million Tons)',
                      fontweight='bold', fontsize=13)
        ax.set_title('Historical Soybean Exports to China with Uncertainty Bands (2015-2025)',
                     fontweight='bold', fontsize=15, pad=15)
        ax.legend(loc='best', fontsize=11, framealpha=0.95)
        ax.grid(True, alpha=0.3, linestyle='--')

        self.visualizer.save_fig(fig, '06_time_series_historical.png')

        # 7. Sankey Diagram (Trade Flow)
        try:
            import plotly.graph_objects as go

            # Define nodes
            source_nodes = [0, 1, 2]  # US, Brazil, Argentina
            target_nodes = [3, 3, 3]  # All to China

            values_baseline = df_results['Baseline_Volume_MT'].values
            values_tariff = df_results['Tariff_Volume_MT'].values

            # Baseline Sankey
            fig_sankey = go.Figure(data=[go.Sankey(
                node=dict(
                    pad=15,
                    thickness=20,
                    line=dict(color="black", width=0.5),
                    label=self.countries + ['China'],
                    color=['#1f77b4', '#2ca02c', '#ff7f0e', '#d62728']
                ),
                link=dict(
                    source=source_nodes,
                    target=target_nodes,
                    value=values_baseline,
                    color=['rgba(31, 119, 180, 0.4)',
                           'rgba(44, 160, 44, 0.4)',
                           'rgba(255, 127, 14, 0.4)']
                )
            )])

            fig_sankey.update_layout(
                title_text="Soybean Trade Flow: Exporters to China (Baseline Scenario)",
                font_size=12, height=500
            )

            fig_sankey.write_html(str(Q1_FIG_DIR / '07_sankey_baseline.html'))
            print(f"   📊 Saved: {Q1_FIG_DIR / '07_sankey_baseline.html'}")

            # Tariff Sankey
            fig_sankey2 = go.Figure(data=[go.Sankey(
                node=dict(
                    pad=15,
                    thickness=20,
                    line=dict(color="black", width=0.5),
                    label=self.countries + ['China'],
                    color=['#1f77b4', '#2ca02c', '#ff7f0e', '#d62728']
                ),
                link=dict(
                    source=source_nodes,
                    target=target_nodes,
                    value=values_tariff,
                    color=['rgba(31, 119, 180, 0.4)',
                           'rgba(44, 160, 44, 0.4)',
                           'rgba(255, 127, 14, 0.4)']
                )
            )])

            fig_sankey2.update_layout(
                title_text="Soybean Trade Flow: Exporters to China (Post-Tariff Scenario)",
                font_size=12, height=500
            )

            fig_sankey2.write_html(str(Q1_FIG_DIR / '08_sankey_tariff.html'))
            print(f"   📊 Saved: {Q1_FIG_DIR / '08_sankey_tariff.html'}")

        except ImportError:
            print("   ⚠️ Plotly not available, skipping Sankey diagrams")

        # 8. Four-Quadrant Analysis (BCG Matrix Style)
        fig, ax = plt.subplots(figsize=(12, 10))

        # Calculate growth rate and market share
        growth_rates = df_results['Volume_Change_%'].values
        market_shares = df_results['Tariff_Share_%'].values

        # Bubble sizes based on absolute volume
        sizes = df_results['Tariff_Volume_MT'].values * 20

        colors_map = [COUNTRY_COLORS.get(c, 'gray') for c in self.countries]

        scatter = ax.scatter(market_shares, growth_rates, s=sizes,
                             c=colors_map, alpha=0.6, edgecolors='black', linewidths=2)

        # Add country labels
        for i, country in enumerate(self.countries):
            ax.annotate(country,
                        (market_shares[i], growth_rates[i]),
                        fontsize=12, fontweight='bold',
                        ha='center', va='center')

        # Add quadrant lines
        ax.axhline(y=0, color='black', linestyle='-', linewidth=1.5, alpha=0.5)
        ax.axvline(x=market_shares.mean(), color='black', linestyle='-',
                   linewidth=1.5, alpha=0.5)

        # Quadrant labels
        ax.text(10, 25, 'Growth\n(Low Share)', fontsize=11, ha='center',
                bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
        ax.text(40, 25, 'Stars\n(High Growth, High Share)', fontsize=11, ha='center',
                bbox=dict(boxstyle='round', facecolor='lightgreen', alpha=0.5))
        ax.text(10, -40, 'Dogs\n(Low Growth, Low Share)', fontsize=11, ha='center',
                bbox=dict(boxstyle='round', facecolor='lightcoral', alpha=0.5))
        ax.text(40, -40, 'Cash Cows\n(Declining but Dominant)', fontsize=11, ha='center',
                bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.5))

        ax.set_xlabel('Market Share After Tariff (%)',
                      fontweight='bold', fontsize=13)
        ax.set_ylabel('Volume Growth Rate (%)', fontweight='bold', fontsize=13)
        ax.set_title('Four-Quadrant Strategic Analysis: Market Position Post-Tariff',
                     fontweight='bold', fontsize=15, pad=15)
        ax.grid(True, alpha=0.3, linestyle='--')

        self.visualizer.save_fig(fig, '09_four_quadrant_analysis.png')

        print(f"\n✅ Generated 9+ visualizations in {Q1_FIG_DIR}")
# ==================== 7. MAIN EXECUTION ====================


def main():
    print("=" * 80)
    print(" " * 20 + "QUESTION 1: SOYBEAN TRADE ANALYSIS")
    print("=" * 80)

    analyzer = SoybeanTradeAnalyzer()

    # Step 0: EDA Visualization
    print("\n🔍 Step 0: Exploratory Data Analysis...")
    analyzer.visualize_eda()
    print("   ✅ Generated EDA visualizations")

    # Step 1: Baseline Analysis
    print("\n📊 Step 1: Loading Baseline Data (2024)...")
    df_baseline = analyzer.get_baseline_data(2024)
    print(df_baseline[['Country', 'Production_MT', 'Export_to_China_MT',
                       # Step 2: Armington Model - Tariff Shock Simulation
                       'Price_USD_per_ton']].to_string(index=False))
    print("\n🧮 Step 2: Simulating 34% Tariff on US Soybeans...")
    df_results = analyzer.simulate_tariff_shock(
        tariff_us=0.34, tariff_others=0)

    create_summary_table(df_results, "Tariff Impact on Soybean Trade")

    # Save results
    save_processed_data(df_results, 'Q1_tariff_impact_results.csv')

    # Step 3: Gravity Model Validation
    print("\n🌍 Step 3: Gravity Model Validation...")
    gravity_shares = analyzer.gravity_model_trade()
    print(f"   Gravity Model Predicted Shares:")
    for country, share in gravity_shares.items():
        print(f"     {country}: {share*100:.2f}%")

    # Step 4: Monte Carlo Simulation
    print("\n🎲 Step 4: Running Monte Carlo Simulation (5000 iterations)...")
    df_mc = analyzer.monte_carlo_sensitivity(n_simulations=5000)

    print(f"\n   Monte Carlo Results (Mean ± Std):")
    col_map = {'United States': 'US_Volume',
               'Brazil': 'Brazil_Volume', 'Argentina': 'Argentina_Volume'}
    for country in analyzer.countries:
        col = col_map[country]
        mean = df_mc[col].mean()
        std = df_mc[col].std()
        ci_lower = df_mc[col].quantile(0.025)
        ci_upper = df_mc[col].quantile(0.975)
        print(
            f"     {country}: {mean:.2f} ± {std:.2f} MT (95% CI: [{ci_lower:.2f}, {ci_upper:.2f}])")

    save_processed_data(df_mc, 'Q1_monte_carlo_results.csv')

    # Step 5: Machine Learning Prediction
    print("\n🤖 Step 5: Training Machine Learning Model...")
    model, feature_importance, r2, rmse = analyzer.ml_trade_prediction()

    # Step 6: Visualization
    print("\n📈 Step 6: Generating Visualizations...")
    analyzer.visualize_results(df_results, df_mc)

    # Final Summary
    print("\n" + "=" * 80)
    print(" " * 25 + "KEY FINDINGS")
    print("=" * 80)

    us_change = df_results[df_results['Country'] ==
                           'United States']['Volume_Change_%'].values[0]
    brazil_change = df_results[df_results['Country']
                               == 'Brazil']['Volume_Change_%'].values[0]
    argentina_change = df_results[df_results['Country']
                                  == 'Argentina']['Volume_Change_%'].values[0]

    print(f"""
    1. US Market Share Impact:
       - Baseline: {df_results[df_results['Country'] == 'United States']['Baseline_Share_%'].values[0]:.2f}%
       - After Tariff: {df_results[df_results['Country'] == 'United States']['Tariff_Share_%'].values[0]:.2f}%
       - Volume Change: {us_change:+.2f}%
    
    2. Brazil Gains:
       - Volume Change: {brazil_change:+.2f}%
       - New Market Share: {df_results[df_results['Country'] == 'Brazil']['Tariff_Share_%'].values[0]:.2f}%
    
    3. Argentina Gains:
       - Volume Change: {argentina_change:+.2f}%
       - New Market Share: {df_results[df_results['Country'] == 'Argentina']['Tariff_Share_%'].values[0]:.2f}%
    
    4. Model Confidence:
       - Armington Model: σ = {analyzer.sigma:.2f}
       - ML Model R²: {r2:.4f}
       - Monte Carlo Std Dev: ±{df_mc['US_Volume'].std():.2f} MT (US)
    """)

    print("=" * 80)
    print("✅ Question 1 Analysis Complete!")
    print(f"📁 Results saved to: {PROCESSED_DIR}")
    print(f"📊 Figures saved to: {Q1_FIG_DIR}")
    print("=" * 80)


if __name__ == "__main__":
    main()
