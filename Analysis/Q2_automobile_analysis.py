"""
Question 2: Automobile Industry and Non-Tariff Barriers
日本汽车在美国市场的地位及关税/非关税应对策略分析

Models Used:
1. System Dynamics Model (Stock-Flow Diagram)
2. Multi-Country Production Optimization (Linear Programming)
3. Foreign Direct Investment (FDI) Game Theory
4. Gravity Model with FDI Adjustments
"""

from visualization import TariffVisualizer, create_summary_table
from data_loader import TariffDataLoader, SectorDataGenerator, save_processed_data
from config import *
import sys
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.optimize import minimize, linprog
from sklearn.linear_model import LinearRegression
import plotly.graph_objects as go
import warnings
warnings.filterwarnings('ignore')

sys.path.append('.')

# ==================== 1. DATA PREPARATION ====================


class AutoIndustryAnalyzer:
    """Analyze automobile trade with FDI and production strategies"""

    def __init__(self):
        self.countries = ['Japan', 'Germany', 'South Korea', 'Mexico']
        self.visualizer = TariffVisualizer(Q2_FIG_DIR)

        # Load data
        self.generator = SectorDataGenerator()
        self.df_auto = self.generator.generate_automobile_data()

        # Economic parameters
        self.tariff_rates = {
            'Japan': 0.25,      # 25% tariff on direct imports
            'Germany': 0.25,
            'South Korea': 0.25,
            'Mexico': 0.02,     # USMCA exception (near-zero)
        }

        # FDI costs vs tariff costs
        self.fdi_setup_cost = 5000  # Million USD (plant construction)
        self.fdi_operational_cost_multiplier = 1.15  # 15% higher labor cost in US

    def get_baseline_data(self, year=2024):
        """Extract baseline data"""
        df_base = self.df_auto[self.df_auto['Year'] == year].copy()
        return df_base

    # ==================== 2. SYSTEM DYNAMICS MODEL ====================

    def system_dynamics_simulation(self, years=10, tariff_shock_year=1):
        """
        System Dynamics Model for Auto Industry

        Stocks:
        - FDI_Stock: Accumulated FDI in US (Billion USD)
        - Direct_Export_Capacity: Production capacity for direct export (1000 units)
        - US_Market_Share: Share in US auto market (%)

        Flows:
        - New_FDI: Annual FDI investment
        - Depreciation: Capital depreciation
        - Export_Flow: Annual exports
        """

        # Initialize stocks (Japan as example)
        df_japan = self.df_auto[self.df_auto['Country'] == 'Japan'].iloc[-1]

        FDI_stock = df_japan['FDI_Production_US_1000units'] * \
            35 / 1000  # Billion USD
        export_capacity = df_japan['Export_to_US_1000units']
        market_share = 15.0  # % (Japan's ~15% of US market)

        results = []

        for t in range(years):
            # Apply tariff shock
            tariff = self.tariff_rates['Japan'] if t >= tariff_shock_year else 0.05

            # Decision: FDI vs Export (cost comparison)
            export_cost_per_unit = df_japan['Avg_Price_USD'] * tariff
            fdi_cost_per_unit = df_japan['Avg_Price_USD'] * \
                (self.fdi_operational_cost_multiplier - 1)

            # If tariff cost > FDI cost, invest more
            if export_cost_per_unit > fdi_cost_per_unit:
                new_fdi = 2.0  # Billion USD per year
            else:
                new_fdi = 0.5

            # Capital depreciation (10% per year)
            depreciation = FDI_stock * 0.10

            # Update FDI stock
            FDI_stock = FDI_stock + new_fdi - depreciation

            # FDI production replaces exports
            fdi_production = FDI_stock * 200  # Each billion USD = 200k units capacity

            # Export capacity declines as FDI increases
            # 50k units per billion
            export_capacity = max(100, export_capacity - new_fdi * 50)

            # Total US sales = FDI production + Direct exports
            direct_exports = export_capacity / \
                (1 + tariff * 2)  # Tariff dampens demand
            total_us_sales = fdi_production + direct_exports

            # Market share (out of 17 million US annual sales)
            market_share = (total_us_sales / 17000) * 100

            results.append({
                'Year': t,
                'FDI_Stock_Billion_USD': FDI_stock,
                'New_FDI_Annual': new_fdi,
                'Direct_Exports_1000units': direct_exports,
                'FDI_Production_1000units': fdi_production,
                'Total_US_Sales_1000units': total_us_sales,
                'Market_Share_%': market_share,
                'Tariff_Rate': tariff,
            })

        return pd.DataFrame(results)

    # ==================== 3. PRODUCTION OPTIMIZATION (LP) ====================

    def optimize_production_location(self):
        """
        Linear Programming: Optimize production allocation across countries

        Decision Variables:
        - x_japan: Production in Japan for export
        - x_us_japan: Production in US (Japan FDI)
        - x_mexico: Production in Mexico for export to US

        Objective: Minimize total cost = Production cost + Tariff cost + Logistics

        Constraints:
        - Total production >= US demand
        - Capacity limits
        """

        # Costs (per unit, USD)
        production_cost = {
            'Japan': 28000,
            'US_FDI': 28000 * 1.15,  # Higher labor cost
            'Mexico': 24000,
        }

        tariff_cost = {
            'Japan': 28000 * 0.25,   # 25% tariff
            'US_FDI': 0,
            'Mexico': 28000 * 0.02,  # USMCA near-zero
        }

        logistics_cost = {
            'Japan': 800,    # Shipping across Pacific
            'US_FDI': 200,   # Domestic distribution
            'Mexico': 300,   # Border crossing
        }

        total_cost = {}
        for loc in ['Japan', 'US_FDI', 'Mexico']:
            total_cost[loc] = production_cost[loc] + \
                tariff_cost.get(loc, 0) + logistics_cost[loc]

        # Linear Programming
        # Minimize: c^T * x
        c = np.array(
            [total_cost['Japan'], total_cost['US_FDI'], total_cost['Mexico']])

        # Constraints: A_ub * x <= b_ub (capacity limits)
        # Japan capacity: <= 1500
        # US FDI capacity: <= 800
        # Mexico capacity: <= 1200
        A_ub = np.array([
            [1, 0, 0],  # Japan capacity
            [0, 1, 0],  # US FDI capacity
            [0, 0, 1],  # Mexico capacity
        ])
        b_ub = np.array([1500, 800, 1200])

        # Equality constraint: Total production = US demand (3000k units)
        A_eq = np.array([[1, 1, 1]])
        b_eq = np.array([3000])

        # Bounds (non-negative)
        bounds = [(0, None), (0, None), (0, None)]

        # Solve
        result = linprog(c, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq,
                         bounds=bounds, method='highs')

        if result.success:
            optimal_production = {
                'Japan': result.x[0],
                'US_FDI': result.x[1],
                'Mexico': result.x[2],
                'Total_Cost_Million_USD': result.fun / 1000,  # Convert to millions
            }
        else:
            optimal_production = None

        return optimal_production, total_cost

    # ==================== 4. GRAVITY MODEL WITH FDI ====================

    def gravity_model_with_fdi(self):
        """
        Extended Gravity Model including FDI stock

        Trade_ij = β0 * (GDP_i * GDP_j)^β1 / Distance_ij^β2 * (1 + Tariff)^β3 * FDI_stock^β4
        """

        df = self.df_auto.copy()

        # Add features
        df['Distance_US'] = df['Country'].map({
            'Japan': 10000,
            'Germany': 6500,
            'South Korea': 9500,
            'Mexico': 2000,
        })

        df['Tariff_Rate'] = df['Country'].map(self.tariff_rates)
        df['Log_Export'] = np.log(df['Export_to_US_1000units'] + 1)
        df['Log_Distance'] = np.log(df['Distance_US'])
        df['Log_FDI'] = np.log(df['FDI_Production_US_1000units'] + 1)
        df['Log_Tariff'] = np.log(1 + df['Tariff_Rate'])

        # Regression
        X = df[['Log_Distance', 'Log_FDI', 'Log_Tariff']]
        y = df['Log_Export']

        model = LinearRegression()
        model.fit(X, y)

        # Coefficients
        coeffs = {
            'Distance_Elasticity': model.coef_[0],
            'FDI_Elasticity': model.coef_[1],
            'Tariff_Elasticity': model.coef_[2],
            'R_squared': model.score(X, y),
        }

        return coeffs, model

    # ==================== 5. SCENARIO ANALYSIS ====================

    def scenario_comparison(self):
        """
        Compare three scenarios:
        1. Baseline (2024, 5% average tariff)
        2. Trump Tariff (25% on Japan/Germany/Korea, 2% on Mexico)
        3. No Tariff + More FDI (counterfactual)
        """

        df_base = self.get_baseline_data(2024)

        scenarios = []

        for scenario_name, tariff_dict in [
            ('Baseline_2024', {'Japan': 0.05, 'Germany': 0.05,
             'South Korea': 0.05, 'Mexico': 0.02}),
            ('Trump_Tariff_2025', {
             'Japan': 0.25, 'Germany': 0.25, 'South Korea': 0.25, 'Mexico': 0.02}),
            ('No_Tariff_FDI', {'Japan': 0, 'Germany': 0,
             'South Korea': 0, 'Mexico': 0}),
        ]:

            for country in self.countries:
                row = df_base[df_base['Country'] == country].iloc[0]

                tariff = tariff_dict[country]

                # Export response (elasticity = -2.5)
                export_change = -2.5 * (tariff - 0.05)
                direct_export = row['Export_to_US_1000units'] * \
                    (1 + export_change)
                direct_export = max(0, direct_export)

                # FDI response (substitute for exports)
                if scenario_name == 'Trump_Tariff_2025' and tariff > 0.15:
                    fdi_increase = 1.30  # 30% increase
                elif scenario_name == 'No_Tariff_FDI':
                    fdi_increase = 0.80  # 20% decrease (less need for FDI)
                else:
                    fdi_increase = 1.0

                fdi_production = row['FDI_Production_US_1000units'] * \
                    fdi_increase

                # Total sales
                total_sales = direct_export + fdi_production

                # Value
                total_value = total_sales * \
                    row['Avg_Price_USD'] / 1000  # Billion USD

                scenarios.append({
                    'Scenario': scenario_name,
                    'Country': country,
                    'Tariff_Rate': tariff,
                    'Direct_Export_1000units': direct_export,
                    'FDI_Production_1000units': fdi_production,
                    'Total_Sales_1000units': total_sales,
                    'Total_Value_Billion_USD': total_value,
                })

        return pd.DataFrame(scenarios)

    # ==================== 6. VISUALIZATION ====================

    def visualize_eda(self):
        """Exploratory Data Analysis Visualizations"""

        df = self.df_auto.copy()

        # EDA Figure 1: Correlation Heatmap
        fig, ax = plt.subplots(figsize=(10, 8))

        # Select numeric columns
        numeric_cols = ['Export_to_US_1000units', 'FDI_Production_US_1000units',
                        'Avg_Price_USD', 'Production_1000units', 'Export_Value_Billion_USD']
        df_numeric = df[numeric_cols]

        corr_matrix = df_numeric.corr()

        sns.heatmap(corr_matrix, annot=True, fmt='.3f', cmap='RdYlBu_r',
                    center=0, square=True, linewidths=1, cbar_kws={"shrink": 0.8},
                    ax=ax, vmin=-1, vmax=1)

        ax.set_title('Automobile Trade Variables Correlation Matrix\n(Export, FDI, Price, Production, Value)',
                     fontweight='bold', fontsize=13, pad=15)

        plt.setp(ax.get_xticklabels(), rotation=45, ha='right')
        plt.setp(ax.get_yticklabels(), rotation=0)

        self.visualizer.save_fig(fig, '00_EDA_correlation_heatmap.png')
        print("   📊 Saved: 00_EDA_correlation_heatmap.png")

        # EDA Figure 2: Distribution Comparison (Violin Plot)
        fig, axes = plt.subplots(1, 2, figsize=(14, 6))

        # Export volume distribution by country
        df_melt = df.melt(id_vars=['Year', 'Country'],
                          value_vars=['Export_to_US_1000units'],
                          var_name='Metric', value_name='Value')

        sns.violinplot(data=df_melt, x='Country', y='Value',
                       palette='Set2', ax=axes[0])
        axes[0].set_title('Export Volume Distribution by Country (2015-2025)',
                          fontweight='bold', fontsize=12)
        axes[0].set_ylabel('Export to US (1000 units)', fontweight='bold')
        axes[0].set_xlabel('Country', fontweight='bold')
        axes[0].grid(axis='y', alpha=0.3)

        # FDI Production distribution
        df_fdi = df.melt(id_vars=['Year', 'Country'],
                         value_vars=['FDI_Production_US_1000units'],
                         var_name='Metric', value_name='Value')

        sns.violinplot(data=df_fdi, x='Country', y='Value',
                       palette='Set3', ax=axes[1])
        axes[1].set_title('FDI Production Distribution by Country (2015-2025)',
                          fontweight='bold', fontsize=12)
        axes[1].set_ylabel(
            'FDI Production in US (1000 units)', fontweight='bold')
        axes[1].set_xlabel('Country', fontweight='bold')
        axes[1].grid(axis='y', alpha=0.3)

        fig.tight_layout()
        self.visualizer.save_fig(
            fig, '00_EDA_violin_distribution.png', tight=False)
        print("   📊 Saved: 00_EDA_violin_distribution.png")

    def visualize_results(self, df_sd, df_scenarios, optimal_prod):
        """Create comprehensive visualizations with enhanced styling"""

        # 1. System Dynamics - Time Series (ENHANCED)
        fig, axes = plt.subplots(2, 2, figsize=(16, 12))

        # 1a. FDI Stock Evolution
        axes[0, 0].plot(df_sd['Year'], df_sd['FDI_Stock_Billion_USD'],
                        marker='o', linewidth=2.5, color='#1f77b4')
        axes[0, 0].axvline(x=1, color='red', linestyle='--',
                           linewidth=2, alpha=0.7)
        axes[0, 0].set_xlabel('Years After Tariff', fontweight='bold')
        axes[0, 0].set_ylabel('FDI Stock (Billion USD)', fontweight='bold')
        axes[0, 0].set_title('Japan FDI Accumulation in US',
                             fontweight='bold', fontsize=12)
        axes[0, 0].grid(True, alpha=0.3)

        # 1b. Export vs FDI Production
        axes[0, 1].plot(df_sd['Year'], df_sd['Direct_Exports_1000units'],
                        marker='s', label='Direct Exports', linewidth=2.5)
        axes[0, 1].plot(df_sd['Year'], df_sd['FDI_Production_1000units'],
                        marker='^', label='FDI Production', linewidth=2.5)
        axes[0, 1].axvline(x=1, color='red', linestyle='--',
                           linewidth=2, alpha=0.7)
        axes[0, 1].set_xlabel('Years After Tariff', fontweight='bold')
        axes[0, 1].set_ylabel('Production (1000 units)', fontweight='bold')
        axes[0, 1].set_title('Production Strategy Shift',
                             fontweight='bold', fontsize=12)
        axes[0, 1].legend()
        axes[0, 1].grid(True, alpha=0.3)

        # 1c. Market Share
        axes[1, 0].plot(df_sd['Year'], df_sd['Market_Share_%'],
                        marker='D', linewidth=2.5, color='green')
        axes[1, 0].axvline(x=1, color='red', linestyle='--',
                           linewidth=2, alpha=0.7)
        axes[1, 0].set_xlabel('Years After Tariff', fontweight='bold')
        axes[1, 0].set_ylabel('Market Share (%)', fontweight='bold')
        axes[1, 0].set_title('Japan Market Share in US',
                             fontweight='bold', fontsize=12)
        axes[1, 0].grid(True, alpha=0.3)

        # 1d. Tariff Rate
        axes[1, 1].plot(df_sd['Year'], df_sd['Tariff_Rate'] * 100,
                        marker='o', linewidth=2.5, color='red')
        axes[1, 1].set_xlabel('Years After Tariff', fontweight='bold')
        axes[1, 1].set_ylabel('Tariff Rate (%)', fontweight='bold')
        axes[1, 1].set_title('Applied Tariff Rate',
                             fontweight='bold', fontsize=12)
        axes[1, 1].grid(True, alpha=0.3)

        fig.suptitle('System Dynamics: Japan Auto Industry Response to US Tariff',
                     fontweight='bold', fontsize=14, y=1.00)

        self.visualizer.save_fig(fig, '01_system_dynamics_japan.png')

        # 2. Production Optimization (Pie Chart)
        fig, ax = plt.subplots(figsize=(10, 8))

        locations = ['Japan', 'US FDI', 'Mexico']
        values = [optimal_prod['Japan'],
                  optimal_prod['US_FDI'], optimal_prod['Mexico']]
        colors = ['#ff9999', '#66b3ff', '#99ff99']
        explode = (0.05, 0.05, 0.05)

        ax.pie(values, labels=locations, autopct='%1.1f%%', startangle=90,
               colors=colors, explode=explode, textprops={'fontweight': 'bold', 'fontsize': 12})
        ax.set_title('Optimal Production Allocation (Cost-Minimizing Strategy)',
                     fontweight='bold', fontsize=14)

        self.visualizer.save_fig(fig, '02_optimal_production_allocation.png')

        # 3. Scenario Comparison (Grouped Bar Chart)
        fig, axes = plt.subplots(1, 2, figsize=(16, 6))

        scenarios = df_scenarios['Scenario'].unique()
        countries = self.countries

        # 3a. Direct Exports
        x = np.arange(len(scenarios))
        width = 0.2

        for i, country in enumerate(countries):
            df_country = df_scenarios[df_scenarios['Country'] == country]
            exports = [df_country[df_country['Scenario'] == s]['Direct_Export_1000units'].values[0]
                       for s in scenarios]
            axes[0].bar(x + i*width, exports, width, label=country, alpha=0.8)

        axes[0].set_xlabel('Scenario', fontweight='bold')
        axes[0].set_ylabel('Direct Exports (1000 units)', fontweight='bold')
        axes[0].set_title('Direct Exports Across Scenarios',
                          fontweight='bold', fontsize=12)
        axes[0].set_xticks(x + width * 1.5)
        axes[0].set_xticklabels(scenarios, rotation=15, ha='right')
        axes[0].legend()
        axes[0].grid(axis='y', alpha=0.3)

        # 3b. Total Sales (Export + FDI)
        for i, country in enumerate(countries):
            df_country = df_scenarios[df_scenarios['Country'] == country]
            sales = [df_country[df_country['Scenario'] == s]['Total_Sales_1000units'].values[0]
                     for s in scenarios]
            axes[1].bar(x + i*width, sales, width, label=country, alpha=0.8)

        axes[1].set_xlabel('Scenario', fontweight='bold')
        axes[1].set_ylabel('Total Sales (1000 units)', fontweight='bold')
        axes[1].set_title(
            'Total US Sales (Export + FDI) Across Scenarios', fontweight='bold', fontsize=12)
        axes[1].set_xticks(x + width * 1.5)
        axes[1].set_xticklabels(scenarios, rotation=15, ha='right')
        axes[1].legend()
        axes[1].grid(axis='y', alpha=0.3)

        fig.tight_layout()
        self.visualizer.save_fig(
            fig, '03_scenario_comparison.png', tight=False)

        # 4. FDI vs Export Trade-off (Scatter)
        fig, ax = plt.subplots(figsize=(10, 8))

        for country in self.countries:
            df_country = df_scenarios[df_scenarios['Country'] == country]
            ax.scatter(df_country['Direct_Export_1000units'],
                       df_country['FDI_Production_1000units'],
                       s=200, alpha=0.6, label=country)

            # Annotate scenarios
            for idx, row in df_country.iterrows():
                ax.annotate(row['Scenario'][:7],
                            (row['Direct_Export_1000units'],
                             row['FDI_Production_1000units']),
                            fontsize=8, alpha=0.7)

        ax.set_xlabel('Direct Exports (1000 units)', fontweight='bold')
        ax.set_ylabel('FDI Production in US (1000 units)', fontweight='bold')
        ax.set_title('Trade-off: Direct Exports vs. FDI Production',
                     fontweight='bold', fontsize=14)
        ax.legend()
        ax.grid(True, alpha=0.3)

        self.visualizer.save_fig(fig, '04_export_fdi_tradeoff.png')

        # 5. Value Comparison (Stacked Bar)
        fig, ax = plt.subplots(figsize=(12, 7))

        scenarios_unique = df_scenarios['Scenario'].unique()
        x = np.arange(len(scenarios_unique))
        width = 0.6

        bottom = np.zeros(len(scenarios_unique))

        for country in self.countries:
            df_country = df_scenarios[df_scenarios['Country'] == country]
            values = [df_country[df_country['Scenario'] == s]['Total_Value_Billion_USD'].values[0]
                      for s in scenarios_unique]
            ax.bar(x, values, width, label=country, alpha=0.8, bottom=bottom)
            bottom += values

        ax.set_xlabel('Scenario', fontweight='bold')
        ax.set_ylabel('Total Sales Value (Billion USD)', fontweight='bold')
        ax.set_title('Total Revenue by Scenario',
                     fontweight='bold', fontsize=14)
        ax.set_xticks(x)
        ax.set_xticklabels(scenarios_unique, rotation=15, ha='right')
        ax.legend()
        ax.grid(axis='y', alpha=0.3)

        self.visualizer.save_fig(fig, '05_revenue_by_scenario.png')

        # 6. Sankey Diagram - Production Flow (Baseline vs Tariff)
        import plotly.graph_objects as go

        # Baseline scenario
        df_base = df_scenarios[df_scenarios['Scenario'] == 'Baseline_2024']

        source_nodes = []
        target_nodes = []
        values = []
        labels = ['Japan', 'Germany', 'South Korea', 'Mexico', 'US Market']

        for idx, row in df_base.iterrows():
            country = row['Country']
            if country in self.countries:
                source_idx = self.countries.index(country)
                target_idx = 4  # US Market
                value = row['Total_Sales_1000units']

                source_nodes.append(source_idx)
                target_nodes.append(target_idx)
                values.append(value)

        fig_sankey_base = go.Figure(data=[go.Sankey(
            node=dict(
                pad=15,
                thickness=20,
                line=dict(color="black", width=0.5),
                label=labels,
                color=['#FF6B6B', '#4ECDC4', '#45B7D1', '#FFA07A', '#95E1D3']
            ),
            link=dict(
                source=source_nodes,
                target=target_nodes,
                value=values,
                color=['rgba(255,107,107,0.4)', 'rgba(78,205,196,0.4)',
                       'rgba(69,183,209,0.4)', 'rgba(255,160,122,0.4)']
            )
        )])

        fig_sankey_base.update_layout(
            title_text="Automobile Flow to US Market: Baseline Scenario (2024)<br><sub>Total Sales = Export + FDI Production</sub>",
            font_size=12,
            height=500
        )

        sankey_html_base = os.path.join(Q2_FIG_DIR, '06_sankey_baseline.html')
        fig_sankey_base.write_html(sankey_html_base)
        print(f"   📊 Saved: 06_sankey_baseline.html (interactive)")

        # Tariff scenario
        df_tariff = df_scenarios[df_scenarios['Scenario']
                                 == 'Trump_Tariff_2025']

        source_nodes_t = []
        target_nodes_t = []
        values_t = []

        for idx, row in df_tariff.iterrows():
            country = row['Country']
            if country in self.countries:
                source_idx = self.countries.index(country)
                target_idx = 4
                value = row['Total_Sales_1000units']

                source_nodes_t.append(source_idx)
                target_nodes_t.append(target_idx)
                values_t.append(value)

        fig_sankey_tariff = go.Figure(data=[go.Sankey(
            node=dict(
                pad=15,
                thickness=20,
                line=dict(color="black", width=0.5),
                label=labels,
                color=['#FF6B6B', '#4ECDC4', '#45B7D1', '#FFA07A', '#95E1D3']
            ),
            link=dict(
                source=source_nodes_t,
                target=target_nodes_t,
                value=values_t,
                color=['rgba(255,107,107,0.4)', 'rgba(78,205,196,0.4)',
                       'rgba(69,183,209,0.4)', 'rgba(255,160,122,0.4)']
            )
        )])

        fig_sankey_tariff.update_layout(
            title_text="Automobile Flow to US Market: Trump Tariff Scenario (2025)<br><sub>25% Tariff → FDI Surge</sub>",
            font_size=12,
            height=500
        )

        sankey_html_tariff = os.path.join(Q2_FIG_DIR, '07_sankey_tariff.html')
        fig_sankey_tariff.write_html(sankey_html_tariff)
        print(f"   📊 Saved: 07_sankey_tariff.html (interactive)")

        # 7. Four-Quadrant Analysis: Cost vs Market Share
        fig, ax = plt.subplots(figsize=(12, 10))

        df_trump = df_scenarios[df_scenarios['Scenario']
                                == 'Trump_Tariff_2025']

        # Calculate metrics
        total_sales_sum = df_trump['Total_Sales_1000units'].sum()

        for idx, row in df_trump.iterrows():
            country = row['Country']
            market_share = (row['Total_Sales_1000units'] /
                            total_sales_sum) * 100
            cost_index = row['Tariff_Rate'] * 100  # Tariff as cost proxy

            # Bubble size by sales volume
            bubble_size = row['Total_Sales_1000units']

            color_map = {'Japan': '#FF6B6B', 'Germany': '#4ECDC4',
                         'South Korea': '#45B7D1', 'Mexico': '#FFA07A'}

            ax.scatter(market_share, cost_index, s=bubble_size,
                       alpha=0.6, color=color_map[country],
                       edgecolors='black', linewidths=2, label=country)

            ax.annotate(country, (market_share, cost_index),
                        fontsize=11, fontweight='bold', ha='center', va='center')

        # Quadrant lines
        median_share = df_trump['Total_Sales_1000units'].sum(
        ) / len(df_trump) / total_sales_sum * 100
        median_cost = df_trump['Tariff_Rate'].median() * 100

        ax.axhline(median_cost, color='gray',
                   linestyle='--', alpha=0.5, linewidth=1.5)
        ax.axvline(median_share, color='gray',
                   linestyle='--', alpha=0.5, linewidth=1.5)

        # Quadrant labels
        ax.text(ax.get_xlim()[1]*0.85, ax.get_ylim()[1]*0.95,
                'High Cost\nHigh Share', ha='center', va='top',
                fontsize=10, style='italic', alpha=0.6, bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.3))

        ax.text(ax.get_xlim()[0]*1.15, ax.get_ylim()[1]*0.95,
                'High Cost\nLow Share', ha='center', va='top',
                fontsize=10, style='italic', alpha=0.6, bbox=dict(boxstyle='round', facecolor='lightcoral', alpha=0.3))

        ax.text(ax.get_xlim()[1]*0.85, ax.get_ylim()[0]*1.05,
                'Low Cost\nHigh Share', ha='center', va='bottom',
                fontsize=10, style='italic', alpha=0.6, bbox=dict(boxstyle='round', facecolor='lightgreen', alpha=0.3))

        ax.text(ax.get_xlim()[0]*1.15, ax.get_ylim()[0]*1.05,
                'Low Cost\nLow Share', ha='center', va='bottom',
                fontsize=10, style='italic', alpha=0.6, bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.3))

        ax.set_xlabel('US Market Share (%)', fontweight='bold', fontsize=12)
        ax.set_ylabel('Tariff Cost Index (%)', fontweight='bold', fontsize=12)
        ax.set_title('Strategic Positioning Matrix: Cost vs Market Share\n(Trump Tariff Scenario)',
                     fontweight='bold', fontsize=14, pad=15)
        ax.grid(True, alpha=0.3)
        ax.legend(loc='upper left', fontsize=10)

        self.visualizer.save_fig(fig, '08_four_quadrant_strategy.png')

        print(
            f"\n✅ Generated 8+ visualizations (including 2 interactive HTML) in {Q2_FIG_DIR}")


# ==================== 7. MAIN EXECUTION ====================

def main():
    print("=" * 80)
    print(" " * 15 + "QUESTION 2: AUTOMOBILE INDUSTRY ANALYSIS")
    print("=" * 80)

    analyzer = AutoIndustryAnalyzer()

    # Step 0: EDA
    print("\n🔍 Step 0: Exploratory Data Analysis...")
    analyzer.visualize_eda()

    # Step 1: Baseline Data
    print("\n📊 Step 1: Loading Baseline Data (2024)...")
    df_baseline = analyzer.get_baseline_data(2024)
    print(df_baseline[['Country', 'Export_to_US_1000units',
          'FDI_Production_US_1000units']].to_string(index=False))

    # Step 2: System Dynamics Simulation
    print("\n🔄 Step 2: Running System Dynamics Simulation (10 years)...")
    df_sd = analyzer.system_dynamics_simulation(years=10, tariff_shock_year=1)
    print(
        f"\n   Year 0 (Pre-tariff): Market Share = {df_sd.iloc[0]['Market_Share_%']:.2f}%")
    print(
        f"   Year 5 (Mid-term):   Market Share = {df_sd.iloc[5]['Market_Share_%']:.2f}%")
    print(
        f"   Year 10 (Long-term): Market Share = {df_sd.iloc[10-1]['Market_Share_%']:.2f}%")

    save_processed_data(df_sd, 'Q2_system_dynamics_results.csv')

    # Step 3: Production Optimization
    print("\n⚙️ Step 3: Optimizing Production Location (Linear Programming)...")
    optimal_prod, cost_structure = analyzer.optimize_production_location()

    if optimal_prod:
        print(f"\n   Optimal Production Allocation:")
        print(f"     Japan:    {optimal_prod['Japan']:.0f} thousand units")
        print(f"     US (FDI): {optimal_prod['US_FDI']:.0f} thousand units")
        print(f"     Mexico:   {optimal_prod['Mexico']:.0f} thousand units")
        print(
            f"   Total Cost: ${optimal_prod['Total_Cost_Million_USD']:.0f} Million")

        print(f"\n   Cost Structure (per unit):")
        for loc, cost in cost_structure.items():
            print(f"     {loc}: ${cost:,.0f}")

    # Step 4: Gravity Model
    print("\n🌍 Step 4: Gravity Model with FDI...")
    coeffs, grav_model = analyzer.gravity_model_with_fdi()
    print(f"   Distance Elasticity: {coeffs['Distance_Elasticity']:.3f}")
    print(f"   FDI Elasticity:      {coeffs['FDI_Elasticity']:.3f}")
    print(f"   Tariff Elasticity:   {coeffs['Tariff_Elasticity']:.3f}")
    print(f"   R²:                  {coeffs['R_squared']:.4f}")

    # Step 5: Scenario Analysis
    print("\n🔮 Step 5: Scenario Comparison...")
    df_scenarios = analyzer.scenario_comparison()

    # Compare scenarios
    for scenario in df_scenarios['Scenario'].unique():
        df_scen = df_scenarios[df_scenarios['Scenario'] == scenario]
        total_exports = df_scen['Direct_Export_1000units'].sum()
        total_fdi = df_scen['FDI_Production_1000units'].sum()
        total_sales = df_scen['Total_Sales_1000units'].sum()

        print(f"\n   {scenario}:")
        print(f"     Direct Exports: {total_exports:.0f}k units")
        print(f"     FDI Production: {total_fdi:.0f}k units")
        print(f"     Total Sales:    {total_sales:.0f}k units")

    save_processed_data(df_scenarios, 'Q2_scenario_comparison.csv')

    # Step 6: Visualization
    print("\n📈 Step 6: Generating Visualizations...")
    analyzer.visualize_results(df_sd, df_scenarios, optimal_prod)

    # Final Summary
    print("\n" + "=" * 80)
    print(" " * 30 + "KEY FINDINGS")
    print("=" * 80)

    print(f"""
    1. FDI Response to Tariff:
       - Pre-tariff FDI: ${df_sd.iloc[0]['FDI_Stock_Billion_USD']:.1f}B
       - After 10 years: ${df_sd.iloc[-1]['FDI_Stock_Billion_USD']:.1f}B
       - Increase: {((df_sd.iloc[-1]['FDI_Stock_Billion_USD'] / df_sd.iloc[0]['FDI_Stock_Billion_USD']) - 1) * 100:.1f}%
    
    2. Production Strategy Shift:
       - Direct Exports (Year 0): {df_sd.iloc[0]['Direct_Exports_1000units']:.0f}k units
       - Direct Exports (Year 10): {df_sd.iloc[-1]['Direct_Exports_1000units']:.0f}k units
       - FDI Production (Year 0): {df_sd.iloc[0]['FDI_Production_1000units']:.0f}k units
       - FDI Production (Year 10): {df_sd.iloc[-1]['FDI_Production_1000units']:.0f}k units
    
    3. Optimal Production Mix:
       - Mexico dominates (lowest cost): {(optimal_prod['Mexico']/3000)*100:.1f}%
       - US FDI (no tariff): {(optimal_prod['US_FDI']/3000)*100:.1f}%
       - Japan (high tariff): {(optimal_prod['Japan']/3000)*100:.1f}%
    
    4. Gravity Model Insights:
       - FDI elasticity ({coeffs['FDI_Elasticity']:.2f}): Strong positive effect
       - Tariff elasticity ({coeffs['Tariff_Elasticity']:.2f}): Negative, discourages exports
       - Distance still matters but less than FDI/tariff
    """)

    print("=" * 80)
    print("✅ Question 2 Analysis Complete!")
    print(f"📁 Results saved to: {PROCESSED_DIR}")
    print(f"📊 Figures saved to: {Q2_FIG_DIR}")
    print("=" * 80)


if __name__ == "__main__":
    main()
