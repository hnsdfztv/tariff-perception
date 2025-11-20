"""
Question 3: Semiconductor Multi-Objective Optimization
半导体产业：关税 vs 补贴，经济效率 vs 国家安全的权衡

Models Used:
1. Multi-Objective Optimization (Pareto Frontier)
2. Cost-Benefit Analysis (CHIPS Act vs Tariff)
3. Supply Chain Security Index
4. Game Theory (US-China Chip War)
"""

from visualization import TariffVisualizer, create_summary_table
from data_loader import SectorDataGenerator, save_processed_data
from config import *
import sys
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.optimize import minimize
from sklearn.preprocessing import MinMaxScaler
import plotly.graph_objects as go
from mpl_toolkits.mplot3d import Axes3D
import warnings
warnings.filterwarnings('ignore')

sys.path.append('.')

# ==================== 1. DATA & PARAMETERS ====================


class SemiconductorAnalyzer:
    """Analyze semiconductor industry with multi-objective optimization"""

    def __init__(self):
        self.visualizer = TariffVisualizer(Q3_FIG_DIR)

        # Load data
        self.generator = SectorDataGenerator()
        self.df_chip = self.generator.generate_semiconductor_data()

        # Chip tiers
        self.tiers = ['high', 'mid', 'low']

        # Cost parameters (USD per chip)
        self.costs = {
            'high': {'domestic': 550, 'import': 500, 'tariff_rate': 0.25},
            'mid': {'domestic': 55, 'import': 50, 'tariff_rate': 0.25},
            'low': {'domestic': 5.5, 'import': 5, 'tariff_rate': 0.10},
        }

        # CHIPS Act subsidy (52 billion USD over 5 years)
        self.chips_act_subsidy = 52  # Billion USD

        # National security weights (importance)
        self.security_weights = {
            'high': 0.70,  # High-end chips critical for AI, military
            'mid': 0.25,   # Mid-tier for consumer electronics
            'low': 0.05,   # Low-end less strategic
        }

    # ==================== 2. MULTI-OBJECTIVE OPTIMIZATION ====================

    def pareto_optimization(self, n_points=50):
        """
        Multi-objective optimization:
        Objective 1: Minimize Cost (Economic Efficiency)
        Objective 2: Maximize Domestic Production Share (National Security)

        Decision Variables:
        - x_high, x_mid, x_low: Domestic production share (0-1)

        Returns Pareto frontier
        """

        # US chip demand (billion units per year)
        demand = {'high': 0.5, 'mid': 10, 'low': 50}

        pareto_solutions = []

        # Sweep weight parameter (0 = pure cost, 1 = pure security)
        for w_security in np.linspace(0, 1, n_points):
            w_cost = 1 - w_security

            # Decision: domestic share for each tier
            best_solution = None
            best_objective = float('inf')

            # Grid search (for simplicity; can use gradient-based methods)
            for x_high in np.linspace(0, 1, 11):
                for x_mid in np.linspace(0, 1, 11):
                    for x_low in np.linspace(0, 1, 11):

                        # Calculate cost
                        cost_high = (x_high * self.costs['high']['domestic'] +
                                     (1-x_high) * self.costs['high']['import'] *
                                     (1 + self.costs['high']['tariff_rate'])) * demand['high']
                        cost_mid = (x_mid * self.costs['mid']['domestic'] +
                                    (1-x_mid) * self.costs['mid']['import'] *
                                    (1 + self.costs['mid']['tariff_rate'])) * demand['mid']
                        cost_low = (x_low * self.costs['low']['domestic'] +
                                    (1-x_low) * self.costs['low']['import'] *
                                    (1 + self.costs['low']['tariff_rate'])) * demand['low']

                        total_cost = cost_high + cost_mid + cost_low  # Billion USD

                        # Calculate security score (weighted domestic share)
                        security_score = (x_high * self.security_weights['high'] +
                                          x_mid * self.security_weights['mid'] +
                                          x_low * self.security_weights['low'])

                        # Combined objective (weighted sum)
                        # Normalize cost (assume max cost ~1000B, security max 1)
                        normalized_cost = total_cost / 500
                        normalized_security = 1 - security_score  # Convert to minimization

                        objective = w_cost * normalized_cost + w_security * normalized_security

                        if objective < best_objective:
                            best_objective = objective
                            best_solution = {
                                'w_security': w_security,
                                'x_high': x_high,
                                'x_mid': x_mid,
                                'x_low': x_low,
                                'total_cost_billion': total_cost,
                                'security_score': security_score,
                            }

            if best_solution:
                pareto_solutions.append(best_solution)

        return pd.DataFrame(pareto_solutions)

    # ==================== 3. POLICY COMPARISON ====================

    def compare_policies(self):
        """
        Compare 3 policy scenarios:
        1. Pure Subsidy (CHIPS Act)
        2. Pure Tariff (25% on imports)
        3. Hybrid (Subsidy + Tariff)
        """

        demand = {'high': 0.5, 'mid': 10, 'low': 50}  # Billion units

        scenarios = []

        # Scenario 1: CHIPS Act Subsidy
        # Subsidy reduces domestic cost by 20%
        subsidy_effect = 0.80

        domestic_share_subsidy = {
            'high': 0.25,  # Still hard to compete with Taiwan
            'mid': 0.40,   # More feasible
            'low': 0.30,   # Commodity chips
        }

        cost_subsidy = sum(
            domestic_share_subsidy[tier] * self.costs[tier]['domestic'] * subsidy_effect * demand[tier] +
            (1 - domestic_share_subsidy[tier]) *
            self.costs[tier]['import'] * demand[tier]
            for tier in self.tiers
        )

        security_subsidy = sum(
            domestic_share_subsidy[tier] * self.security_weights[tier]
            for tier in self.tiers
        )

        scenarios.append({
            'Policy': 'CHIPS Act Subsidy',
            'High_Domestic_%': domestic_share_subsidy['high'] * 100,
            'Mid_Domestic_%': domestic_share_subsidy['mid'] * 100,
            'Low_Domestic_%': domestic_share_subsidy['low'] * 100,
            'Total_Cost_Billion': cost_subsidy,
            'Security_Score': security_subsidy,
            'Govt_Spending_Billion': self.chips_act_subsidy,
        })

        # Scenario 2: Pure Tariff
        # Tariff makes imports expensive, shifts to domestic
        tariff_25 = 0.25

        # Domestic becomes competitive
        domestic_share_tariff = {
            'high': 0.15,  # Still limited by capability
            'mid': 0.50,   # Big shift
            'low': 0.60,   # Largest shift
        }

        cost_tariff = sum(
            domestic_share_tariff[tier] * self.costs[tier]['domestic'] * demand[tier] +
            (1 - domestic_share_tariff[tier]) * self.costs[tier]['import'] *
            (1 + self.costs[tier]['tariff_rate']) * demand[tier]
            for tier in self.tiers
        )

        security_tariff = sum(
            domestic_share_tariff[tier] * self.security_weights[tier]
            for tier in self.tiers
        )

        # Tariff revenue
        tariff_revenue = sum(
            (1 - domestic_share_tariff[tier]) * self.costs[tier]['import'] *
            self.costs[tier]['tariff_rate'] * demand[tier]
            for tier in self.tiers
        )

        scenarios.append({
            'Policy': 'Pure Tariff (25%)',
            'High_Domestic_%': domestic_share_tariff['high'] * 100,
            'Mid_Domestic_%': domestic_share_tariff['mid'] * 100,
            'Low_Domestic_%': domestic_share_tariff['low'] * 100,
            'Total_Cost_Billion': cost_tariff,
            'Security_Score': security_tariff,
            'Govt_Spending_Billion': -tariff_revenue,  # Negative = revenue
        })

        # Scenario 3: Hybrid
        domestic_share_hybrid = {
            'high': 0.30,
            'mid': 0.55,
            'low': 0.50,
        }

        cost_hybrid = sum(
            domestic_share_hybrid[tier] * self.costs[tier]['domestic'] * subsidy_effect * demand[tier] +
            (1 - domestic_share_hybrid[tier]) * self.costs[tier]['import'] *
            (1 + self.costs[tier]['tariff_rate']) * demand[tier]
            for tier in self.tiers
        )

        security_hybrid = sum(
            domestic_share_hybrid[tier] * self.security_weights[tier]
            for tier in self.tiers
        )

        tariff_revenue_hybrid = sum(
            (1 - domestic_share_hybrid[tier]) * self.costs[tier]['import'] *
            self.costs[tier]['tariff_rate'] * demand[tier]
            for tier in self.tiers
        )

        scenarios.append({
            'Policy': 'Hybrid (Subsidy + Tariff)',
            'High_Domestic_%': domestic_share_hybrid['high'] * 100,
            'Mid_Domestic_%': domestic_share_hybrid['mid'] * 100,
            'Low_Domestic_%': domestic_share_hybrid['low'] * 100,
            'Total_Cost_Billion': cost_hybrid,
            'Security_Score': security_hybrid,
            'Govt_Spending_Billion': self.chips_act_subsidy * 0.6 - tariff_revenue_hybrid,
        })

        return pd.DataFrame(scenarios)

    # ==================== 4. EXPORT CONTROL IMPACT ====================

    def export_control_analysis(self):
        """
        Analyze impact of US export controls on high-end chips to China
        """

        # Pre-control: China imports ~40% of US high-end chip production
        us_high_production = 0.2  # Billion units
        china_import_share = 0.40

        # Post-control: Ban reduces to ~5%
        china_import_share_post = 0.05

        # China domestic substitution (inferior quality but available)
        china_domestic_substitute = 0.15  # Can produce 15% of original import

        # US revenue loss
        revenue_loss = (china_import_share -
                        china_import_share_post) * us_high_production * 500

        # China cost increase (domestic chips 30% more expensive)
        china_cost_increase = (china_import_share -
                               china_domestic_substitute) * 0.30 * 0.2 * 500

        return {
            'US_Revenue_Loss_Billion': revenue_loss,
            'China_Cost_Increase_Billion': china_cost_increase,
            'China_Substitution_Rate': china_domestic_substitute / china_import_share,
        }

    # ==================== 5. VISUALIZATION ====================

    def visualize_eda(self):
        """Exploratory Data Analysis for Semiconductor Data"""

        df = self.df_chip.copy()

        # EDA Figure 1: Production by Tier and Country Heatmap
        fig, axes = plt.subplots(1, 3, figsize=(18, 6))

        for idx, tier in enumerate(self.tiers):
            df_tier = df[df['Tier'] == tier]
            pivot = df_tier.pivot_table(values='Production_Billion_units',
                                        index='Country', columns='Year')

            sns.heatmap(pivot, annot=True, fmt='.1f', cmap='YlOrRd',
                        ax=axes[idx], cbar_kws={'label': 'Billion Units'})
            axes[idx].set_title(f'{tier.upper()}-End Chip Production\n(2015-2025)',
                                fontweight='bold', fontsize=12)
            axes[idx].set_xlabel('Year', fontweight='bold')
            axes[idx].set_ylabel('Country', fontweight='bold')

        fig.tight_layout()
        self.visualizer.save_fig(
            fig, '00_EDA_production_heatmap.png', tight=False)
        print("   📊 Saved: 00_EDA_production_heatmap.png")

        # EDA Figure 2: Cost Distribution by Tier (Violin Plot)
        fig, ax = plt.subplots(figsize=(12, 7))

        # Calculate effective costs
        cost_data = []
        for tier in self.tiers:
            domestic_cost = self.costs[tier]['domestic']
            import_cost_with_tariff = self.costs[tier]['import'] * (
                1 + self.costs[tier]['tariff_rate'])

            cost_data.append(
                {'Tier': tier.upper(), 'Type': 'Domestic', 'Cost': domestic_cost})
            cost_data.append(
                {'Tier': tier.upper(), 'Type': 'Import+Tariff', 'Cost': import_cost_with_tariff})
            cost_data.append({'Tier': tier.upper(
            ), 'Type': 'Import (No Tariff)', 'Cost': self.costs[tier]['import']})

        df_cost = pd.DataFrame(cost_data)

        sns.barplot(data=df_cost, x='Tier', y='Cost',
                    hue='Type', ax=ax, palette='Set2')
        ax.set_ylabel('Cost per Chip (USD)', fontweight='bold', fontsize=12)
        ax.set_xlabel('Chip Tier', fontweight='bold', fontsize=12)
        ax.set_title('Cost Comparison: Domestic vs Import (with/without Tariff)',
                     fontweight='bold', fontsize=14, pad=15)
        ax.legend(title='Production Type', fontsize=10)
        ax.grid(axis='y', alpha=0.3)

        # Add value labels on bars
        for container in ax.containers:
            ax.bar_label(container, fmt='$%.0f', padding=3)

        self.visualizer.save_fig(fig, '00_EDA_cost_comparison.png')
        print("   📊 Saved: 00_EDA_cost_comparison.png")

        # EDA Figure 3: Market Share Evolution
        fig, axes = plt.subplots(1, 3, figsize=(18, 6))

        for idx, tier in enumerate(self.tiers):
            df_tier = df[df['Tier'] == tier]

            for country in df_tier['Country'].unique():
                df_country = df_tier[df_tier['Country'] == country]
                axes[idx].plot(df_country['Year'], df_country['Production_Billion_units'],
                               marker='o', linewidth=2.5, label=country, alpha=0.8)

            axes[idx].set_xlabel('Year', fontweight='bold', fontsize=11)
            axes[idx].set_ylabel('Production (Billion Units)',
                                 fontweight='bold', fontsize=11)
            axes[idx].set_title(f'{tier.upper()}-End Chip Market Evolution',
                                fontweight='bold', fontsize=12)
            axes[idx].legend(loc='best', fontsize=9)
            axes[idx].grid(True, alpha=0.3)

            # Highlight 2025 (tariff year)
            axes[idx].axvline(2025, color='red',
                              linestyle='--', alpha=0.6, linewidth=2)
            axes[idx].text(2025, axes[idx].get_ylim()[1]*0.95, 'Trump Tariff',
                           ha='center', va='top', fontsize=9, color='red', fontweight='bold')

        fig.tight_layout()
        self.visualizer.save_fig(
            fig, '00_EDA_market_evolution.png', tight=False)
        print("   📊 Saved: 00_EDA_market_evolution.png")

    def visualize_results(self, df_pareto, df_policies):
        """Create comprehensive visualizations with enhanced styling"""

        # 1. Pareto Frontier
        fig, ax = plt.subplots(figsize=(12, 8))

        scatter = ax.scatter(df_pareto['total_cost_billion'],
                             df_pareto['security_score'],
                             c=df_pareto['w_security'],
                             cmap='RdYlGn', s=100, alpha=0.7, edgecolors='black')

        # Highlight optimal points
        optimal_indices = []
        for i in range(len(df_pareto)):
            is_optimal = True
            for j in range(len(df_pareto)):
                if i != j:
                    # Check if j dominates i
                    if (df_pareto.iloc[j]['total_cost_billion'] <= df_pareto.iloc[i]['total_cost_billion'] and
                            df_pareto.iloc[j]['security_score'] >= df_pareto.iloc[i]['security_score']):
                        if (df_pareto.iloc[j]['total_cost_billion'] < df_pareto.iloc[i]['total_cost_billion'] or
                                df_pareto.iloc[j]['security_score'] > df_pareto.iloc[i]['security_score']):
                            is_optimal = False
                            break
            if is_optimal:
                optimal_indices.append(i)

        # Plot Pareto front
        pareto_points = df_pareto.iloc[optimal_indices].sort_values(
            'total_cost_billion')
        ax.plot(pareto_points['total_cost_billion'], pareto_points['security_score'],
                'r-', linewidth=3, label='Pareto Frontier', zorder=5)

        ax.set_xlabel('Total Cost (Billion USD)',
                      fontweight='bold', fontsize=12)
        ax.set_ylabel('National Security Score',
                      fontweight='bold', fontsize=12)
        ax.set_title('Multi-Objective Optimization: Cost vs. Security Trade-off',
                     fontweight='bold', fontsize=14)

        cbar = plt.colorbar(scatter, ax=ax)
        cbar.set_label('Security Weight', fontweight='bold')
        ax.legend(loc='best')
        ax.grid(True, alpha=0.3)

        self.visualizer.save_fig(fig, '01_pareto_frontier.png')

        # 2. Policy Comparison (Radar Chart)
        fig, ax = plt.subplots(
            figsize=(10, 10), subplot_kw=dict(projection='polar'))

        categories = ['High-End\nDomestic%', 'Mid-Tier\nDomestic%', 'Low-End\nDomestic%',
                      'Security\nScore', '1/Cost\n(scaled)']
        N = len(categories)
        angles = [n / float(N) * 2 * np.pi for n in range(N)]
        angles += angles[:1]

        for idx, row in df_policies.iterrows():
            values = [
                row['High_Domestic_%'] / 100,
                row['Mid_Domestic_%'] / 100,
                row['Low_Domestic_%'] / 100,
                row['Security_Score'],
                # Inverse cost (higher is better)
                1 / (row['Total_Cost_Billion'] / 100),
            ]
            values += values[:1]

            ax.plot(angles, values, 'o-', linewidth=2, label=row['Policy'])
            ax.fill(angles, values, alpha=0.15)

        ax.set_xticks(angles[:-1])
        ax.set_xticklabels(categories, fontsize=10)
        ax.set_ylim(0, 1)
        ax.set_title('Policy Comparison: Multi-Dimensional Performance',
                     fontweight='bold', fontsize=14, pad=20)
        ax.legend(loc='upper right', bbox_to_anchor=(1.3, 1.1))
        ax.grid(True)

        self.visualizer.save_fig(fig, '02_policy_radar_chart.png')

        # 3. Domestic Share by Tier (Grouped Bar)
        fig, ax = plt.subplots(figsize=(12, 7))

        x = np.arange(len(self.tiers))
        width = 0.25

        for i, row in df_policies.iterrows():
            values = [row['High_Domestic_%'],
                      row['Mid_Domestic_%'], row['Low_Domestic_%']]
            ax.bar(x + i*width, values, width, label=row['Policy'], alpha=0.8)

        ax.set_xlabel('Chip Tier', fontweight='bold', fontsize=12)
        ax.set_ylabel('Domestic Production Share (%)',
                      fontweight='bold', fontsize=12)
        ax.set_title('Domestic Production Share by Chip Tier and Policy',
                     fontweight='bold', fontsize=14)
        ax.set_xticks(x + width)
        ax.set_xticklabels(['High-End', 'Mid-Tier', 'Low-End'])
        ax.legend()
        ax.grid(axis='y', alpha=0.3)

        self.visualizer.save_fig(fig, '03_domestic_share_by_tier.png')

        # 4. Cost-Security Scatter with Policies
        fig, ax = plt.subplots(figsize=(12, 8))

        ax.scatter(df_pareto['total_cost_billion'], df_pareto['security_score'],
                   c='lightblue', s=50, alpha=0.3, label='All Solutions')

        # Plot policy points
        for idx, row in df_policies.iterrows():
            ax.scatter(row['Total_Cost_Billion'], row['Security_Score'],
                       s=400, marker='*', edgecolors='black', linewidths=2,
                       label=row['Policy'], zorder=10)
            ax.annotate(row['Policy'],
                        (row['Total_Cost_Billion'], row['Security_Score']),
                        xytext=(10, 10), textcoords='offset points',
                        fontsize=10, fontweight='bold',
                        bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))

        ax.set_xlabel('Total Cost (Billion USD)',
                      fontweight='bold', fontsize=12)
        ax.set_ylabel('National Security Score',
                      fontweight='bold', fontsize=12)
        ax.set_title('Policy Positioning in Cost-Security Space',
                     fontweight='bold', fontsize=14)
        ax.legend(loc='best')
        ax.grid(True, alpha=0.3)

        self.visualizer.save_fig(fig, '04_policy_positioning.png')

        # 5. 3D Pareto Frontier (High/Mid/Low Domestic Share)
        fig = plt.figure(figsize=(14, 10))
        ax = fig.add_subplot(111, projection='3d')

        # Sample points for clarity
        sample_indices = np.linspace(
            0, len(df_pareto)-1, min(100, len(df_pareto)), dtype=int)
        df_sample = df_pareto.iloc[sample_indices]

        scatter = ax.scatter(df_sample['x_high'], df_sample['x_mid'], df_sample['x_low'],
                             c=df_sample['security_score'], cmap='viridis', s=80, alpha=0.6,
                             edgecolors='black', linewidths=0.5)

        ax.set_xlabel('High-End Domestic Share',
                      fontweight='bold', fontsize=11)
        ax.set_ylabel('Mid-Tier Domestic Share',
                      fontweight='bold', fontsize=11)
        ax.set_zlabel('Low-End Domestic Share', fontweight='bold', fontsize=11)
        ax.set_title('3D Pareto Frontier: Optimal Domestic Production Mix\n(Color = Security Score)',
                     fontweight='bold', fontsize=13, pad=20)

        cbar = plt.colorbar(scatter, ax=ax, pad=0.1, shrink=0.8)
        cbar.set_label('Security Score', fontweight='bold')

        self.visualizer.save_fig(fig, '05_3d_pareto_frontier.png')
        print("   📊 Saved: 05_3d_pareto_frontier.png")

        # 6. Policy Effectiveness Heatmap
        fig, ax = plt.subplots(figsize=(10, 6))

        # Create metrics matrix
        metrics_data = []
        for idx, row in df_policies.iterrows():
            metrics_data.append({
                'Policy': row['Policy'],
                'High-End\nSelf-Sufficiency': row['High_Domestic_%'] / 100,
                'Mid-Tier\nSelf-Sufficiency': row['Mid_Domestic_%'] / 100,
                'Low-End\nSelf-Sufficiency': row['Low_Domestic_%'] / 100,
                'Security\nScore': row['Security_Score'],
                'Cost\nEfficiency': 1 - (row['Total_Cost_Billion'] - df_policies['Total_Cost_Billion'].min()) /
                (df_policies['Total_Cost_Billion'].max() -
                 df_policies['Total_Cost_Billion'].min())
            })

        df_metrics = pd.DataFrame(metrics_data)
        df_metrics_plot = df_metrics.set_index('Policy')

        sns.heatmap(df_metrics_plot, annot=True, fmt='.2f', cmap='RdYlGn',
                    center=0.5, vmin=0, vmax=1, linewidths=1, cbar_kws={'label': 'Performance Score'},
                    ax=ax)
        ax.set_title('Policy Effectiveness Matrix\n(Higher = Better)',
                     fontweight='bold', fontsize=14, pad=15)
        ax.set_xlabel('')
        ax.set_ylabel('Policy Scenario', fontweight='bold', fontsize=12)

        plt.setp(ax.get_xticklabels(), rotation=30, ha='right')

        self.visualizer.save_fig(fig, '06_policy_effectiveness_heatmap.png')
        print("   📊 Saved: 06_policy_effectiveness_heatmap.png")

        # 7. Supply Chain Flow Sankey Diagram (Pure Tariff Scenario)
        tariff_policy = df_policies[df_policies['Policy']
                                    == 'Pure Tariff (25%)'].iloc[0]

        # Calculate flows
        demand = {'high': 0.5, 'mid': 10, 'low': 50}  # Billion units

        # Sources: Domestic + Import for each tier
        labels = ['HIGH\nDomestic', 'HIGH\nImport', 'MID\nDomestic', 'MID\nImport',
                  'LOW\nDomestic', 'LOW\nImport', 'US Market\n(HIGH)', 'US Market\n(MID)', 'US Market\n(LOW)']

        source = []
        target = []
        value = []
        colors = []

        # High-end flows
        high_domestic = demand['high'] * tariff_policy['High_Domestic_%'] / 100
        high_import = demand['high'] * \
            (1 - tariff_policy['High_Domestic_%'] / 100)
        source.extend([0, 1])
        target.extend([6, 6])
        value.extend([high_domestic, high_import])
        colors.extend(['rgba(76,175,80,0.4)', 'rgba(255,152,0,0.4)'])

        # Mid-tier flows
        mid_domestic = demand['mid'] * tariff_policy['Mid_Domestic_%'] / 100
        mid_import = demand['mid'] * \
            (1 - tariff_policy['Mid_Domestic_%'] / 100)
        source.extend([2, 3])
        target.extend([7, 7])
        value.extend([mid_domestic, mid_import])
        colors.extend(['rgba(76,175,80,0.4)', 'rgba(255,152,0,0.4)'])

        # Low-end flows
        low_domestic = demand['low'] * tariff_policy['Low_Domestic_%'] / 100
        low_import = demand['low'] * \
            (1 - tariff_policy['Low_Domestic_%'] / 100)
        source.extend([4, 5])
        target.extend([8, 8])
        value.extend([low_domestic, low_import])
        colors.extend(['rgba(76,175,80,0.4)', 'rgba(255,152,0,0.4)'])

        fig_sankey = go.Figure(data=[go.Sankey(
            node=dict(
                pad=15,
                thickness=20,
                line=dict(color="black", width=0.5),
                label=labels,
                color=['#4CAF50', '#FF9800', '#4CAF50', '#FF9800', '#4CAF50', '#FF9800',
                       '#2196F3', '#2196F3', '#2196F3']
            ),
            link=dict(
                source=source,
                target=target,
                value=value,
                color=colors
            )
        )])

        fig_sankey.update_layout(
            title_text="US Semiconductor Supply Chain Flow: Pure Tariff Scenario<br><sub>Green=Domestic, Orange=Import</sub>",
            font_size=12,
            height=600
        )

        sankey_html = os.path.join(Q3_FIG_DIR, '07_sankey_supply_chain.html')
        fig_sankey.write_html(sankey_html)
        print(f"   📊 Saved: 07_sankey_supply_chain.html (interactive)")

        # 8. Trade-off Curve: Cost vs Security with Annotations
        fig, ax = plt.subplots(figsize=(12, 8))

        # Sort by cost for smooth curve
        df_sorted = df_pareto.sort_values('total_cost_billion')

        # Plot scatter with gradient color
        scatter = ax.scatter(df_sorted['total_cost_billion'], df_sorted['security_score'],
                             c=df_sorted.index, cmap='twilight', s=60, alpha=0.6, edgecolors='none')

        # Fit and plot smooth curve if cost varies
        from scipy.interpolate import make_interp_spline
        cost_range = df_sorted['total_cost_billion'].max(
        ) - df_sorted['total_cost_billion'].min()
        if len(df_sorted) > 10 and cost_range > 1:  # Only if cost actually varies
            x_smooth = np.linspace(df_sorted['total_cost_billion'].min(),
                                   df_sorted['total_cost_billion'].max(), 300)
            # Sample every 5th point for smoothing
            sample_idx = np.linspace(
                0, len(df_sorted)-1, min(50, len(df_sorted)), dtype=int)
            df_sample = df_sorted.iloc[sample_idx]
            # Remove duplicates for interpolation
            df_sample = df_sample.drop_duplicates(subset='total_cost_billion')
            if len(df_sample) > 3:
                spl = make_interp_spline(
                    df_sample['total_cost_billion'], df_sample['security_score'], k=min(3, len(df_sample)-1))
                y_smooth = spl(x_smooth)
                ax.plot(x_smooth, y_smooth, 'r-', linewidth=2.5,
                        alpha=0.7, label='Trade-off Curve')
        else:
            # If cost doesn't vary, just show vertical line at that cost
            ax.axvline(df_sorted['total_cost_billion'].iloc[0], color='r', linestyle='-',
                       linewidth=2.5, alpha=0.7, label='Cost Constraint')

        # Annotate policy points
        for idx, row in df_policies.iterrows():
            ax.scatter(row['Total_Cost_Billion'], row['Security_Score'],
                       s=500, marker='D', edgecolors='black', linewidths=2.5, zorder=10,
                       label=row['Policy'].replace('_', ' '))
            ax.annotate(row['Policy'].replace('_', '\n'),
                        (row['Total_Cost_Billion'], row['Security_Score']),
                        xytext=(20, -15), textcoords='offset points',
                        fontsize=9, fontweight='bold',
                        arrowprops=dict(arrowstyle='->', lw=1.5),
                        bbox=dict(boxstyle='round,pad=0.5', facecolor='yellow', alpha=0.7))

        ax.set_xlabel('Total Economic Cost (Billion USD/year)',
                      fontweight='bold', fontsize=12)
        ax.set_ylabel('National Security Score (0-1 scale)',
                      fontweight='bold', fontsize=12)
        ax.set_title('Pareto Trade-off: Economic Efficiency vs National Security\n"You Cannot Have It All"',
                     fontweight='bold', fontsize=14, pad=15)
        ax.legend(loc='lower right', fontsize=10)
        ax.grid(True, alpha=0.3, linestyle='--')

        # Add quadrants
        median_cost = df_pareto['total_cost_billion'].median()
        median_security = df_pareto['security_score'].median()
        ax.axhline(median_security, color='gray', linestyle=':', alpha=0.4)
        ax.axvline(median_cost, color='gray', linestyle=':', alpha=0.4)

        ax.text(ax.get_xlim()[0]*1.02, ax.get_ylim()[1]*0.98, 'Ideal\n(Low Cost + High Security)',
                fontsize=9, style='italic', alpha=0.6,
                bbox=dict(boxstyle='round', facecolor='lightgreen', alpha=0.3))

        self.visualizer.save_fig(fig, '08_tradeoff_curve_annotated.png')
        print("   📊 Saved: 08_tradeoff_curve_annotated.png")

        print(
            f"\n✅ Generated 8+ visualizations (including 1 interactive HTML) in {Q3_FIG_DIR}")


# ==================== 6. MAIN EXECUTION ====================

def main():
    print("=" * 80)
    print(" " * 12 + "QUESTION 3: SEMICONDUCTOR INDUSTRY ANALYSIS")
    print("=" * 80)

    analyzer = SemiconductorAnalyzer()

    # Step 0: EDA
    print("\n🔍 Step 0: Exploratory Data Analysis...")
    analyzer.visualize_eda()

    # Step 1: Pareto Optimization
    print("\n🎯 Step 1: Multi-Objective Optimization (Pareto Frontier)...")
    df_pareto = analyzer.pareto_optimization(n_points=50)

    print(f"   Generated {len(df_pareto)} solutions")
    print(
        f"   Cost Range: ${df_pareto['total_cost_billion'].min():.1f}B - ${df_pareto['total_cost_billion'].max():.1f}B")
    print(
        f"   Security Range: {df_pareto['security_score'].min():.3f} - {df_pareto['security_score'].max():.3f}")

    save_processed_data(df_pareto, 'Q3_pareto_solutions.csv')

    # Step 2: Policy Comparison
    print("\n📊 Step 2: Comparing Policy Scenarios...")
    df_policies = analyzer.compare_policies()

    create_summary_table(df_policies[['Policy', 'High_Domestic_%', 'Mid_Domestic_%',
                                      'Low_Domestic_%', 'Security_Score', 'Total_Cost_Billion']],
                         "Policy Comparison Results")

    save_processed_data(df_policies, 'Q3_policy_comparison.csv')

    # Step 3: Export Control Impact
    print("\n🚫 Step 3: Analyzing Export Control Impact...")
    export_impact = analyzer.export_control_analysis()
    print(
        f"   US Revenue Loss: ${export_impact['US_Revenue_Loss_Billion']:.2f}B")
    print(
        f"   China Cost Increase: ${export_impact['China_Cost_Increase_Billion']:.2f}B")
    print(
        f"   China Substitution Rate: {export_impact['China_Substitution_Rate']*100:.1f}%")

    # Step 4: Visualization
    print("\n📈 Step 4: Generating Visualizations...")
    analyzer.visualize_results(df_pareto, df_policies)

    # Final Summary
    print("\n" + "=" * 80)
    print(" " * 30 + "KEY FINDINGS")
    print("=" * 80)

    # Find balanced solution (mid-point on Pareto frontier)
    mid_idx = len(df_pareto) // 2
    balanced = df_pareto.iloc[mid_idx]

    best_security = df_pareto.loc[df_pareto['security_score'].idxmax()]
    lowest_cost = df_pareto.loc[df_pareto['total_cost_billion'].idxmin()]

    print(f"""
    1. Pareto Frontier Analysis:
       - Pure Cost Optimization: ${lowest_cost['total_cost_billion']:.1f}B, Security {lowest_cost['security_score']:.3f}
       - Pure Security Optimization: ${best_security['total_cost_billion']:.1f}B, Security {best_security['security_score']:.3f}
       - Balanced Solution: ${balanced['total_cost_billion']:.1f}B, Security {balanced['security_score']:.3f}
    
    2. Policy Effectiveness:
       - CHIPS Act: Security {df_policies.iloc[0]['Security_Score']:.3f}, Cost ${df_policies.iloc[0]['Total_Cost_Billion']:.1f}B
       - Pure Tariff: Security {df_policies.iloc[1]['Security_Score']:.3f}, Cost ${df_policies.iloc[1]['Total_Cost_Billion']:.1f}B
       - Hybrid: Security {df_policies.iloc[2]['Security_Score']:.3f}, Cost ${df_policies.iloc[2]['Total_Cost_Billion']:.1f}B
    
    3. Export Control Impact:
       - US loses ${export_impact['US_Revenue_Loss_Billion']:.1f}B in revenue
       - China forced to substitute (only {export_impact['China_Substitution_Rate']*100:.0f}% success rate)
       - Technology gap remains (30% cost premium for domestic chips)
    
    4. Recommendation:
       - Hybrid policy dominates pure approaches
       - High-end chips: Focus on subsidies (capability gap too large)
       - Mid/Low-end chips: Tariffs more effective (cost-competitive)
    """)

    print("=" * 80)
    print("✅ Question 3 Analysis Complete!")
    print(f"📁 Results saved to: {PROCESSED_DIR}")
    print(f"📊 Figures saved to: {Q3_FIG_DIR}")
    print("=" * 80)


if __name__ == "__main__":
    main()
