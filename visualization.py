"""
Visualization Utilities for Tariff Analysis
"""
from config import *
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import pandas as pd
from matplotlib import font_manager
import warnings
warnings.filterwarnings('ignore')


# Set style
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_context("paper", font_scale=1.3)
sns.set_palette("husl")


class TariffVisualizer:
    """Create publication-quality visualizations"""

    def __init__(self, output_dir):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(exist_ok=True, parents=True)
        self.dpi = VIZ_CONFIG['figure_dpi']
        self.figsize = VIZ_CONFIG['default_figsize']

    def save_fig(self, fig, filename, tight=True):
        """Save figure with consistent settings"""
        filepath = self.output_dir / filename
        if tight:
            fig.tight_layout()
        fig.savefig(filepath, dpi=self.dpi,
                    bbox_inches='tight', facecolor='white')
        print(f"   📊 Saved: {filepath}")
        plt.close(fig)

    def plot_trade_balance_map(self, df, title="US Trade Balance by Country (2024)"):
        """Plot trade balance across countries"""
        fig, ax = plt.subplots(figsize=(14, 8))

        # Sort by deficit
        df_plot = df.sort_values('Trade_Balance').head(30)

        colors = ['red' if x < 0 else 'green' for x in df_plot['Trade_Balance']]

        ax.barh(df_plot['Country'], df_plot['Trade_Balance'],
                color=colors, alpha=0.7)
        ax.axvline(x=0, color='black', linestyle='-', linewidth=0.8)
        ax.set_xlabel('Trade Balance (Million USD)',
                      fontsize=12, fontweight='bold')
        ax.set_title(title, fontsize=14, fontweight='bold')
        ax.grid(axis='x', alpha=0.3)

        return fig

    def plot_tariff_comparison(self, df, x_col, y_col, hue_col='Region',
                               title="Tariff Rates vs Trade Deficit"):
        """Scatter plot of tariffs vs economic indicators"""
        fig, ax = plt.subplots(figsize=self.figsize)

        sns.scatterplot(data=df, x=x_col, y=y_col, hue=hue_col,
                        size='Population', sizes=(50, 500), alpha=0.6, ax=ax)

        ax.set_xlabel(x_col.replace('_', ' ').title(), fontsize=12)
        ax.set_ylabel(y_col.replace('_', ' ').title(), fontsize=12)
        ax.set_title(title, fontsize=14, fontweight='bold')
        ax.legend(bbox_to_anchor=(1.05, 1), loc='upper left')

        return fig

    def plot_time_series(self, df, x_col, y_cols, title, ylabel,
                         legend_labels=None, colors=None):
        """Plot multiple time series"""
        fig, ax = plt.subplots(figsize=self.figsize)

        if not isinstance(y_cols, list):
            y_cols = [y_cols]

        for i, y_col in enumerate(y_cols):
            label = legend_labels[i] if legend_labels else y_col
            color = colors[i] if colors else None
            ax.plot(df[x_col], df[y_col], marker='o', label=label,
                    linewidth=2.5, markersize=6, color=color)

        ax.set_xlabel(x_col.replace('_', ' ').title(),
                      fontsize=12, fontweight='bold')
        ax.set_ylabel(ylabel, fontsize=12, fontweight='bold')
        ax.set_title(title, fontsize=14, fontweight='bold')
        ax.legend(loc='best', framealpha=0.9)
        ax.grid(True, alpha=0.3)

        return fig

    def plot_stacked_bar(self, df, x_col, y_cols, title, ylabel,
                         legend_labels=None, colors=None):
        """Stacked bar chart"""
        fig, ax = plt.subplots(figsize=self.figsize)

        if not isinstance(y_cols, list):
            y_cols = [y_cols]

        bottom = np.zeros(len(df))
        for i, y_col in enumerate(y_cols):
            label = legend_labels[i] if legend_labels else y_col
            color = colors[i] if colors else None
            ax.bar(df[x_col], df[y_col], bottom=bottom,
                   label=label, color=color, alpha=0.8)
            bottom += df[y_col].values

        ax.set_xlabel(x_col.replace('_', ' ').title(),
                      fontsize=12, fontweight='bold')
        ax.set_ylabel(ylabel, fontsize=12, fontweight='bold')
        ax.set_title(title, fontsize=14, fontweight='bold')
        ax.legend(loc='best')
        ax.grid(axis='y', alpha=0.3)

        return fig

    def plot_heatmap(self, data, title, xlabel, ylabel, cmap='YlOrRd',
                     annot=True, fmt='.2f'):
        """Correlation or comparison heatmap"""
        fig, ax = plt.subplots(figsize=(10, 8))

        sns.heatmap(data, annot=annot, fmt=fmt, cmap=cmap,
                    linewidths=0.5, ax=ax, cbar_kws={'label': 'Value'})

        ax.set_title(title, fontsize=14, fontweight='bold')
        ax.set_xlabel(xlabel, fontsize=12)
        ax.set_ylabel(ylabel, fontsize=12)

        return fig

    def plot_pareto_front(self, x_data, y_data, labels=None,
                          title="Pareto Frontier", xlabel="Objective 1", ylabel="Objective 2"):
        """Plot Pareto frontier for multi-objective optimization"""
        fig, ax = plt.subplots(figsize=self.figsize)

        # Plot all points
        ax.scatter(x_data, y_data, alpha=0.5, s=50,
                   c='lightblue', edgecolors='black')

        # Identify Pareto front (assuming minimization of both objectives)
        pareto_indices = []
        for i in range(len(x_data)):
            is_pareto = True
            for j in range(len(x_data)):
                if i != j:
                    if x_data[j] <= x_data[i] and y_data[j] <= y_data[i]:
                        if x_data[j] < x_data[i] or y_data[j] < y_data[i]:
                            is_pareto = False
                            break
            if is_pareto:
                pareto_indices.append(i)

        # Plot Pareto front
        pareto_x = [x_data[i] for i in pareto_indices]
        pareto_y = [y_data[i] for i in pareto_indices]

        # Sort for line plot
        sorted_indices = np.argsort(pareto_x)
        pareto_x = [pareto_x[i] for i in sorted_indices]
        pareto_y = [pareto_y[i] for i in sorted_indices]

        ax.scatter(pareto_x, pareto_y, c='red', s=100, marker='*',
                   label='Pareto Optimal', edgecolors='darkred', linewidths=1.5)
        ax.plot(pareto_x, pareto_y, 'r--', linewidth=2, alpha=0.7)

        ax.set_xlabel(xlabel, fontsize=12, fontweight='bold')
        ax.set_ylabel(ylabel, fontsize=12, fontweight='bold')
        ax.set_title(title, fontsize=14, fontweight='bold')
        ax.legend(loc='best')
        ax.grid(True, alpha=0.3)

        return fig

    def plot_sankey_flow(self, source, target, value, labels, title="Trade Flow"):
        """Sankey diagram for trade flows (requires plotly)"""
        try:
            import plotly.graph_objects as go

            fig = go.Figure(data=[go.Sankey(
                node=dict(
                    pad=15,
                    thickness=20,
                    line=dict(color="black", width=0.5),
                    label=labels,
                    color="blue"
                ),
                link=dict(
                    source=source,
                    target=target,
                    value=value
                )
            )])

            fig.update_layout(title_text=title, font_size=12, height=600)

            # Save as HTML
            output_path = self.output_dir / f"{title.replace(' ', '_')}.html"
            fig.write_html(str(output_path))
            print(f"   📊 Saved: {output_path}")

            return fig
        except ImportError:
            print("⚠️ Plotly not installed. Skipping Sankey diagram.")
            return None

    def plot_box_violin(self, df, x_col, y_col, title, ylabel, kind='box'):
        """Box plot or violin plot for distribution comparison"""
        fig, ax = plt.subplots(figsize=self.figsize)

        if kind == 'box':
            sns.boxplot(data=df, x=x_col, y=y_col, ax=ax, palette='Set2')
        else:
            sns.violinplot(data=df, x=x_col, y=y_col, ax=ax, palette='Set2')

        ax.set_xlabel(x_col.replace('_', ' ').title(),
                      fontsize=12, fontweight='bold')
        ax.set_ylabel(ylabel, fontsize=12, fontweight='bold')
        ax.set_title(title, fontsize=14, fontweight='bold')
        plt.xticks(rotation=45, ha='right')

        return fig

    def plot_forecast_with_ci(self, historical, forecast, lower_ci, upper_ci,
                              title, ylabel, x_label='Time'):
        """Plot forecast with confidence intervals"""
        fig, ax = plt.subplots(figsize=self.figsize)

        # Historical data
        hist_x = np.arange(len(historical))
        ax.plot(hist_x, historical, 'o-', label='Historical',
                color='blue', linewidth=2, markersize=6)

        # Forecast
        forecast_x = np.arange(
            len(historical), len(historical) + len(forecast))
        ax.plot(forecast_x, forecast, 's-', label='Forecast',
                color='red', linewidth=2, markersize=6)

        # Confidence interval
        ax.fill_between(forecast_x, lower_ci, upper_ci,
                        alpha=0.3, color='red', label='95% CI')

        ax.axvline(x=len(historical)-0.5, color='black',
                   linestyle='--', linewidth=1.5, alpha=0.7)

        ax.set_xlabel(x_label, fontsize=12, fontweight='bold')
        ax.set_ylabel(ylabel, fontsize=12, fontweight='bold')
        ax.set_title(title, fontsize=14, fontweight='bold')
        ax.legend(loc='best')
        ax.grid(True, alpha=0.3)

        return fig

    def plot_multi_panel(self, plot_functions, titles, layout=(2, 2)):
        """Create multi-panel figure"""
        fig, axes = plt.subplots(*layout, figsize=(16, 12))
        axes = axes.flatten() if isinstance(axes, np.ndarray) else [axes]

        for i, (plot_func, title) in enumerate(zip(plot_functions, titles)):
            if i < len(axes):
                plot_func(axes[i])
                axes[i].set_title(title, fontsize=12, fontweight='bold')

        fig.tight_layout()
        return fig


def create_summary_table(data_dict, title="Summary Statistics"):
    """Create formatted summary table"""
    df = pd.DataFrame(data_dict)

    print("\n" + "="*60)
    print(f" {title}")
    print("="*60)
    print(df.to_string(index=False))
    print("="*60 + "\n")

    return df


if __name__ == "__main__":
    print("✅ Visualization utilities loaded successfully")
