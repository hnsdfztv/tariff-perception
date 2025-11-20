"""
Data Loading and Preprocessing Utilities
"""
from config import *
import pandas as pd
import numpy as np
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')


class TariffDataLoader:
    """Load and preprocess tariff and trade data"""

    def __init__(self):
        self.data_dir = DATA_DIR
        self.kaggle_path = KAGGLE_DATA

    def load_kaggle_data(self):
        """Load Kaggle tariff data with population"""
        df = pd.read_csv(self.kaggle_path, sep=';', encoding='utf-8')

        # Clean column names
        df.columns = df.columns.str.strip()

        # Convert numeric columns
        numeric_cols = ['US 2024 Deficit', 'US 2024 Exports',
                        'US 2024 Imports (Customs Basis)', 'Population']
        for col in numeric_cols:
            if col in df.columns:
                # Remove commas and convert
                df[col] = df[col].astype(str).str.replace(
                    ',', '').str.replace(' ', '')
                df[col] = pd.to_numeric(df[col], errors='coerce')

        # Parse tariff percentages
        df['Trump_Tariff_Rate'] = df['Trump Tariffs Alleged'].str.rstrip(
            '%').astype(float) / 100
        df['Response_Tariff_Rate'] = df['Trump Response'].str.rstrip(
            '%').astype(float) / 100

        # Calculate trade balance
        df['Trade_Balance'] = df['US 2024 Exports'] - \
            df['US 2024 Imports (Customs Basis)']

        # Add region classification
        df['Region'] = df['Country'].apply(self._classify_region)

        return df

    def _classify_region(self, country):
        """Classify country by region"""
        asia = ['China', 'Japan', 'South Korea', 'Taiwan', 'India', 'Vietnam', 'Thailand',
                'Malaysia', 'Singapore', 'Indonesia', 'Philippines', 'Cambodia', 'Bangladesh']
        europe = ['Germany', 'United Kingdom', 'France', 'Italy', 'Spain', 'Netherlands',
                  'Belgium', 'Poland', 'Sweden', 'Switzerland', 'Austria']
        north_america = ['Canada', 'Mexico']
        south_america = ['Brazil', 'Argentina', 'Chile', 'Colombia', 'Peru']

        if country in asia:
            return 'Asia'
        elif country in europe:
            return 'Europe'
        elif country in north_america:
            return 'North America'
        elif country in south_america:
            return 'South America'
        else:
            return 'Other'

    def load_annual_tariff_data(self, year):
        """Load annual tariff database"""
        file_path = self.data_dir / f"tariff_database_{year}.xlsx"
        if file_path.exists():
            try:
                df = pd.read_excel(file_path)
                return df
            except Exception as e:
                print(f"Error loading {year} data: {e}")
                return None
        else:
            print(f"File not found: {file_path}")
            return None

    def get_top_deficit_countries(self, n=20):
        """Get top N countries by trade deficit with US"""
        df = self.load_kaggle_data()
        df_deficit = df[df['US 2024 Deficit'] < 0].copy()
        df_deficit['Deficit_Abs'] = df_deficit['US 2024 Deficit'].abs()
        return df_deficit.nlargest(n, 'Deficit_Abs')

    def get_sector_countries(self, sector):
        """Get relevant countries for specific sector"""
        if sector == 'soybean':
            return ['China', 'Brazil', 'Argentina', 'United States']
        elif sector == 'automobile':
            return ['United States', 'Japan', 'Germany', 'South Korea', 'Mexico', 'China']
        elif sector == 'semiconductor':
            return ['United States', 'China', 'Taiwan', 'South Korea', 'Japan', 'Netherlands']
        else:
            return []


class SectorDataGenerator:
    """Generate simulated sector-specific data"""

    def __init__(self, seed=42):
        np.random.seed(seed)

    def generate_soybean_data(self, years=range(2015, 2026)):
        """Generate historical and projected soybean trade data"""

        # Base production (million metric tons)
        base_production = {
            'United States': 120,
            'Brazil': 140,
            'Argentina': 50,
        }

        # Base export to China (% of production)
        export_share_china = {
            'United States': 0.35,  # Before trade war was ~60%, dropped significantly
            'Brazil': 0.65,
            'Argentina': 0.15,
        }

        data_list = []
        for year in years:
            for country, base_prod in base_production.items():
                # Add growth trend
                growth_rate = 0.02 if country == 'Brazil' else 0.01
                production = base_prod * (1 + growth_rate) ** (year - 2015)

                # Add trade war effect for US (2018 onwards)
                if country == 'United States' and year >= 2018:
                    trade_war_penalty = 0.85 if year < 2020 else 0.90
                else:
                    trade_war_penalty = 1.0

                # Calculate exports
                export_to_china = production * \
                    export_share_china[country] * trade_war_penalty
                export_to_others = production * 0.3

                # Price (USD/ton) with some variation
                base_price = 450
                price = base_price + \
                    np.random.normal(0, 30) + (year - 2015) * 5

                data_list.append({
                    'Year': year,
                    'Country': country,
                    'Production_MT': production,
                    'Export_to_China_MT': export_to_china,
                    'Export_to_Others_MT': export_to_others,
                    'Price_USD_per_ton': price,
                    'Export_Value_China_Million_USD': export_to_china * price,
                    'Export_Value_Others_Million_USD': export_to_others * price,
                })

        return pd.DataFrame(data_list)

    def generate_automobile_data(self, years=range(2015, 2026)):
        """Generate automobile trade and production data"""

        base_data = {
            'Japan': {'production': 9000, 'export_us_share': 0.35, 'fdi_us': 15},
            'Germany': {'production': 4500, 'export_us_share': 0.15, 'fdi_us': 8},
            'South Korea': {'production': 3800, 'export_us_share': 0.20, 'fdi_us': 5},
            'Mexico': {'production': 3500, 'export_us_share': 0.75, 'fdi_us': 25},
        }

        data_list = []
        for year in years:
            for country, data in base_data.items():
                production = data['production'] * (1.01 ** (year - 2015))
                export_to_us = production * data['export_us_share']
                fdi_production = data['fdi_us'] * (1.03 ** (year - 2015))

                # Average price per vehicle
                avg_price = 35000 if country != 'Mexico' else 28000

                data_list.append({
                    'Year': year,
                    'Country': country,
                    'Production_1000units': production,
                    'Export_to_US_1000units': export_to_us,
                    'FDI_Production_US_1000units': fdi_production,
                    'Avg_Price_USD': avg_price,
                    'Export_Value_Billion_USD': export_to_us * avg_price / 1e6,
                })

        return pd.DataFrame(data_list)

    def generate_semiconductor_data(self, years=range(2015, 2026)):
        """Generate semiconductor production and trade data"""

        countries_data = {
            'Taiwan': {'high': 40, 'mid': 30, 'low': 20},
            'South Korea': {'high': 25, 'mid': 35, 'low': 25},
            'China': {'high': 5, 'mid': 25, 'low': 50},
            'United States': {'high': 15, 'mid': 20, 'low': 10},
            'Japan': {'high': 10, 'mid': 15, 'low': 15},
        }

        data_list = []
        for year in years:
            for country, shares in countries_data.items():
                for tier in ['high', 'mid', 'low']:
                    production = shares[tier] * (1.05 ** (year - 2015))

                    # Price per chip (USD)
                    tier_prices = {'high': 500, 'mid': 50, 'low': 5}
                    price = tier_prices[tier]

                    # Export to US (% of production)
                    export_share = 0.40 if country != 'United States' else 0

                    # Apply export controls for China high-end (2022+)
                    if country == 'China' and tier == 'high' and year >= 2022:
                        export_share *= 0.3

                    data_list.append({
                        'Year': year,
                        'Country': country,
                        'Tier': tier,
                        'Production_Billion_units': production,
                        'Export_to_US_share': export_share,
                        'Price_USD': price,
                        'Value_Billion_USD': production * export_share * price,
                    })

        return pd.DataFrame(data_list)

    def generate_us_tariff_revenue(self, years=range(2015, 2026)):
        """Generate US tariff revenue time series"""

        data_list = []
        for year in years:
            # Base imports
            total_imports = 2500 + (year - 2015) * 100  # Billion USD

            # Tariff rate (weighted average)
            if year < 2018:
                tariff_rate = 0.024
            elif year < 2025:
                tariff_rate = 0.024 + (year - 2018) * 0.01
            else:
                tariff_rate = 0.20  # Trump 2025 shock

            # Revenue with Laffer effect
            import_reduction = 1 - (tariff_rate - 0.024) * 0.8  # Elasticity
            actual_imports = total_imports * import_reduction
            revenue = actual_imports * tariff_rate

            data_list.append({
                'Year': year,
                'Total_Imports_Billion_USD': actual_imports,
                'Avg_Tariff_Rate': tariff_rate,
                'Tariff_Revenue_Billion_USD': revenue,
            })

        return pd.DataFrame(data_list)


def save_processed_data(df, filename):
    """Save processed data to CSV"""
    output_path = PROCESSED_DIR / filename
    df.to_csv(output_path, index=False, encoding='utf-8-sig')
    print(f"✅ Saved: {output_path}")


if __name__ == "__main__":
    # Test data loading
    print("=" * 60)
    print("Testing Data Loader")
    print("=" * 60)

    loader = TariffDataLoader()

    # Load Kaggle data
    print("\n1. Loading Kaggle Data...")
    df_kaggle = loader.load_kaggle_data()
    print(f"   Shape: {df_kaggle.shape}")
    print(f"   Columns: {df_kaggle.columns.tolist()}")

    # Get top deficit countries
    print("\n2. Top 10 Trade Deficit Countries:")
    df_deficit = loader.get_top_deficit_countries(10)
    print(df_deficit[['Country', 'US 2024 Deficit',
          'Trump_Tariff_Rate']].to_string())

    # Generate sector data
    print("\n3. Generating Sector Data...")
    generator = SectorDataGenerator()

    df_soybean = generator.generate_soybean_data()
    save_processed_data(df_soybean, 'soybean_trade_data.csv')

    df_auto = generator.generate_automobile_data()
    save_processed_data(df_auto, 'automobile_trade_data.csv')

    df_chip = generator.generate_semiconductor_data()
    save_processed_data(df_chip, 'semiconductor_trade_data.csv')

    df_revenue = generator.generate_us_tariff_revenue()
    save_processed_data(df_revenue, 'us_tariff_revenue.csv')

    print("\n" + "=" * 60)
    print("✅ Data preparation complete!")
    print("=" * 60)
