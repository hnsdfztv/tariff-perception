# Workflow: U.S. Tariff Policy Modeling Analysis
**Goal**: Deliver a comprehensive mathematical modeling solution with high-impact visualizations.

## 🛠️ Tools & Libraries Strategy
- **Data Handling**: `pandas`, `numpy`
- **Modeling**: `scikit-learn` (Regression/ML), `scipy` (Optimization), `statsmodels` (Time Series), `networkx` (Graph Theory).
- **Visualization (CRITICAL)**: 
  - **Static**: `matplotlib` (base), `seaborn` (statistical), `scienceplots` (academic style).
  - **Interactive/High-End**: `plotly` (3D/Interactive), `pyecharts` (Maps/Flows).
  - **Experiment Tracking**: `swanlab` (Use this to log training curves if ML is used, or to visualize parameter sensitivity sweeping).
  - **Design Philosophy**: Use a consistent color palette (e.g., "Viridis" or specialized "Financial" themes). Every chart must have a title, legend, and clear axis labels.

---

## Phase 1: Data Preparation & Exploration
**Objective**: Clean data and establish the "Pre-Shock" baseline.
1.  **Data Ingestion**: Load provided US trade data (2020-2024). Supplement with scraped data for Soybeans (USDA/FAO), Autos (OICA), and Chips (SIA).
2.  **Preprocessing**: Handle missing values, adjust for inflation (Real vs. Nominal), normalize units.
3.  **Visual Analysis**:

---

## Phase 2: Question-by-Question Modeling

### 🟢 Q1: Soybean Trade War (Game Theory & Partial Equilibrium)
1.  **Problem Restatement**: Define the 3-player export competition (US, Brazil, Argentina) for the China market.
2.  **Model Construction**: 
    -   **Armington Model** or **Partial Equilibrium Model**.
    -   Equation: $Demand_{china} = f(Price, Elasticity, Tariff)$.
    -   Substitute US soybeans with Brazil/Argentina based on price advantage post-tariff.
3.  **Visualization**:

### 🔵 Q2: Automobile Supply Chain (System Dynamics)
1.  **Analysis**: Quantify the "Mexico Loophole" (USMCA rules) and direct FDI impacts.
2.  **Model Construction**:
    -   **System Dynamics (SD)** model involving stocks (Investments in US/Mexico) and flows (Car exports).
    -   Factor in production costs vs. tariff costs.
3.  **Visualization**:

### 🟣 Q3: Semiconductor Optimization (Multi-Objective)
1.  **Analysis**: Trade-off between Cost (Efficiency) and Security (Supply Chain Independence).
2.  **Model Construction**:
    -   **Multi-Objective Optimization**.
    -   Objective 1: Maximize Domestic Production (Security).
    -   Objective 2: Minimize Unit Cost (Efficiency).
    -   Constraint: High-end chip export ban.
3.  **Visualization**:

### 🟠 Q4: Revenue & The Laffer Curve (Time Series)
1.  **Analysis**: Short-term revenue spike vs. Long-term volume drop.
2.  **Model Construction**:
    -   **ARIMA** or **LSTM** with Exogenous variables (Tariff Rate).
    -   Incorporate a "Laffer Curve" coefficient where Revenue $R = T \times V(T)$, and $V'(T) < 0$.
3.  **Visualization**:

### 🔴 Q5: Macroeconomic Indicators & Reshoring (Evaluation Model)
1.  **Analysis**: Impact of Countermeasures (Rare earths) on inflation, CPI, and manufacturing jobs.
2.  **Model Construction**:
    -   **Synthetic Control Method** or **Composite Index (Reshoring Index)**.
    -   Variables: Manufacturing Jobs, CPI, Exchange Rate, Treasury Yields.
3.  **Visualization**:

---

## Phase 3: Conclusion & Reporting
1.  **Sensitivity Analysis**: Use `swanlab` or `seaborn` heatmaps to show how robust results are to changes in elasticity assumptions.
2.  **Final Report Generation**: Summarize findings.
3.  **Refined Visuals**: Ensure all generated charts have high DPI, unified fonts (e.g., Times New Roman or Arial), and professional color schemes (Blue/Grey/Gold).

## 📝 Action Items for Copilot
- **Step 1**: Generate Python code to simulate the data for Q1 (Soybeans) if real data is insufficient.
- **Step 2**: Write the mathematical formulation (LaTeX) for the Q2 System Dynamics model.
