# %% [markdown]
# # Experimentation Report —  Capital Markets
# **Random Assignment A-B 50-50%**
# CASE(PT VWAP Case) vs. CONTROL(PT VWAP Default)

# %%
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib as mpl
from scipy import stats
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')

# Styling
mpl.rcParams.update({
    'font.family': 'serif',
    'font.size': 9,
    'axes.titlesize': 10,
    'axes.labelsize': 9,
    'figure.facecolor': 'white',
    'axes.facecolor': 'white',
    'axes.grid': False,
    'axes.spines.top': False,
    'axes.spines.right': False,
})

CASE_COLOR = '#1f77b4'
CTRL_COLOR = '#ff7f0e'

# %% [markdown]
# ## 1. Generate Dummy Data

# %%
np.random.seed(42)

START_DATE = datetime(2025, 12, 23)
END_DATE = datetime(2026, 3, 25)
RUN_DATE = datetime(2026, 3, 26)

# Generate business days
dates = pd.bdate_range(START_DATE, END_DATE)
n_days = len(dates)

N_CASE = 2276
N_CTRL = 1807

def gen_orders(n, label, dates):
    """Generate order-level dummy data for one arm."""
    day_assignments = np.random.choice(dates, size=n)
    notional = np.random.lognormal(mean=10, sigma=1.5, size=n)
    adv_pct = np.clip(np.random.lognormal(mean=-3.5, sigma=0.8, size=n) * 100, 0.01, 50)
    avg_spread = np.random.exponential(5, size=n)

    # Arrival cost: CASE slightly better (lower cost)
    if label == 'CASE':
        arrival_cost = np.random.normal(9.68, 80, size=n)
        vwap_cost = np.random.normal(0.98, 60, size=n)
    else:
        arrival_cost = np.random.normal(-6.64, 85, size=n)
        vwap_cost = np.random.normal(0.03, 65, size=n)

    lit_passive = np.random.uniform(0.7, 0.95, size=n)
    dark_pct = np.random.uniform(0.0, 0.1, size=n)
    fill_rate = np.clip(np.random.normal(0.98, 0.03, size=n), 0.5, 1.0)
    duration = np.random.lognormal(mean=5.2, sigma=0.5, size=n)
    stock_ret = np.random.normal(0, 50, size=n)

    return pd.DataFrame({
        'date': day_assignments,
        'experiment': label,
        'notional': notional,
        'adv_pct': adv_pct,
        'avg_spread': avg_spread,
        'arrival_cost_bps': arrival_cost,
        'vwap_cost_bps': vwap_cost,
        'vwap_cost_adj_pct': arrival_cost * 0.001 + np.random.normal(0, 0.05, size=n),
        'allin_cost_bps': arrival_cost + np.random.normal(0, 5, size=n),
        'full_day_vwap_cost': arrival_cost * 0.8 + np.random.normal(0, 20, size=n),
        'in_limit_pov': np.random.uniform(0.03, 0.08, size=n),
        'lit_passive': lit_passive,
        'dark_pct': dark_pct,
        'fill_rate': fill_rate,
        'duration': duration,
        'stock_ret_bps': stock_ret,
        'alpha_to_close': np.random.normal(0, 30, size=n),
        'p_close': np.random.uniform(40, 70, size=n),
    })

case_df = gen_orders(N_CASE, 'CASE', dates)
ctrl_df = gen_orders(N_CTRL, 'CONTROL', dates)
orders = pd.concat([case_df, ctrl_df], ignore_index=True).sort_values('date').reset_index(drop=True)

print(f"CASE orders: {len(case_df)}, CONTROL orders: {len(ctrl_df)}")
print(f"Date range: {orders.date.min().date()} to {orders.date.max().date()}")

# %% [markdown]
# ## 2. Algo Strategies Overview (Page 1)

# %%
def summary_row(df, label):
    return {
        'Experiment': label,
        'Orders': len(df),
        'Days': df['date'].dt.date.nunique(),
        'Notional': df['notional'].sum(),
        'ADVPct': f"{df['adv_pct'].mean():.2f}%",
        'AvgSpread': f"{df['avg_spread'].mean():.2f}",
        'FillRate': f"{df['fill_rate'].mean()*100:.2f}%",
        'LitPassive': f"{df['lit_passive'].mean()*100:.2f}%",
        'DarkPct': f"{df['dark_pct'].mean()*100:.2f}%",
        'ArrivalCost': f"{df['arrival_cost_bps'].mean():.2f}",
        'VWAPCost': f"{df['vwap_cost_bps'].mean():.2f}",
        'VWAPCostAdj': f"{df['vwap_cost_adj_pct'].mean():.2f}",
        'AllinCost': f"{df['allin_cost_bps'].mean():.2f}",
        'FullDayVWAPCost': f"{df['full_day_vwap_cost'].mean():.2f}",
        'InLimitPOV': f"{df['in_limit_pov'].mean()*100:.2f}%",
        'Duration': f"{df['duration'].mean():.2f}",
        'StockRet': f"{df['stock_ret_bps'].mean():.2f}",
        'AlphaToClose': f"{df['alpha_to_close'].mean():.2f}",
        'pClose': f"{df['p_close'].mean():.2f}%",
    }

summary = pd.DataFrame([
    summary_row(case_df, 'CASE'),
    summary_row(ctrl_df, 'CONTROL'),
])

print("=" * 100)
print(f"{'Experimentation Report':^100}")
print(f"{' Capital Markets':>100}")
print("=" * 100)
print(f"\n{'1  Algo Strategies Overview':^100}\n")
print(f"{'Random Assignment A-B 50-50%':^100}")
print(f"{'CASE(PT VWAP Case) vs. CONTROL(PT VWAP Default)':^100}")
print(f"{'Run date: ' + RUN_DATE.strftime('%b %d, %Y'):^100}")
print(f"{'Start Date: ' + START_DATE.strftime('%b %d, %Y') + ' to End Date: ' + END_DATE.strftime('%b %d, %Y'):^100}")
print()
display(summary.set_index('Experiment'))

# %% [markdown]
# ## 3. Sample T-Tests — Order Level & Daily Level

# %%
def welch_ttest(case_vals, ctrl_vals):
    """Welch's t-test returning t-stat and p-value."""
    t, p = stats.ttest_ind(case_vals, ctrl_vals, equal_var=False, nan_policy='omit')
    return t, p

def winsorize(s, lo, hi):
    return s.clip(lower=s.quantile(lo), upper=s.quantile(hi))

def build_order_level_tests(case_df, ctrl_df):
    """Build Table 1: Order-level t-tests with winsorized variants."""
    metrics_raw = {
        'OrdCount': ('count', None),
        'Notional': ('notional', 'sum'),
        'ArrivalCost(Bps)': ('arrival_cost_bps', None),
        'VWAPCost(Bps)': ('vwap_cost_bps', None),
        'VWAPCostAdj(Pct)': ('vwap_cost_adj_pct', None),
        'AllinCost(Bps)': ('allin_cost_bps', None),
        'StockRet(Bps)': ('stock_ret_bps', None),
    }

    rows = []
    for name, (col, agg) in metrics_raw.items():
        if col == 'count':
            rows.append({'Metric': name, 'CASE': len(case_df), 'CONTROL': len(ctrl_df),
                         'T-Stats': '', 'P-Value': '', 'Nb orders': ''})
            continue
        if agg == 'sum':
            rows.append({'Metric': name, 'CASE': f"{case_df[col].sum():,.0f}",
                         'CONTROL': f"{ctrl_df[col].sum():,.0f}",
                         'T-Stats': '', 'P-Value': '', 'Nb orders': ''})
            continue

        c, t_ = case_df[col].dropna(), ctrl_df[col].dropna()
        tstat, pval = welch_ttest(c, t_)
        nb = len(c) + len(t_)
        rows.append({
            'Metric': name,
            'CASE': f"{c.mean():.2f}(+/-{c.std():.2f})",
            'CONTROL': f"{t_.mean():.2f}(+/-{t_.std():.2f})",
            'T-Stats': f"{tstat:.2f}",
            'P-Value': f"{pval:.2f}",
            'Nb orders': f"{nb:,}",
        })

        # Winsorized variants
        for lo, hi in [(0.01, 0.99), (0.025, 0.975), (0.05, 0.95)]:
            pct_label = f"{lo*100:.1f}% ; {hi*100:.1f}%"
            cw = winsorize(c, lo, hi)
            tw = winsorize(t_, lo, hi)
            tstat_w, pval_w = welch_ttest(cw, tw)
            rows.append({
                'Metric': f"  Winsorized [{pct_label}]|{name}",
                'CASE': f"{cw.mean():.2f}(+/-{cw.std():.2f})",
                'CONTROL': f"{tw.mean():.2f}(+/-{tw.std():.2f})",
                'T-Stats': f"{tstat_w:.2f}",
                'P-Value': f"{pval_w:.2f}",
                'Nb orders': '',
            })

    return pd.DataFrame(rows)

table1 = build_order_level_tests(case_df, ctrl_df)
print("Table 1: Sample T-Test - Order Level")
print("=" * 90)
display(table1.set_index('Metric'))

# %%
def build_daily_level_tests(orders):
    """Build Table 2: Daily-level t-tests."""
    daily = orders.groupby(['date', 'experiment']).agg(
        notional=('notional', 'sum'),
        arrival_cost_bps=('arrival_cost_bps', 'mean'),
        vwap_cost_bps=('vwap_cost_bps', 'mean'),
        vwap_cost_adj_pct=('vwap_cost_adj_pct', 'mean'),
        allin_cost_bps=('allin_cost_bps', 'mean'),
        stock_ret_bps=('stock_ret_bps', 'mean'),
    ).reset_index()

    case_d = daily[daily.experiment == 'CASE']
    ctrl_d = daily[daily.experiment == 'CONTROL']

    metrics = ['arrival_cost_bps', 'vwap_cost_bps', 'vwap_cost_adj_pct',
               'allin_cost_bps', 'stock_ret_bps']
    labels = ['ArrivalCost(Bps)', 'VWAPCost(Bps)', 'VWAPCostAdj(Pct)',
              'AllinCost(Bps)', 'StockRet(Bps)']

    rows = [{'Metric': 'OrdCount', 'CASE': len(case_d), 'CONTROL': len(ctrl_d),
             'T-Stats': '', 'P-Value': ''}]
    rows.append({'Metric': 'Notional', 'CASE': f"{case_d.notional.sum():,.0f}",
                 'CONTROL': f"{ctrl_d.notional.sum():,.0f}", 'T-Stats': '', 'P-Value': ''})

    for col, label in zip(metrics, labels):
        c, t_ = case_d[col].dropna(), ctrl_d[col].dropna()
        tstat, pval = welch_ttest(c, t_)
        rows.append({
            'Metric': label,
            'CASE': f"{c.mean():.2f}(+/-{c.std():.2f})",
            'CONTROL': f"{t_.mean():.2f}(+/-{t_.std():.2f})",
            'T-Stats': f"{tstat:.2f}",
            'P-Value': f"{pval:.2f}",
        })

        # Winsorized
        for lo, hi in [(0.01, 0.99), (0.025, 0.975), (0.05, 0.95)]:
            pct_label = f"{lo*100:.1f}% ; {hi*100:.1f}%"
            cw, tw = winsorize(c, lo, hi), winsorize(t_, lo, hi)
            ts, pv = welch_ttest(cw, tw)
            rows.append({
                'Metric': f"  Winsorized [{pct_label}]|{label}",
                'CASE': f"{cw.mean():.2f}(+/-{cw.std():.2f})",
                'CONTROL': f"{tw.mean():.2f}(+/-{tw.std():.2f})",
                'T-Stats': f"{ts:.2f}",
                'P-Value': f"{pv:.2f}",
            })

    return pd.DataFrame(rows)

table2 = build_daily_level_tests(orders)
print("Table 2: Sample T-Test - Daily Level")
print("=" * 80)
display(table2.set_index('Metric'))

# %% [markdown]
# ## 4. Arrival Cost Performance Summary (6-Panel Figure)

# %%
fig, axes = plt.subplots(2, 3, figsize=(16, 9))
fig.suptitle('Arrival Cost Performance Summary', fontsize=14, fontweight='bold', y=0.98)

case_sorted = case_df.sort_values('date').reset_index(drop=True)
ctrl_sorted = ctrl_df.sort_values('date').reset_index(drop=True)

# --- Panel 1: Cumulative Order Level Cost ---
ax = axes[0, 0]
case_cum = (case_sorted['arrival_cost_bps'] * case_sorted['notional']).cumsum() / 1000
ctrl_cum = (ctrl_sorted['arrival_cost_bps'] * ctrl_sorted['notional']).cumsum() / 1000
ax.plot(case_sorted['date'], case_cum, color=CASE_COLOR, linewidth=0.8, label='CASE')
ax.plot(ctrl_sorted['date'], ctrl_cum, color=CTRL_COLOR, linewidth=0.8, label='CONTROL')
ax.set_title('Cumulative Order Level Cost')
ax.set_ylabel('Cumulative Cost(USD in Thousand)')
ax.set_xlabel('date')
ax.legend(fontsize=7, frameon=False)
ax.tick_params(axis='x', rotation=45, labelsize=7)

# --- Panel 2: Arrival Cost Density (within +/- 3 SD) ---
ax = axes[0, 1]
for label, df, color in [('CASE', case_df, CASE_COLOR), ('CONTROL', ctrl_df, CTRL_COLOR)]:
    vals = df['arrival_cost_bps']
    mu, sd = vals.mean(), vals.std()
    trimmed = vals[(vals >= mu - 3*sd) & (vals <= mu + 3*sd)]
    trimmed.plot.kde(ax=ax, color=color, label=label, linewidth=1)
    ax.fill_between(
        np.linspace(trimmed.min(), trimmed.max(), 200),
        0,
        stats.gaussian_kde(trimmed)(np.linspace(trimmed.min(), trimmed.max(), 200)),
        alpha=0.3, color=color
    )
ax.set_title('Arrival Cost Density\n(Sample within +/- 3 Standard Deviation)')
ax.set_xlabel('Arrival Cost')
ax.set_ylabel('Density')
ax.legend(fontsize=7, frameon=False)

# --- Panel 3: Cumulative Traded Notionals ---
ax = axes[0, 2]
case_daily_not = case_df.groupby('date')['notional'].sum().sort_index().cumsum() / 1e6
ctrl_daily_not = ctrl_df.groupby('date')['notional'].sum().sort_index().cumsum() / 1e6
ax.plot(case_daily_not.index, case_daily_not.values, color=CASE_COLOR, linewidth=0.8, label='CASE')
ax.plot(ctrl_daily_not.index, ctrl_daily_not.values, color=CTRL_COLOR, linewidth=0.8, label='CONTROL')
ax.set_title('Cumulative Traded Notionals')
ax.set_ylabel('Traded Notional(USD in MM)')
ax.set_xlabel('date')
ax.legend(fontsize=7, frameon=False)
ax.tick_params(axis='x', rotation=45, labelsize=7)

# --- Panel 4: Arrival Cost Distribution (Box Plots) ---
ax = axes[1, 0]
bp_data = [case_df['arrival_cost_bps'].values, ctrl_df['arrival_cost_bps'].values]
bp = ax.boxplot(bp_data, labels=['CASE', 'CONTROL'], patch_artist=True,
                widths=0.5, showfliers=True,
                flierprops=dict(marker='o', markersize=2, alpha=0.3),
                medianprops=dict(color='black', linewidth=1.5))
bp['boxes'][0].set_facecolor(CASE_COLOR)
bp['boxes'][0].set_alpha(0.6)
bp['boxes'][1].set_facecolor(CTRL_COLOR)
bp['boxes'][1].set_alpha(0.6)
ax.set_title('Arrival Cost Distribution\n(Full Sample)')
ax.set_ylabel('ArrivalCost')
ax.set_xlabel('Experiment')

# --- Panel 5: Resampled Daily ArrivalCost Differences (Bootstrap) ---
ax = axes[1, 1]
daily_case = case_df.groupby('date')['arrival_cost_bps'].mean()
daily_ctrl = ctrl_df.groupby('date')['arrival_cost_bps'].mean()
common_dates = daily_case.index.intersection(daily_ctrl.index)
daily_diff = daily_case.loc[common_dates] - daily_ctrl.loc[common_dates]

n_bootstrap = 10000
boot_means = np.array([
    np.random.choice(daily_diff.values, size=len(daily_diff), replace=True).mean()
    for _ in range(n_bootstrap)
])

current_diff = daily_diff.mean()
p_val_boot = (np.abs(boot_means) >= np.abs(current_diff)).mean()
cv_lo = np.percentile(boot_means, 2.5)
cv_hi = np.percentile(boot_means, 97.5)

ax.hist(boot_means, bins=60, density=True, color=CASE_COLOR, alpha=0.5, edgecolor='none')
xk = np.linspace(boot_means.min(), boot_means.max(), 200)
kde = stats.gaussian_kde(boot_means)
ax.plot(xk, kde(xk), color=CASE_COLOR, linewidth=1)
ax.axvline(current_diff, color='red', linestyle='--', linewidth=1)
ax.axvline(cv_lo, color='grey', linestyle=':', linewidth=0.8)
ax.axvline(cv_hi, color='grey', linestyle=':', linewidth=0.8)
ax.annotate(f'Current Diff={current_diff:.2f}\npdf={p_val_boot:.2f}',
            xy=(current_diff, ax.get_ylim()[1]*0.8), fontsize=7, color='red')
ax.annotate(f'p-value=0.025,\nCV={cv_lo:.2f}', xy=(cv_lo, ax.get_ylim()[1]*0.6),
            fontsize=6, ha='right')
ax.annotate(f'p-value=0.025,\nCV={cv_hi:.2f}', xy=(cv_hi, ax.get_ylim()[1]*0.6),
            fontsize=6, ha='left')
ax.set_title('Resampled Daily ArrivalCost Differences\n(CASE-CONTROL)')
ax.set_xlabel('Arrival Cost')
ax.set_ylabel('Density')

# --- Panel 6: Cumulative Arrival Cost Difference ---
ax = axes[1, 2]
cum_diff = daily_diff.sort_index().cumsum()
ax.plot(cum_diff.index, cum_diff.values, color=CASE_COLOR, linewidth=1, label='diff')
ax.axhline(0, color='grey', linestyle='-', linewidth=0.5)
ax.set_title('Cumulative Arrival Cost Difference\n(CASE-CONTROL)')
ax.set_ylabel('Cumulative Cost Difference(Bps)')
ax.set_xlabel('date')
ax.legend(fontsize=7, frameon=False)
ax.tick_params(axis='x', rotation=45, labelsize=7)

plt.tight_layout(rect=[0, 0, 1, 0.96])
plt.savefig('arrival_cost_performance.png', dpi=150, bbox_inches='tight')
plt.show()

# %% [markdown]
# ## 5. Additional Performance Pages (extend as needed)
# The same pattern can be replicated for:
# - **VWAP Cost Performance Summary**
# - **AllIn Cost Performance Summary**
# - **Stock Return Analysis**
# - **Fill Rate & Participation Analysis**

# %%
# Quick reusable function for other cost metrics
def plot_cost_performance(orders, case_df, ctrl_df, metric_col, metric_label):
    """Generate the same 6-panel layout for any cost metric."""
    fig, axes = plt.subplots(2, 3, figsize=(16, 9))
    fig.suptitle(f'{metric_label} Performance Summary', fontsize=14, fontweight='bold', y=0.98)

    cs = case_df.sort_values('date').reset_index(drop=True)
    ct = ctrl_df.sort_values('date').reset_index(drop=True)

    # Panel 1: Cumulative order-level cost
    ax = axes[0, 0]
    ax.plot(cs['date'], (cs[metric_col] * cs['notional']).cumsum() / 1000,
            color=CASE_COLOR, linewidth=0.8, label='CASE')
    ax.plot(ct['date'], (ct[metric_col] * ct['notional']).cumsum() / 1000,
            color=CTRL_COLOR, linewidth=0.8, label='CONTROL')
    ax.set_title(f'Cumulative Order Level {metric_label}')
    ax.set_ylabel('USD in Thousand')
    ax.legend(fontsize=7, frameon=False)
    ax.tick_params(axis='x', rotation=45, labelsize=7)

    # Panel 2: Density
    ax = axes[0, 1]
    for lbl, df, clr in [('CASE', case_df, CASE_COLOR), ('CONTROL', ctrl_df, CTRL_COLOR)]:
        v = df[metric_col]
        mu, sd = v.mean(), v.std()
        t = v[(v >= mu-3*sd) & (v <= mu+3*sd)]
        t.plot.kde(ax=ax, color=clr, label=lbl, linewidth=1)
        xs = np.linspace(t.min(), t.max(), 200)
        ax.fill_between(xs, 0, stats.gaussian_kde(t)(xs), alpha=0.3, color=clr)
    ax.set_title(f'{metric_label} Density\n(+/- 3 SD)')
    ax.legend(fontsize=7, frameon=False)

    # Panel 3: Cumulative notionals
    ax = axes[0, 2]
    cn = case_df.groupby('date')['notional'].sum().sort_index().cumsum() / 1e6
    tn = ctrl_df.groupby('date')['notional'].sum().sort_index().cumsum() / 1e6
    ax.plot(cn.index, cn.values, color=CASE_COLOR, linewidth=0.8, label='CASE')
    ax.plot(tn.index, tn.values, color=CTRL_COLOR, linewidth=0.8, label='CONTROL')
    ax.set_title('Cumulative Traded Notionals')
    ax.set_ylabel('USD in MM')
    ax.legend(fontsize=7, frameon=False)
    ax.tick_params(axis='x', rotation=45, labelsize=7)

    # Panel 4: Box plots
    ax = axes[1, 0]
    bp = ax.boxplot([case_df[metric_col].values, ctrl_df[metric_col].values],
                    labels=['CASE', 'CONTROL'], patch_artist=True, widths=0.5,
                    flierprops=dict(marker='o', markersize=2, alpha=0.3),
                    medianprops=dict(color='black', linewidth=1.5))
    bp['boxes'][0].set_facecolor(CASE_COLOR); bp['boxes'][0].set_alpha(0.6)
    bp['boxes'][1].set_facecolor(CTRL_COLOR); bp['boxes'][1].set_alpha(0.6)
    ax.set_title(f'{metric_label} Distribution (Full Sample)')

    # Panel 5: Bootstrap
    ax = axes[1, 1]
    dc = case_df.groupby('date')[metric_col].mean()
    dt_ = ctrl_df.groupby('date')[metric_col].mean()
    cd = dc.loc[dc.index.intersection(dt_.index)] - dt_.loc[dc.index.intersection(dt_.index)]
    bm = np.array([np.random.choice(cd.values, len(cd), replace=True).mean() for _ in range(10000)])
    ax.hist(bm, bins=60, density=True, color=CASE_COLOR, alpha=0.5, edgecolor='none')
    xk = np.linspace(bm.min(), bm.max(), 200)
    ax.plot(xk, stats.gaussian_kde(bm)(xk), color=CASE_COLOR, linewidth=1)
    ax.axvline(cd.mean(), color='red', linestyle='--', linewidth=1)
    ax.set_title(f'Resampled Daily {metric_label} Diff\n(CASE-CONTROL)')

    # Panel 6: Cumulative difference
    ax = axes[1, 2]
    cumd = cd.sort_index().cumsum()
    ax.plot(cumd.index, cumd.values, color=CASE_COLOR, linewidth=1, label='diff')
    ax.axhline(0, color='grey', linestyle='-', linewidth=0.5)
    ax.set_title(f'Cumulative {metric_label} Diff\n(CASE-CONTROL)')
    ax.legend(fontsize=7, frameon=False)
    ax.tick_params(axis='x', rotation=45, labelsize=7)

    plt.tight_layout(rect=[0, 0, 1, 0.96])
    plt.show()

# Example: VWAP Cost
plot_cost_performance(orders, case_df, ctrl_df, 'vwap_cost_bps', 'VWAP Cost')

# %% [markdown]
# ## 6. Export Summary Tables to PDF (Optional)
#
# ```python
# from matplotlib.backends.backend_pdf import PdfPages
#
# with PdfPages('experimentation_report.pdf') as pdf:
#     # Add each figure page
#     fig.savefig(pdf, format='pdf')
# ```
