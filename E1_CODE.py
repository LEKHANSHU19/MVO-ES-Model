"""
CQF Examination E1 — Supporting Code
======================================
Uses real data: Indices_Download_2026.xlsx (provided by professor)
Contains S&P 500 (^GSPC) closing prices 2015-10-15 to 2026-01-30

AUTO-INSTALLS required libraries on first run.
Run: python E1_CODE.py   (place this file in same folder as Indices_Download_2026.xlsx)
"""
import subprocess, sys

for lib in ["numpy", "scipy", "matplotlib", "pandas", "openpyxl"]:
    try:
        __import__(lib if lib != "openpyxl" else "openpyxl")
    except ModuleNotFoundError:
        print(f"Installing {lib}...")
        subprocess.check_call([sys.executable, "-m", "pip", "install", lib, "-q"])

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.stats import norm, binom
import warnings
warnings.filterwarnings('ignore')

# ═══════════════════════════════════════════════════════════
# TASK 1: Minimum Variance Portfolio
# ═══════════════════════════════════════════════════════════
# NOTE: Task 1 uses asset parameters (mu, Sigma) from the CQF lecture
# data — not the S&P500 file. Replace mu_t1 / Sigma_t1 below if
# your exam sheet provides specific values.

def task1(mu, Sigma, m=0.045):
    print("=" * 60)
    print("TASK 1: MINIMUM VARIANCE PORTFOLIO")
    print("=" * 60)

    n    = len(mu)
    ones = np.ones(n)
    Sinv = np.linalg.inv(Sigma)

    A = ones @ Sinv @ ones
    B = ones @ Sinv @ mu
    C = mu   @ Sinv @ mu
    D = A * C - B**2

    print(f"\nPart (b) — Intermediate values:")
    print(f"  A = {A:.6f}")
    print(f"  B = {B:.6f}")
    print(f"  C = {C:.6f}")
    print(f"  D = {D:.6f}")

    lam   = (C - m * B) / D
    gam   = (m * A - B) / D
    w_opt = lam * (Sinv @ ones) + gam * (Sinv @ mu)

    print(f"\nAnalytical optimal weights for m = {m*100:.1f}%:")
    for lbl, w in zip(['A','B','C','D'], w_opt):
        print(f"  w_{lbl} = {w*100:.4f}%")

    print(f"\nPart (c) — Verification of AI weights [78.51%, 5.39%, 13.36%, 2.75%]:")
    w_ai = np.array([0.7851, 0.0539, 0.1336, 0.0275])
    s = w_ai.sum()
    r = w_ai @ mu
    v = np.sqrt(w_ai @ Sigma @ w_ai)
    print(f"  Constraint 1 (sum=1):       {s:.4f}  {'PASS ✓' if abs(s-1)<0.002 else 'FAIL ✗'}")
    print(f"  Constraint 2 (return=4.5%): {r*100:.4f}%  {'PASS ✓' if abs(r-m)<0.002 else 'FAIL ✗'}")
    print(f"  Portfolio sigma:             {v*100:.4f}%   (AI claims 5.84%)")
    print(f"  Variance independently:      {(w_ai@Sigma@w_ai):.8f}")


# ═══════════════════════════════════════════════════════════
# TASK 2: VaR and ES Sensitivities
# ═══════════════════════════════════════════════════════════

def task2():
    print("\n" + "=" * 60)
    print("TASK 2: VaR AND ES SENSITIVITIES")
    print("=" * 60)

    w            = np.array([0.50, 0.20, 0.30])
    sigma_assets = np.array([0.30, 0.20, 0.15])
    mu           = np.array([0.0,  0.0,  0.0 ])
    rho          = np.array([[1.0, 0.8, 0.5],
                              [0.8, 1.0, 0.3],
                              [0.5, 0.3, 1.0]])
    D_mat  = np.diag(sigma_assets)
    Sigma  = D_mat @ rho @ D_mat

    c     = 0.99
    z_a   = norm.ppf(1 - c)
    phi_z = norm.pdf(z_a)

    Sigma_w  = Sigma @ w
    port_std = np.sqrt(w @ Sigma @ w)

    print(f"\nz_α = {z_a:.6f}")
    print(f"φ(z_α) = {phi_z:.6f}   φ/(1-c) = {phi_z/(1-c):.6f}")
    print(f"Portfolio σ = {port_std:.6f}  ({port_std*100:.4f}%)")

    dVaR = mu + z_a * Sigma_w / port_std
    dES  = mu - (phi_z / (1-c)) * Sigma_w / port_std

    ai_dVaR = np.array([-0.6839, -0.3868, -0.2207])
    ai_dES  = np.array([-0.7835, -0.4431, -0.2529])

    print(f"\n{'Asset':<7}{'w':<8}{'∂VaR/∂w':<14}{'AI VaR':<12}{'Match':<8}{'∂ES/∂w':<14}{'AI ES':<12}{'Match'}")
    print("─"*85)
    for i in range(3):
        vm = '✓' if abs(dVaR[i]-ai_dVaR[i])<0.0002 else '✗ ERROR'
        em = '✓' if abs(dES[i]-ai_dES[i])<0.0002  else '✗ ERROR'
        print(f"  {i+1:<5}{w[i]*100:.0f}%{'':<5}{dVaR[i]:<14.6f}{ai_dVaR[i]:<12.4f}{vm:<8}{dES[i]:<14.6f}{ai_dES[i]:<12.4f}{em}")

    print(f"\n|VaR scale|={abs(z_a):.4f}  |ES scale|={phi_z/(1-c):.4f}  => |ES|>|VaR| ✓")


# ═══════════════════════════════════════════════════════════
# DATA LOADER — uses the professor's file
# ═══════════════════════════════════════════════════════════

def load_prices(filepath='Indices_Download_2026.xlsx'):
    df = pd.read_excel(filepath)
    df['Date'] = pd.to_datetime(df['Date'])
    df = df.set_index('Date').sort_index()
    prices = df['^GSPC'].dropna()
    print(f"\nLoaded REAL S&P 500 data from: {filepath}")
    print(f"  Date range: {prices.index[0].date()} to {prices.index[-1].date()}")
    print(f"  Total trading days: {len(prices)}")
    return prices


# ═══════════════════════════════════════════════════════════
# BACKTESTING ENGINE (shared by Tasks 3 & 4)
# ═══════════════════════════════════════════════════════════

def run_backtest(VaR_series, fwd_series, label, start, end):
    comp = pd.DataFrame({
        'VaR': VaR_series[start:end],
        'Fwd': fwd_series[start:end]
    }).dropna()
    comp['Breach'] = comp['Fwd'] < comp['VaR']
    T   = len(comp)
    nb  = int(comp['Breach'].sum())
    pct = nb / T * 100
    qG  = int(binom.ppf(0.95,   T, 0.01))
    qY  = int(binom.ppf(0.9999, T, 0.01))
    zone = "GREEN" if nb<=qG else ("YELLOW" if nb<=qY else "RED")
    print(f"\n  {label}")
    print(f"    T={T}, Breaches={nb}, Rate={pct:.2f}%, Expected={T*0.01:.1f}")
    print(f"    Green 0–{qG} | Yellow {qG+1}–{qY} | Red >{qY}  =>  {zone}")
    return comp, T, nb, pct, qG, qY, zone


def make_chart(comps_list, prices, roll_sig, ewma_sig, start, end,
               var_color, title, fname, is_ewma=False):
    zcol = {'GREEN':'#2e7d32','YELLOW':'#f57f17','RED':'#c62828'}
    fig, axes = plt.subplots(3, 1, figsize=(14,13),
                             gridspec_kw={'height_ratios':[2.5,2.5,1]})
    fig.suptitle(title, fontsize=12, fontweight='bold')

    defn_labels = ["r¹⁰ᴰ = ln(Sₜ₊₁₀/Sₜ)  [primary]",
                   "r¹⁰ᴰ = ln(Sₜ₊₁₁/Sₜ₊₁)  [alternative — per exam instructions]"]
    for ax, (comp, T, nb, pct, qG, qY, zone), dlbl in zip(axes[:2], comps_list, defn_labels):
        ax.fill_between(comp.index, comp['Fwd']*100, 0,
                        where=comp['Fwd']<0, alpha=0.18, color='lightcoral')
        ax.plot(comp.index, comp['VaR']*100, color=var_color, lw=1.5, label='10D VaR 99%')
        ax.plot(comp.index, comp['Fwd']*100, color='steelblue', lw=0.8,
                alpha=0.65, label='Actual 10D Return')
        bi = comp[comp['Breach']].index
        ax.scatter(bi, comp.loc[bi,'Fwd']*100, marker='x', color='red',
                   s=130, lw=2.5, zorder=6, label=f'Breach n={nb}')
        ax.axhline(0, color='black', lw=0.4)
        ax.set_title(f"{dlbl}  |  Breaches: {nb}/{T} ({pct:.1f}%)", fontsize=9)
        ax.text(0.73, 1.03, f"● {zone}", transform=ax.transAxes,
                color=zcol[zone], fontweight='bold', fontsize=11)
        ax.legend(loc='lower left', fontsize=8)
        ax.grid(True, alpha=0.3)
        ax.set_ylabel('Return / VaR (%)')

    if is_ewma:
        rs = roll_sig[start:end]*100
        ew = ewma_sig[start:end]*100
        axes[2].plot(rs.index, rs.values, color='navy', lw=1.1, label='Rolling 21D σ (%/day)')
        axes[2].plot(ew.index, ew.values, color='purple', lw=1.1, ls='--', label='EWMA σ (%/day)')
        axes[2].set_title('Volatility Comparison: Rolling SD vs EWMA (lower = calmer market)', fontsize=9)
        axes[2].set_ylabel('Daily σ (%)')
        axes[2].legend(fontsize=8)
    else:
        prices[start:end].plot(ax=axes[2], color='darkgreen', lw=1.1)
        for d in comps_list[0][0][comps_list[0][0]['Breach']].index:
            axes[2].axvline(d, color='red', alpha=0.30, lw=0.8)
        axes[2].set_title('S&P 500 Index Level — breach dates marked in red', fontsize=9)
        axes[2].set_ylabel('Index Level')
    axes[2].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(fname, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"\n  Chart saved: {fname}")


# ═══════════════════════════════════════════════════════════
# TASK 3: Rolling 21-Day Sigma Backtest
# ═══════════════════════════════════════════════════════════

def task3(prices, start='2025-01-02', end='2026-01-15'):
    print("\n" + "="*60)
    print("TASK 3: VaR BACKTESTING — ROLLING 21-DAY SIGMA")
    print("="*60)

    c   = 0.99
    z_a = norm.ppf(1-c)   # -2.3263

    daily_rets = np.log(prices / prices.shift(1)).dropna()
    roll_sig   = daily_rets.rolling(window=21, min_periods=21).std()
    VaR_roll   = z_a * roll_sig * np.sqrt(10)

    fwd_t10 = np.log(prices.shift(-10) / prices)
    fwd_t11 = np.log(prices.shift(-11) / prices.shift(-1))

    r3a = run_backtest(VaR_roll, fwd_t10, "Definition 1: ln(S_{t+10}/S_t)", start, end)
    r3b = run_backtest(VaR_roll, fwd_t11, "Definition 2: ln(S_{t+11}/S_{t+1})", start, end)

    make_chart([r3a, r3b], prices, roll_sig, None, start, end,
               'navy',
               f"Task 3: VaR Backtesting — Rolling 21-Day Sigma\n"
               f"S&P 500 (^GSPC) Real Data | {start} – {end} | 99% Confidence",
               'task3_output.png', is_ewma=False)

    return daily_rets, roll_sig, r3a, r3b


# ═══════════════════════════════════════════════════════════
# TASK 4: EWMA Volatility Backtest
# ═══════════════════════════════════════════════════════════

def task4(prices, daily_rets, roll_sig, start='2025-01-02', end='2026-01-15'):
    print("\n" + "="*60)
    print("TASK 4: VaR BACKTESTING — EWMA VOLATILITY (λ=0.72)")
    print("="*60)

    c   = 0.99
    z_a = norm.ppf(1-c)
    lam = 0.72

    ra = daily_rets.values
    n  = len(ra)
    ev = np.zeros(n)
    ev[0] = np.var(ra)   # initialise with full-dataset variance
    print(f"\n  Initialisation: σ²₀ = Var(all returns) = {ev[0]:.8f}")
    print(f"                  σ₀  = {np.sqrt(ev[0])*100:.4f}% per day")
    print(f"  λ = {lam}  =>  each day: σ²_new = {lam}·σ²_old + {1-lam}·r²_today")

    for t in range(1, n):
        ev[t] = lam * ev[t-1] + (1-lam) * ra[t-1]**2

    ewma_sig = pd.Series(np.sqrt(ev), index=daily_rets.index)
    VaR_ewma = z_a * ewma_sig * np.sqrt(10)

    fwd_t10 = np.log(prices.shift(-10) / prices)
    fwd_t11 = np.log(prices.shift(-11) / prices.shift(-1))

    r4a = run_backtest(VaR_ewma, fwd_t10, "Definition 1: ln(S_{t+10}/S_t)", start, end)
    r4b = run_backtest(VaR_ewma, fwd_t11, "Definition 2: ln(S_{t+11}/S_{t+1})", start, end)

    make_chart([r4a, r4b], prices, roll_sig, ewma_sig, start, end,
               'purple',
               f"Task 4: VaR Backtesting — EWMA Volatility (λ=0.72)\n"
               f"S&P 500 (^GSPC) Real Data | {start} – {end} | 99% Confidence",
               'task4_output.png', is_ewma=True)

    return ewma_sig, r4a, r4b


# ═══════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════

if __name__ == "__main__":

    # ── TASK 1 ─────────────────────────────────────────────
    # These are representative CQF exam parameters.
    # Replace with your actual exam-provided Sigma and mu if given.
    mu_t1    = np.array([0.04, 0.06, 0.08, 0.07])
    sig_t1   = np.array([0.058, 0.117, 0.176, 0.141])
    rho_t1   = np.array([[1.00, 0.20, 0.15, 0.18],
                          [0.20, 1.00, 0.35, 0.30],
                          [0.15, 0.35, 1.00, 0.40],
                          [0.18, 0.30, 0.40, 1.00]])
    Sigma_t1 = np.diag(sig_t1) @ rho_t1 @ np.diag(sig_t1)
    task1(mu_t1, Sigma_t1, m=0.045)

    # ── TASK 2 ─────────────────────────────────────────────
    task2()

    # ── TASKS 3 & 4 ────────────────────────────────────────
    prices = load_prices('Indices_Download_2026.xlsx')
    daily_rets, roll_sig, r3a, r3b = task3(prices)
    ewma_sig, r4a, r4b             = task4(prices, daily_rets, roll_sig)

    # ── FINAL SUMMARY ──────────────────────────────────────
    print("\n" + "="*60)
    print("FINAL RESULTS SUMMARY (REAL S&P 500 DATA)")
    print("="*60)
    print(f"{'Method':<24} {'Defn 1 Breaches':>16} {'Defn 2 Breaches':>16} {'Zone'}")
    print("─"*65)
    for label, ra, rb in [("Rolling 21D SD", r3a, r3b), ("EWMA (λ=0.72)", r4a, r4b)]:
        _, T3, nb3, pct3, _, _, z3 = ra
        _, T4, nb4, pct4, _, _, z4 = rb
        print(f"{label:<24} {nb3}/{T3} ({pct3:.1f}%){'':<5} {nb4}/{T4} ({pct4:.1f}%){'':<5} {z3}")
    print(f"\nAll tasks complete. Charts: task3_output.png, task4_output.png")
