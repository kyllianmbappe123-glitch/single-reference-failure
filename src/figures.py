"""Figures for the bond-stretching study. Each function reads a scan table and saves one PNG."""
import matplotlib.pyplot as plt
import numpy as np

from src.scan import HARTREE_TO_KCAL, add_errors, failure_distance

# One fixed colour per method across every figure in the project
COLORS = {'RHF': '#257de0', 'UHF': '#f47230', 'FCI': '#00b894', 'MP2': '#f2a600', 'CCSD': '#ee7fac'}
INK, QUIET, GRID = '#333333', '#666666', '#e6e6e6'


def _style(ax):
    ax.spines[['top', 'right']].set_visible(False)
    ax.grid(axis='y', color=GRID, lw=0.8)


def _label_end(ax, x, y, text, dy=0):
    ax.annotate(text, (x, y), xytext=(6, dy), textcoords='offset points', va='center', color=INK, fontsize=10)


def plot_h2_curves(df, title_basis, path):
    """Potential energy curves of every method, relative to the FCI minimum, in kcal/mol."""
    ref = df['E_FCI'].min()
    R = df['R']
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(R, (df['E_FCI'] - ref) * HARTREE_TO_KCAL, color=COLORS['FCI'], lw=3, alpha=0.6)
    ax.plot(R, (df['E_CCSD'] - ref) * HARTREE_TO_KCAL, ls='none', marker='o', ms=5,
            mfc='none', mec=COLORS['CCSD'], mew=1.5)
    labels = {'RHF': 0, 'MP2': 0, 'UHF': 8}
    for m in ['RHF', 'MP2', 'UHF']:
        y = (df[f'E_{m}'] - ref) * HARTREE_TO_KCAL
        ax.plot(R, y, color=COLORS[m], lw=2)
        _label_end(ax, R.iloc[-1], y.iloc[-1], m, labels[m])
    _label_end(ax, R.iloc[-1], (df['E_FCI'].iloc[-1] - ref) * HARTREE_TO_KCAL, 'FCI, with CCSD (circles)', -8)
    ax.set_xlabel('H–H distance / Å')
    ax.set_ylabel('Energy relative to the FCI minimum / kcal mol$^{-1}$')
    ax.set_title(f'Only CCSD follows the exact curve as H$_2$ dissociates\nH$_2$/{title_basis}',
                 fontsize=11, loc='left')
    ax.set_xlim(R.iloc[0] - 0.05, R.iloc[-1] + 0.9)
    _style(ax)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    return fig


def plot_h2o_errors(df, path, threshold=1.0):
    """How much each method's error grows from equilibrium: full range above, the onset below."""
    df = add_errors(df)
    R = df['R']
    methods = ['RHF', 'UHF', 'MP2', 'CCSD']
    fig, (top, low) = plt.subplots(2, 1, figsize=(7, 7.5), gridspec_kw={'height_ratios': [1.3, 1]})

    for m in methods:
        top.plot(R, df[f'shift_{m}'], color=COLORS[m], lw=2)
    dys = {'RHF': 0, 'MP2': 6, 'CCSD': -6, 'UHF': 0}
    for m in methods:
        _label_end(top, R.iloc[-1], df[f'shift_{m}'].iloc[-1], m, dys[m])
    top.axhline(0, color=QUIET, lw=1)
    top.set_ylabel('Error growth / kcal mol$^{-1}$')
    top.set_title('Every single-reference method fails within 0.3 Å of equilibrium\n'
                  'H$_2$O/6-31G, both O–H bonds stretched; error vs FCI minus its value at 1.0 Å',
                  fontsize=11, loc='left')
    top.set_xlim(R.iloc[0] - 0.05, R.iloc[-1] + 0.35)

    near = df[(R >= 0.9) & (R <= 1.6)]
    low.axhspan(-threshold, threshold, color=GRID, zorder=0)
    low.text(0.91, threshold + 0.25, f'±{threshold:g} kcal/mol', color=QUIET, fontsize=9)
    fails = {m: failure_distance(df, m, threshold) for m in methods}
    for m in methods:
        low.plot(near['R'], near[f'shift_{m}'], color=COLORS[m], lw=2, marker='o', ms=4)
    for m in methods:
        same = [k for k in methods if fails[k] == fails[m]]   # methods failing at the same point share a label
        if m != same[0]:
            continue
        y_fail = df.loc[df['R'] == fails[m], f'shift_{m}'].iloc[0]
        low.annotate(f"{', '.join(same)} {fails[m]:.1f} Å", (fails[m], y_fail), xytext=(8, -2),
                     textcoords='offset points', color=INK, fontsize=9)
    low.set_ylim(-2, 9)
    low.set_xlim(0.88, 1.62)
    low.set_ylabel('Error growth / kcal mol$^{-1}$')
    low.set_xlabel('O–H distance / Å')
    low.set_title('Close-up: first distance where each error has grown past 1 kcal/mol', fontsize=10, loc='left')
    for ax in (top, low):
        _style(ax)
    top.set_xlabel('O–H distance / Å')
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    return fig


def plot_diagnostics(scans, path, threshold=1.0):
    """Error growth (top row) and the four diagnostics (rows below) against distance, one column
    per molecule. Dotted lines mark where each method fails; the diagnostic dot marks where it
    crosses its literature threshold."""
    from src.diagnostics import THRESHOLDS, crossing_distance
    methods = ['RHF', 'MP2', 'CCSD']
    fig, axes = plt.subplots(5, len(scans), figsize=(5.2 * len(scans), 11), sharex='col',
                             gridspec_kw={'height_ratios': [1.4, 1, 1, 1, 1]})
    for j, (title, df) in enumerate(scans.items()):
        df = add_errors(df)
        R = df['R']
        fails = {m: failure_distance(df, m, threshold) for m in methods}
        top = axes[0, j]
        top.axhspan(-threshold, threshold, color=GRID, lw=0)
        for m in methods:
            top.plot(R, df[f'shift_{m}'], color=COLORS[m], lw=2, label=m)
        top.set_ylim(-1.5, 8)
        top.set_title(title, fontsize=11, loc='left')
        if j == 0:
            top.set_ylabel('Error growth\n/ kcal mol$^{-1}$')
            top.legend(frameon=False, fontsize=9, loc='upper left')
        for i, (col, (label, direction, limit, source)) in enumerate(THRESHOLDS.items(), start=1):
            ax = axes[i, j]
            ax.plot(R, df[col], color=INK, lw=2)
            ax.axhline(limit, color=QUIET, lw=1, ls='--')
            ax.annotate(f'{limit}, {source}', (R.iloc[0], limit), xytext=(2, 3),
                        textcoords='offset points', fontsize=8, color=QUIET)
            r_warn = crossing_distance(df, col, limit, direction)
            if r_warn is not None:
                ax.plot(r_warn, df.loc[df['R'] == r_warn, col].iloc[0], 'o', ms=8, color=INK,
                        mec='white', mew=2, zorder=5)
            if j == 0:
                ax.set_ylabel(label, fontsize=9)
        for ax in axes[:, j]:
            for m, r in fails.items():
                if r is not None:
                    ax.axvline(r, color=COLORS[m], lw=1.5, ls=':')
            _style(ax)
        axes[-1, j].set_xlabel('Bond length / Å')
    fig.suptitle('The diagnostics cross their thresholds only after the methods have failed\n'
                 'dotted lines: where each method fails (1 kcal/mol);  dots: where a diagnostic warns',
                 x=0.02, ha='left', fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    return fig


def plot_diagnostics(scans, path, threshold=1.0):
    """Error growth (top row) and the four diagnostics (rows below) against distance, one column
    per molecule. Dotted lines mark where each method fails; the diagnostic dot marks where it
    crosses its literature threshold."""
    from src.diagnostics import THRESHOLDS, crossing_distance
    methods = ['RHF', 'MP2', 'CCSD']
    fig, axes = plt.subplots(5, len(scans), figsize=(5.2 * len(scans), 11), sharex='col',
                             gridspec_kw={'height_ratios': [1.4, 1, 1, 1, 1]})
    for j, (title, df) in enumerate(scans.items()):
        df = add_errors(df)
        R = df['R']
        fails = {m: failure_distance(df, m, threshold) for m in methods}
        top = axes[0, j]
        top.axhspan(-threshold, threshold, color=GRID, lw=0)
        for m in methods:
            top.plot(R, df[f'shift_{m}'], color=COLORS[m], lw=2, label=m)
        top.set_ylim(-1.5, 8)
        top.set_title(title, fontsize=11, loc='left')
        if j == 0:
            top.set_ylabel('Error growth\n/ kcal mol$^{-1}$')
            top.legend(frameon=False, fontsize=9, loc='upper left')
        for i, (col, (label, direction, limit, source)) in enumerate(THRESHOLDS.items(), start=1):
            ax = axes[i, j]
            ax.plot(R, df[col], color=INK, lw=2)
            ax.axhline(limit, color=QUIET, lw=1, ls='--')
            ax.annotate(f'{limit}, {source}', (R.iloc[0], limit), xytext=(2, 3),
                        textcoords='offset points', fontsize=8, color=QUIET)
            r_warn = crossing_distance(df, col, limit, direction)
            if r_warn is not None:
                ax.plot(r_warn, df.loc[df['R'] == r_warn, col].iloc[0], 'o', ms=8, color=INK,
                        mec='white', mew=2, zorder=5)
            if j == 0:
                ax.set_ylabel(label, fontsize=9)
        for ax in axes[:, j]:
            for m, r in fails.items():
                if r is not None:
                    ax.axvline(r, color=COLORS[m], lw=1.5, ls=':')
            _style(ax)
        axes[-1, j].set_xlabel('Bond length / Å')
    fig.suptitle('The diagnostics cross their thresholds only after the methods have failed\n'
                 'dotted lines: where each method fails (1 kcal/mol);  dots: where a diagnostic warns',
                 x=0.02, ha='left', fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    return fig
