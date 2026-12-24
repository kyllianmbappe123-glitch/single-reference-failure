"""Research question 2: do multireference diagnostics warn before a method fails?

A diagnostic "warns" at the first distance beyond equilibrium where it crosses its threshold.
The lead is (failure distance) - (warning distance): positive means it warned in time,
negative means it only crossed after the method had already failed.
"""
import pandas as pd

from src.scan import add_errors, failure_distance

# column: (label, direction, threshold, where the threshold comes from)
THRESHOLDS = {
    'T1_diag': ('T1 diagnostic', '>', 0.02, 'Lee & Taylor (1989)'),
    'max_T2':  ('largest |T2|', '>', 0.10, 'common rule of thumb'),
    'S2_UHF':  ('UHF <S²>', '>', 0.10, 'common rule of thumb'),
    'gap':     ('HOMO–LUMO gap / Eh', '<', 0.50, 'my own choice'),
}


def crossing_distance(df, column, threshold, direction='>'):
    """First distance at or beyond equilibrium (the FCI minimum) where the column crosses the threshold."""
    i_eq = df['E_FCI'].idxmin()
    beyond = df.iloc[i_eq:]
    hit = beyond[column] > threshold if direction == '>' else beyond[column] < threshold
    return None if not hit.any() else float(beyond.loc[hit, 'R'].iloc[0])


def warning_table(df, method, threshold=1.0):
    """One row per diagnostic: its value at equilibrium and at the failure point, and its lead in Å."""
    df = add_errors(df)
    r_fail = failure_distance(df, method, threshold)
    i_eq = df['E_FCI'].idxmin()
    rows = []
    for col, (label, direction, limit, source) in THRESHOLDS.items():
        r_warn = crossing_distance(df, col, limit, direction)
        at_fail = None if r_fail is None else float(df.loc[df['R'] == r_fail, col].iloc[0])
        lead = None if (r_fail is None or r_warn is None) else round(r_fail - r_warn, 2)
        rows.append({'diagnostic': label, 'threshold': f'{direction} {limit}',
                     'at equilibrium': round(float(df.loc[i_eq, col]), 4) + 0.0,
                     'at failure': None if at_fail is None else round(at_fail, 4) + 0.0,
                     'fails at / Å': r_fail, 'warns at / Å': r_warn, 'lead / Å': lead})
    return pd.DataFrame(rows)


def lead_vs_tolerance(df, method, tolerances=(1, 2, 5, 10)):
    """How the answer depends on what counts as failure: the lead of every diagnostic, in Å,
    for several error tolerances (kcal/mol)."""
    rows = []
    for tol in tolerances:
        table = warning_table(df, method, threshold=tol)
        row = {'tolerance / kcal mol-1': tol, 'fails at / Å': table['fails at / Å'].iloc[0]}
        row.update(dict(zip(table['diagnostic'], table['lead / Å'])))
        rows.append(row)
    return pd.DataFrame(rows)
