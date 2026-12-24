import pandas as pd

from src.diagnostics import crossing_distance, warning_table


def toy_scan():
    # equilibrium (lowest E_FCI) at R = 1.0; the first point, R = 0.8, sits before it
    return pd.DataFrame({
        'R':      [0.8, 1.0, 1.2, 1.4, 1.6],
        'E_FCI':  [-0.9, -1.0, -0.98, -0.95, -0.93],
        'T1_diag': [0.03, 0.01, 0.015, 0.025, 0.03],
        'gap':    [0.8, 0.7, 0.6, 0.45, 0.4],
    })


def test_crossing_above():
    assert crossing_distance(toy_scan(), 'T1_diag', 0.02, '>') == 1.4


def test_crossing_below():
    assert crossing_distance(toy_scan(), 'gap', 0.5, '<') == 1.4


def test_points_before_equilibrium_are_ignored():
    # T1 = 0.03 at R = 0.8 must not count: that is compression, not stretching
    assert crossing_distance(toy_scan(), 'T1_diag', 0.02, '>') != 0.8


def test_no_crossing_gives_none():
    assert crossing_distance(toy_scan(), 'T1_diag', 0.5, '>') is None


def test_lead_sign_on_real_scan():
    # CCSD on stretched water fails at 1.22 Å, but T1 only passes 0.02 at 1.48 Å: a negative lead
    df = pd.read_csv('data/scan_h2o_631g_fine.csv')
    table = warning_table(df, 'CCSD').set_index('diagnostic')
    assert table.loc['T1 diagnostic', 'fails at / Å'] == 1.22
    assert table.loc['T1 diagnostic', 'lead / Å'] == -0.26
