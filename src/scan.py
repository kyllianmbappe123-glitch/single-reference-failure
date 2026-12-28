"""Bond-stretching scans: every method and diagnostic at each distance, saved as one table."""
import numpy as np
import pandas as pd
from pyscf import fci

from src.rhf import rhf
from src.uhf import uhf
from src.mp2 import mp2
from src.ccsd import ccsd

HARTREE_TO_KCAL = 627.509


def fci_energy(mol, C):
    """Exact (FCI) energy in this basis, from PySCF, forced to the singlet state."""
    solver = fci.addons.fix_spin_(fci.FCI(mol, C), ss=0)
    return solver.kernel()[0]


def scan(build_mol, distances, uhf_guess=None, verbose=True):
    """Run RHF, UHF, MP2, CCSD and FCI at each distance, walking outward.

    build_mol(R) must return a PySCF Mole. Each point starts RHF and UHF from the previous
    point's densities, so the solutions follow one smooth branch. UHF is also restarted from
    a symmetry-broken guess at every point, and the lower of the two UHF energies is kept.
    uhf_guess(mol), if given, returns (Da, Db) for one more UHF start. CCSD values from a
    run that did not converge are stored as NaN.
    """
    rows, D_rhf, D_uhf = [], None, None
    for R in distances:
        mol = build_mol(R)
        r = rhf(mol, d_conv=1e-10, D_init=D_rhf)
        D_rhf = r['density']

        # UHF has several solutions once bonds stretch: try a fresh push from this geometry's
        # RHF orbitals and a start from the previous point's UHF density, keep the lower one
        candidates = [uhf(mol, break_symmetry=True, guess_orbitals=r['mo_coeff'])]
        if D_uhf is not None:
            candidates.append(uhf(mol, D_init=D_uhf))
        if uhf_guess is not None:
            candidates.append(uhf(mol, D_init=uhf_guess(mol)))
        u = min((c for c in candidates if c['converged']), key=lambda c: c['energy'],
                default=candidates[0])
        D_uhf = u['density']

        e_mp2 = mp2(mol, r)
        c = ccsd(mol, r)
        e_fci = fci_energy(mol, r['mo_coeff'])
        ok, nan = c['converged'], float('nan')

        n_occ = mol.nelectron // 2
        eps = r['mo_energy']
        rows.append({
            'R': R,
            'E_RHF': r['energy'], 'E_UHF': u['energy'],
            'E_MP2': r['energy'] + e_mp2, 'E_CCSD': r['energy'] + c['energy'] if ok else nan, 'E_FCI': e_fci,
            'gap': eps[n_occ] - eps[n_occ - 1],          # HOMO-LUMO gap of RHF, Eh
            'S2_UHF': u['s2'],
            'T1_diag': c['t1_diagnostic'] if ok else nan,
            'max_T1': float(np.max(np.abs(c['t1']))) if ok else nan,
            'max_T2': c['max_t2'] if ok else nan,
            'iter_RHF': r['n_iter'], 'iter_UHF': u['n_iter'], 'iter_CCSD': c['n_iter'],
            'conv_RHF': r['converged'], 'conv_UHF': u['converged'], 'conv_CCSD': c['converged'],
        })
        if verbose:
            print(f"R = {R:.2f}  E_FCI = {e_fci:.8f}  CCSD-FCI = "
                  f"{(rows[-1]['E_CCSD'] - e_fci) * HARTREE_TO_KCAL:+7.2f} kcal/mol  "
                  f"CCSD {'ok' if c['converged'] else 'NOT CONVERGED'}")
    return pd.DataFrame(rows)


def add_errors(df, methods=('RHF', 'UHF', 'MP2', 'CCSD')):
    """Add two error columns per method, in kcal/mol.

    err_X:   E_X - E_FCI (absolute error, includes the constant correlation energy a method misses)
    shift_X: err_X minus its value at equilibrium (the FCI minimum), i.e. how much the error
             has grown as the bond stretches. This decides relative energies such as bond-breaking
             energies, so it is the measure of failure used in the study.
    """
    df = df.copy()
    i_eq = df['E_FCI'].idxmin()                          # equilibrium = lowest FCI energy
    for m in methods:
        err = (df[f'E_{m}'] - df['E_FCI']) * HARTREE_TO_KCAL
        df[f'err_{m}'] = err
        df[f'shift_{m}'] = err - err.iloc[i_eq]
    return df


def failure_distance(df, method, threshold=1.0):
    """First distance beyond equilibrium where |shift| exceeds the threshold (kcal/mol), or None."""
    i_eq = df['E_FCI'].idxmin()
    beyond = df.iloc[i_eq:]
    bad = beyond[beyond[f'shift_{method}'].abs() > threshold]
    return None if bad.empty else float(bad['R'].iloc[0])
