import numpy as np
import pandas as pd
import pytest
from pyscf import scf

from src.ccsd import ccsd
from src.molecules import nitrogen
from src.rhf import rhf
from src.uhf import atomic_spin_guess, uhf


def pyscf_lowest_uhf(mol, dm0):
    """PySCF UHF from the same start, following its stability analysis downhill."""
    mf = scf.UHF(mol)
    mf.conv_tol = 1e-11
    mf.kernel(dm0=np.array(dm0))
    for _ in range(6):
        mo, _, stable, _ = mf.stability(return_status=True)
        if stable:
            break
        mf.kernel(mf.make_rdm1(mo, mf.mo_occ))
    return mf.e_tot


@pytest.mark.parametrize('R', [1.5, 3.0])
def test_atomic_guess_uhf_matches_pyscf(R):
    mol = nitrogen(R)
    guess = atomic_spin_guess(mol, 3)
    mine = uhf(mol, D_init=guess)
    assert mine['converged']
    assert abs(mine['energy'] - pyscf_lowest_uhf(mol, guess)) < 1e-8


def test_dissociated_n2_is_two_quartet_atoms():
    # at 3 Å each N keeps three unpaired electrons: <S²> close to 3, energy close to 2 x E(N atom)
    from pyscf import gto
    atom = uhf(gto.M(atom='N 0 0 0', basis='sto-3g', spin=3, verbose=0))
    mol = nitrogen(3.0)
    u = uhf(mol, D_init=atomic_spin_guess(mol, 3))
    assert u['s2'] > 2.9
    assert abs(u['energy'] - 2 * atom['energy']) < 1e-3


def test_largest_t2_depends_on_degenerate_orbital_choice():
    # N2 has degenerate pi orbitals. Rotating within each degenerate pair changes nothing
    # physical (energy, T1 diagnostic) but does change the largest single T2 amplitude.
    mol = nitrogen(1.0)
    r = rhf(mol, d_conv=1e-10)
    base = ccsd(mol, r)
    eps, C = r['mo_energy'], r['mo_coeff'].copy()
    th, i = 0.3, 0
    while i < len(eps) - 1:
        if abs(eps[i + 1] - eps[i]) < 1e-6:
            a, b = C[:, i].copy(), C[:, i + 1].copy()
            C[:, i], C[:, i + 1] = np.cos(th) * a + np.sin(th) * b, -np.sin(th) * a + np.cos(th) * b
            i += 2
        else:
            i += 1
    rotated = ccsd(mol, dict(r, mo_coeff=C))
    assert abs(rotated['energy'] - base['energy']) < 1e-9
    assert abs(rotated['t1_diagnostic'] - base['t1_diagnostic']) < 1e-9
    assert abs(rotated['max_t2'] - base['max_t2']) > 0.01


def test_unconverged_ccsd_is_stored_as_nan():
    df = pd.read_csv('data/scan_n2_sto3g.csv')
    assert (df['E_CCSD'].isna() == ~df['conv_CCSD']).all()
    assert (~df['conv_CCSD']).any()          # the N2 scan does contain such points
