"""Tests for src/uhf.py: RHF limit, stretched H2, the OH radical and the Coulson-Fischer point."""
import numpy as np
import pytest
from pyscf import gto, scf

from src.rhf import rhf
from src.uhf import uhf
from src.molecules import GEOMETRIES


def h2(R):
    return gto.M(atom=f'H 0 0 0; H 0 0 {R}', basis='sto-3g', verbose=0)


@pytest.mark.parametrize('name', list(GEOMETRIES))
def test_uhf_equals_rhf_near_equilibrium(name):
    """Even when pushed to break symmetry, closed-shell molecules at equilibrium return to RHF."""
    mol = gto.M(atom=GEOMETRIES[name], basis='6-31g', verbose=0)
    u = uhf(mol, break_symmetry=True)
    assert u['converged']
    assert abs(u['energy'] - rhf(mol)['energy']) < 1e-8
    assert abs(u['s2']) < 1e-6


@pytest.mark.parametrize('R', [1.5, 2.5])
def test_stretched_h2_matches_pyscf(R):
    """Stretched H2: same broken-symmetry UHF as PySCF started from one electron on each atom."""
    mol = h2(R)
    u = uhf(mol, break_symmetry=True)

    da, db = np.zeros((2, 2)), np.zeros((2, 2))
    da[0, 0], db[1, 1] = 1.0, 1.0                     # alpha electron on atom A, beta on atom B
    mf = scf.UHF(mol)
    mf.conv_tol = 1e-12
    mf.kernel(dm0=np.array([da, db]))

    assert abs(u['energy'] - mf.e_tot) < 1e-8
    assert abs(u['s2'] - mf.spin_square()[0]) < 1e-6
    assert u['energy'] < rhf(mol)['energy'] - 1e-2   # UHF is well below RHF here


@pytest.mark.parametrize('basis', ['sto-3g', '6-31g', 'cc-pvdz'])
def test_oh_radical_matches_pyscf(basis):
    """A genuine open-shell molecule (doublet): energy and <S^2> agree with pyscf.scf.UHF."""
    mol = gto.M(atom='O 0 0 0; H 0 0 0.97', basis=basis, spin=1, verbose=0)
    u = uhf(mol)
    mf = scf.UHF(mol)
    mf.conv_tol = 1e-12
    mf.kernel()
    assert abs(u['energy'] - mf.e_tot) < 1e-8
    assert abs(u['s2'] - mf.spin_square()[0]) < 1e-6


def test_coulson_fischer_point_h2_sto3g():
    """UHF equals RHF at 1.14 A and drops below it by 1.17 A (instability at 1.1535 A)."""
    assert abs(uhf(h2(1.14), break_symmetry=True)['energy'] - rhf(h2(1.14))['energy']) < 1e-8
    assert uhf(h2(1.17), break_symmetry=True)['energy'] < rhf(h2(1.17))['energy'] - 1e-5


def test_stretched_water_uhf_breaks_symmetry():
    """H2O at R(O-H) = 2.0 A: a push from the RHF orbitals finds the broken-symmetry UHF solution
    that PySCF reaches by following its stability analysis (two broken bonds, <S^2> near 2)."""
    from src.molecules import water
    mol = water(2.0)
    u = uhf(mol, break_symmetry=True, guess_orbitals=rhf(mol)['mo_coeff'])

    mf = scf.UHF(mol)
    mf.conv_tol = 1e-12
    mf.max_cycle = 500
    mf.kernel()
    for _ in range(6):                                 # follow instabilities down to a stable UHF
        mo, _, stable, _ = mf.stability(return_status=True)
        if stable:
            break
        mf.kernel(dm0=mf.make_rdm1(mo, mf.mo_occ))

    assert abs(u['energy'] - mf.e_tot) < 1e-8
    assert abs(u['s2'] - mf.spin_square()[0]) < 1e-6
    assert u['s2'] > 1.5
