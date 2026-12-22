"""Tests for src/ccsd.py: PySCF agreement, CCSD = FCI for two electrons, stretched-bond convergence."""
import pytest
from pyscf import gto, scf, cc, fci

from src.rhf import rhf
from src.ccsd import ccsd
from src.molecules import GEOMETRIES, water

CASES = [(name, basis) for basis in ['sto-3g', '6-31g'] for name in GEOMETRIES] + [('H2O', 'cc-pvdz')]


def pyscf_ccsd(mol, dm0=None):
    mf = scf.RHF(mol)
    mf.conv_tol = 1e-12
    mf.max_cycle = 500
    mf.kernel(dm0=dm0)
    mc = cc.CCSD(mf)
    mc.conv_tol = 1e-12
    mc.conv_tol_normt = 1e-10
    mc.kernel()
    return mf, mc


@pytest.mark.parametrize('name, basis', CASES)
def test_ccsd_matches_pyscf(name, basis):
    """CCSD correlation energy and T1 diagnostic agree with pyscf.cc.CCSD."""
    mol = gto.M(atom=GEOMETRIES[name], basis=basis, verbose=0)
    res = ccsd(mol, rhf(mol, d_conv=1e-10))
    _, mc = pyscf_ccsd(mol)
    assert res['converged']
    assert abs(res['energy'] - mc.e_corr) < 1e-8
    assert abs(res['t1_diagnostic'] - mc.get_t1_diagnostic()) < 1e-6


@pytest.mark.parametrize('basis', ['sto-3g', '6-31g', 'cc-pvdz'])
def test_ccsd_equals_fci_for_h2(basis):
    """With two electrons, CCSD includes every possible excitation, so it is exact (= FCI)."""
    mol = gto.M(atom=GEOMETRIES['H2'], basis=basis, verbose=0)
    r = rhf(mol, d_conv=1e-10)
    res = ccsd(mol, r)
    mf, _ = pyscf_ccsd(mol)
    e_fci = fci.FCI(mf).kernel()[0]
    assert abs(r['energy'] + res['energy'] - e_fci) < 1e-8


def test_diis_does_not_change_ccsd_energy():
    """DIIS changes the route, not the destination."""
    mol = gto.M(atom=GEOMETRIES['H2O'], basis='sto-3g', verbose=0)
    r = rhf(mol, d_conv=1e-10)
    plain, fast = ccsd(mol, r, use_diis=False), ccsd(mol, r)
    assert abs(plain['energy'] - fast['energy']) < 1e-9
    assert fast['n_iter'] < plain['n_iter']


def test_ccsd_converges_for_stretched_water():
    """At R(O-H) = 2.5 A plain CCSD diverges; with DIIS it converges to PySCF's answer from the same orbitals."""
    D = None
    for R in [1.0, 1.5, 2.0, 2.5]:                     # walk outward so RHF stays on one branch
        mol = water(R)
        r = rhf(mol, d_conv=1e-10, D_init=D)
        D = r['density']
    res = ccsd(mol, r)
    _, mc = pyscf_ccsd(mol, dm0=2 * D)
    assert res['converged']
    assert abs(res['energy'] - mc.e_corr) < 1e-8
