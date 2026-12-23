"""Tests for src/rhf.py: every result is checked against PySCF or a textbook value."""
import numpy as np
import pytest
from pyscf import gto, scf

from src.rhf import rhf
from src.molecules import GEOMETRIES

BASES = ['sto-3g', '6-31g', 'cc-pvdz']


@pytest.mark.parametrize('basis', BASES)
@pytest.mark.parametrize('name', list(GEOMETRIES))
def test_rhf_matches_pyscf(name, basis):
    """Energy and orbital energies agree with pyscf.scf.RHF."""
    mol = gto.M(atom=GEOMETRIES[name], basis=basis, verbose=0)
    res = rhf(mol)

    mf = scf.RHF(mol)
    mf.conv_tol = 1e-12
    E_ref = mf.kernel()

    assert res['converged']
    assert abs(res['energy'] - E_ref) < 1e-8
    assert np.allclose(res['mo_energy'], mf.mo_energy, atol=1e-6)


def test_heh_plus_szabo_ostlund():
    """HeH+ in the Szabo & Ostlund basis reproduces the textbook energy."""
    c = [0.444635, 0.535328, 0.154329]
    a = np.array([0.109818, 0.405771, 2.22766])
    sto3g = lambda zeta: [[0, *zip(a * zeta**2, c)]]
    mol = gto.M(atom='He 0 0 0; H 0 0 1.4632', unit='Bohr', charge=1,
                basis={'He': sto3g(2.0925), 'H': sto3g(1.24)}, verbose=0)
    res = rhf(mol)
    assert abs(res['energy'] - (-2.860662)) < 1e-5


def test_odd_electron_count_raises():
    """RHF refuses open-shell molecules such as the OH radical."""
    mol = gto.M(atom='O 0 0 0; H 0 0 0.97', basis='sto-3g', spin=1, verbose=0)
    with pytest.raises(ValueError):
        rhf(mol)


def test_orbital_energies_exact_when_starting_from_another_geometry():
    """Regression test for the scan bug: a start from another geometry's density must not leave
    DIIS-mixed orbital energies behind (they feed MP2 and CCSD)."""
    D_prev = rhf(gto.M(atom='H 0 0 0; H 0 0 0.5', basis='sto-3g', verbose=0))['density']
    mol = gto.M(atom='H 0 0 0; H 0 0 0.6', basis='sto-3g', verbose=0)
    from_prev = rhf(mol, D_init=D_prev)
    fresh = rhf(mol)
    assert np.allclose(from_prev['mo_energy'], fresh['mo_energy'], atol=1e-8)
