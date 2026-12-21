"""Tests for DIIS: same answers as plain SCF, and convergence where plain SCF fails."""
import pytest
from pyscf import gto, scf

from src.rhf import rhf
from src.molecules import GEOMETRIES, water


def test_diis_and_plain_give_same_energy():
    """DIIS changes the route, not the destination."""
    mol = gto.M(atom=GEOMETRIES['H2O'], basis='cc-pvdz', verbose=0)
    plain = rhf(mol, use_diis=False)
    fast = rhf(mol, use_diis=True)
    assert abs(plain['energy'] - fast['energy']) < 1e-10
    assert fast['n_iter'] < plain['n_iter']


@pytest.mark.parametrize('R', [1.5, 2.0])
def test_diis_converges_stretched_water(R):
    """Plain SCF fails for stretched H2O/6-31G; DIIS converges to PySCF's answer."""
    mol = water(R)
    plain = rhf(mol, use_diis=False)
    fast = rhf(mol)

    mf = scf.RHF(mol)
    mf.conv_tol = 1e-12
    E_ref = mf.kernel()

    assert not plain['converged']
    assert fast['converged']
    assert abs(fast['energy'] - E_ref) < 1e-8
