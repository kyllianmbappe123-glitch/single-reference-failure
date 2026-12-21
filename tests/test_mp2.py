"""Tests for src/mp2.py: PySCF agreement, a textbook value, and spatial = spin-orbital form."""
import numpy as np
import pytest
from pyscf import gto, scf, mp

from src.rhf import rhf
from src.mp2 import mp2, mp2_spin_orbital
from src.molecules import GEOMETRIES

BASES = ['sto-3g', '6-31g', 'cc-pvdz']


@pytest.mark.parametrize('basis', BASES)
@pytest.mark.parametrize('name', list(GEOMETRIES))
def test_mp2_matches_pyscf(name, basis):
    """MP2 correlation energy agrees with pyscf.mp.MP2."""
    mol = gto.M(atom=GEOMETRIES[name], basis=basis, verbose=0)
    res = rhf(mol, d_conv=1e-10)          # correlation energies need tightly converged orbitals

    mf = scf.RHF(mol)
    mf.conv_tol = 1e-12
    mf.kernel()
    E_ref = mp.MP2(mf).kernel()[0]

    assert abs(mp2(mol, res) - E_ref) < 1e-8


@pytest.mark.parametrize('name', ['H2', 'H2O'])
def test_spin_orbital_form_equals_spatial_form(name):
    """Two different formulas, one answer: this checks the spin-orbital integrals that CCSD will use."""
    mol = gto.M(atom=GEOMETRIES[name], basis='6-31g', verbose=0)
    res = rhf(mol, d_conv=1e-10)
    assert abs(mp2(mol, res) - mp2_spin_orbital(mol, res)) < 1e-12


def test_heh_plus_mp2_szabo_ostlund():
    """HeH+ in the Szabo & Ostlund basis gives the textbook MP2 energy."""
    c = [0.444635, 0.535328, 0.154329]
    a = np.array([0.109818, 0.405771, 2.22766])
    sto3g = lambda zeta: [[0, *zip(a * zeta**2, c)]]
    mol = gto.M(atom='He 0 0 0; H 0 0 1.4632', unit='Bohr', charge=1,
                basis={'He': sto3g(2.0925), 'H': sto3g(1.24)}, verbose=0)
    res = rhf(mol, d_conv=1e-10)
    assert abs(mp2(mol, res) - (-0.01453)) < 1e-5
