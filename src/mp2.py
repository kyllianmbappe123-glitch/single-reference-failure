"""MP2 correlation energy on top of RHF, written two ways: spatial orbitals and spin orbitals."""
import numpy as np


def ao_to_mo(eri_ao, C):
    """Transform (pq|rs) from the AO basis to the MO basis, one index at a time."""
    eri = np.einsum('pqrs,pi->iqrs', eri_ao, C)
    eri = np.einsum('iqrs,qj->ijrs', eri, C)
    eri = np.einsum('ijrs,rk->ijks', eri, C)
    eri = np.einsum('ijks,sl->ijkl', eri, C)
    return eri


def mp2(mol, rhf_result):
    """Closed-shell MP2 correlation energy from spatial-orbital integrals (ia|jb)."""
    C = rhf_result['mo_coeff']
    eps = rhf_result['mo_energy']
    n_occ = mol.nelectron // 2

    eri_mo = ao_to_mo(mol.intor('int2e'), C)
    o, v = slice(0, n_occ), slice(n_occ, None)
    ovov = eri_mo[o, v, o, v]                            # (ia|jb)

    e_o, e_v = eps[o], eps[v]
    denom = (e_o[:, None, None, None] - e_v[None, :, None, None]
             + e_o[None, None, :, None] - e_v[None, None, None, :])

    # E = sum_ijab (ia|jb) [2 (ia|jb) - (ib|ja)] / (e_i + e_j - e_a - e_b)
    return np.einsum('iajb,iajb,iajb->', ovov, 2 * ovov - ovov.transpose(0, 3, 2, 1), 1 / denom)


def spin_orbital_integrals(mol, rhf_result):
    """Antisymmetrised spin-orbital integrals <pq||rs> and spin-orbital energies.

    Spin orbitals are ordered alpha, beta, alpha, beta, ... so index 2p and 2p+1 share spatial orbital p.
    """
    C = rhf_result['mo_coeff']
    eps = rhf_result['mo_energy']
    eri_mo = ao_to_mo(mol.intor('int2e'), C)            # chemists' (pq|rs), spatial
    n = C.shape[1]

    spin = np.arange(2 * n) % 2                          # 0 = alpha, 1 = beta
    same = (spin[:, None] == spin[None, :]).astype(float)
    eri_spin = np.kron(eri_mo, np.ones((2, 2, 2, 2)))    # copy each spatial integral into a 2x2x2x2 block
    eri_spin *= same[:, :, None, None] * same[None, None, :, :]   # (pq|rs) needs spin(p)=spin(q), spin(r)=spin(s)

    phys = eri_spin.transpose(0, 2, 1, 3)                # <pq|rs> = (pr|qs)
    asym = phys - phys.transpose(0, 1, 3, 2)             # <pq||rs> = <pq|rs> - <pq|sr>
    return asym, np.repeat(eps, 2)


def mp2_spin_orbital(mol, rhf_result):
    """Same MP2 energy from spin orbitals: E = 1/4 sum_ijab |<ij||ab>|^2 / (e_i + e_j - e_a - e_b)."""
    asym, eps = spin_orbital_integrals(mol, rhf_result)
    n_occ = mol.nelectron
    o, v = slice(0, n_occ), slice(n_occ, None)
    e_o, e_v = eps[o], eps[v]
    denom = (e_o[:, None, None, None] + e_o[None, :, None, None]
             - e_v[None, None, :, None] - e_v[None, None, None, :])
    return 0.25 * np.einsum('ijab,ijab->', asym[o, o, v, v] ** 2, 1 / denom)
