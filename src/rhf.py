"""Restricted Hartree-Fock (RHF) for closed-shell molecules, using integrals from PySCF."""
import numpy as np
import scipy.linalg

from src.diis import DIIS


def rhf(mol, use_diis=True, e_conv=1e-10, d_conv=1e-8, max_iter=200, D_init=None, verbose=False):
    """Run RHF on a PySCF Mole object.

    Returns a dict with: energy, mo_energy, mo_coeff, density, n_iter, converged,
    history (energy at each iteration).
    """
    if mol.nelectron % 2 != 0:
        raise ValueError("RHF needs an even number of electrons; use UHF instead.")

    S = mol.intor('int1e_ovlp')                          # overlap
    H = mol.intor('int1e_kin') + mol.intor('int1e_nuc')  # core Hamiltonian
    eri = mol.intor('int2e')                             # (pq|rs), shape (n, n, n, n)
    E_nuc = mol.energy_nuc()
    n_occ = mol.nelectron // 2

    def solve(F):
        eps, C = scipy.linalg.eigh(F, S)                 # solves FC = SCε directly
        D = C[:, :n_occ] @ C[:, :n_occ].T
        return eps, C, D

    if D_init is None:
        eps, C, D = solve(H)                             # core-Hamiltonian guess
    else:
        D = D_init                                       # e.g. previous scan point

    diis = DIIS() if use_diis else None
    E_old, converged, history = 0.0, False, []
    for it in range(1, max_iter + 1):
        J = np.einsum('pqrs,rs->pq', eri, D)
        K = np.einsum('prqs,rs->pq', eri, D)
        F = H + 2 * J - K
        E = np.einsum('pq,pq->', D, H + F) + E_nuc
        history.append(E)

        if use_diis:
            error = F @ D @ S - S @ D @ F               # zero when converged
            F = diis.extrapolate(F, error)

        eps, C, D_new = solve(F)
        dE = abs(E - E_old)
        dD = np.sqrt(np.mean((D_new - D) ** 2))
        if verbose:
            print(f"iter {it:3d}   E = {E:.10f}   dE = {dE:.1e}   dD = {dD:.1e}")

        D, E_old = D_new, E
        if dE < e_conv and dD < d_conv:
            converged = True
            break

    # Final orbitals from the true Fock matrix of the converged density, not the DIIS mixture:
    # MP2 and CCSD need exact orbital energies (matters when starting from D_init in a scan)
    F = H + 2 * np.einsum('pqrs,rs->pq', eri, D) - np.einsum('prqs,rs->pq', eri, D)
    eps, C, D = solve(F)

    return {"energy": E, "mo_energy": eps, "mo_coeff": C, "density": D,
            "n_iter": it, "converged": converged, "history": history}
