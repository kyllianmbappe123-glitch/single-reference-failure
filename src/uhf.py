"""Unrestricted Hartree-Fock (UHF): separate orbitals for alpha and beta electrons."""
import numpy as np
import scipy.linalg

from src.diis import DIIS


def spin_contamination(mol, Ca_occ, Cb_occ):
    """<S^2> of a UHF determinant: Sz(Sz+1) + n_beta - sum_ij |<alpha_i|beta_j>|^2."""
    S = mol.intor('int1e_ovlp')
    n_a, n_b = Ca_occ.shape[1], Cb_occ.shape[1]
    sz = (n_a - n_b) / 2
    overlap = Ca_occ.T @ S @ Cb_occ                     # alpha-beta orbital overlaps
    return sz * (sz + 1) + n_b - np.sum(overlap ** 2)


def uhf(mol, use_diis=True, diis_start=4, break_symmetry=False, mix_angle=np.pi / 6, guess_orbitals=None,
        e_conv=1e-10, d_conv=1e-8, max_iter=300, D_init=None, verbose=False):
    """Run UHF on a PySCF Mole object.

    break_symmetry=True rotates the HOMO and LUMO in opposite directions for alpha and beta
    in the starting guess, so a stretched singlet bond can find the lower, spin-broken solution.
    guess_orbitals: orbitals to start from (e.g. this geometry's RHF orbitals) instead of the
    core-Hamiltonian ones. For stretched H2O the core-guess HOMO is a lone pair, so rotating it
    does not break the O-H bonds; the RHF HOMO/LUMO pair does.
    D_init: optional (Da, Db) starting densities, e.g. from the previous scan point.
    diis_start: plain iterations before DIIS switches on, so a rough guess cannot steer
    DIIS into a higher-energy state (this happens for the OH radical from the core guess).

    Returns a dict with: energy, s2, mo_energy (a, b), mo_coeff (a, b), density (a, b),
    n_iter, converged, history.
    """
    S = mol.intor('int1e_ovlp')
    H = mol.intor('int1e_kin') + mol.intor('int1e_nuc')
    eri = mol.intor('int2e')
    E_nuc = mol.energy_nuc()
    n_a, n_b = mol.nelec                                 # numbers of alpha and beta electrons

    def solve(F, n):
        eps, C = scipy.linalg.eigh(F, S)
        return eps, C, C[:, :n] @ C[:, :n].T

    if D_init is not None:
        Da, Db = D_init
    else:
        if guess_orbitals is None:
            eps, C = scipy.linalg.eigh(H, S)             # core-Hamiltonian guess, same for both spins
        else:
            C = guess_orbitals
        Ca, Cb = C.copy(), C.copy()
        if break_symmetry:
            h, l = n_a - 1, n_a                          # HOMO and LUMO indices
            c, s = np.cos(mix_angle), np.sin(mix_angle)
            Ca[:, [h, l]] = np.column_stack([c * C[:, h] + s * C[:, l], -s * C[:, h] + c * C[:, l]])
            Cb[:, [h, l]] = np.column_stack([c * C[:, h] - s * C[:, l], s * C[:, h] + c * C[:, l]])
        Da, Db = Ca[:, :n_a] @ Ca[:, :n_a].T, Cb[:, :n_b] @ Cb[:, :n_b].T

    diis = DIIS() if use_diis else None
    E_old, converged, history = 0.0, False, []
    for it in range(1, max_iter + 1):
        J = np.einsum('pqrs,rs->pq', eri, Da + Db)     # Coulomb: both spins repel
        Ka = np.einsum('prqs,rs->pq', eri, Da)          # exchange: same spin only
        Kb = np.einsum('prqs,rs->pq', eri, Db)
        Fa, Fb = H + J - Ka, H + J - Kb
        E = 0.5 * np.einsum('pq,pq->', Da + Db, H) + 0.5 * (np.einsum('pq,pq->', Da, Fa)
                                                         + np.einsum('pq,pq->', Db, Fb)) + E_nuc
        history.append(E)

        if use_diis and it >= diis_start:               # one DIIS for both spins together
            err = np.stack([Fa @ Da @ S - S @ Da @ Fa, Fb @ Db @ S - S @ Db @ Fb])
            Fa, Fb = diis.extrapolate(np.stack([Fa, Fb]), err)

        eps_a, Ca, Da_new = solve(Fa, n_a)
        eps_b, Cb, Db_new = solve(Fb, n_b)
        dE = abs(E - E_old)
        dD = np.sqrt(np.mean((Da_new - Da) ** 2) + np.mean((Db_new - Db) ** 2))
        if verbose:
            print(f"iter {it:3d}   E = {E:.10f}   dE = {dE:.1e}   dD = {dD:.1e}")

        Da, Db, E_old = Da_new, Db_new, E
        if dE < e_conv and dD < d_conv:
            converged = True
            break

    # Final orbitals from the true Fock matrices of the converged densities, not the DIIS mixture
    J = np.einsum('pqrs,rs->pq', eri, Da + Db)
    eps_a, Ca, Da = solve(H + J - np.einsum('prqs,rs->pq', eri, Da), n_a)
    eps_b, Cb, Db = solve(H + J - np.einsum('prqs,rs->pq', eri, Db), n_b)

    s2 = spin_contamination(mol, Ca[:, :n_a], Cb[:, :n_b])
    return {"energy": E, "s2": s2, "mo_energy": (eps_a, eps_b), "mo_coeff": (Ca, Cb),
            "density": (Da, Db), "n_iter": it, "converged": converged, "history": history}


def atomic_spin_guess(mol, atom_spin):
    """Broken-symmetry start for a homonuclear diatomic: each atom in its high-spin state,
    spin up on the first atom and spin down on the second (e.g. two quartet N atoms for N2).

    Runs my own uhf() on one isolated atom in the same basis, then places its alpha and beta
    densities on the two atoms, with the spins swapped on the second one.
    """
    from pyscf import gto
    assert mol.natm == 2 and mol.atom_symbol(0) == mol.atom_symbol(1), 'needs two identical atoms'
    atom = gto.M(atom=f'{mol.atom_symbol(0)} 0 0 0', basis=mol.basis, spin=atom_spin, verbose=0)
    Da, Db = uhf(atom)['density']
    return scipy.linalg.block_diag(Da, Db), scipy.linalg.block_diag(Db, Da)
