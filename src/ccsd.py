"""Spin-orbital CCSD (Stanton-Gauss equations, as in Crawford's Project #5)."""
from functools import partial

import numpy as np

from src.diis import DIIS
from src.mp2 import spin_orbital_integrals

ein = partial(np.einsum, optimize=True)   # einsum that picks a fast contraction order


def ccsd(mol, rhf_result, use_diis=True, e_conv=1e-10, t_conv=1e-8, max_iter=200, verbose=False):
    """CCSD correlation energy from canonical RHF orbitals.

    Returns a dict with: energy (correlation), t1, t2, n_iter, converged,
    t1_diagnostic, max_t2, history.
    """
    g, eps = spin_orbital_integrals(mol, rhf_result)   # g[p,q,r,s] = <pq||rs>
    no = mol.nelectron                                  # occupied spin orbitals
    o, v = slice(0, no), slice(no, None)
    f = np.diag(eps)                                    # canonical HF: Fock matrix is diagonal
    fov, foo, fvv = f[o, v], f[o, o], f[v, v]
    eo, ev = eps[o], eps[v]

    D1 = eo[:, None] - ev[None, :]
    D2 = eo[:, None, None, None] + eo[None, :, None, None] - ev[None, None, :, None] - ev[None, None, None, :]

    # Blocks of <pq||rs> that the equations use
    oovv = g[o, o, v, v]
    oooo, vvvv = g[o, o, o, o], g[v, v, v, v]
    ooov, vovv = g[o, o, o, v], g[v, o, v, v]
    ovvo, ovov = g[o, v, v, o], g[o, v, o, v]
    oovo, vvvo = g[o, o, v, o], g[v, v, v, o]
    ovoo, ovvv = g[o, v, o, o], g[o, v, v, v]

    t1 = np.zeros_like(D1)
    t2 = oovv / D2                                      # MP2 amplitudes as the starting guess

    def energy(t1, t2):
        return (ein('ia,ia->', fov, t1)
                + 0.25 * ein('ijab,ijab->', oovv, t2)
                + 0.5 * ein('ijab,ia,jb->', oovv, t1, t1))

    diis = DIIS() if use_diis else None
    E_old, converged, history = energy(t1, t2), False, []
    for it in range(1, max_iter + 1):
        # Effective doubles: tau (full) and tau-tilde (half of the t1*t1 part)
        tt = ein('ia,jb->ijab', t1, t1)
        tt = tt - tt.transpose(0, 1, 3, 2)
        tau = t2 + tt
        taut = t2 + 0.5 * tt

        # One-particle intermediates
        Fae = (fvv - np.diag(np.diag(fvv)) - 0.5 * ein('me,ma->ae', fov, t1)
               + ein('mf,amef->ae', t1, vovv)
               - 0.5 * ein('mnaf,mnef->ae', taut, oovv))
        Fmi = (foo - np.diag(np.diag(foo)) + 0.5 * ein('ie,me->mi', t1, fov)
               + ein('ne,mnie->mi', t1, ooov)
               + 0.5 * ein('inef,mnef->mi', taut, oovv))
        Fme = fov + ein('nf,mnef->me', t1, oovv)

        # Two-particle intermediates
        Wmnij = (oooo + ein('je,mnie->mnij', t1, ooov) - ein('ie,mnje->mnij', t1, ooov)
                 + 0.25 * ein('ijef,mnef->mnij', tau, oovv))
        Wabef = (vvvv - ein('mb,amef->abef', t1, vovv) + ein('ma,bmef->abef', t1, vovv)
                 + 0.25 * ein('mnab,mnef->abef', tau, oovv))
        Wmbej = (ovvo + ein('jf,mbef->mbej', t1, ovvv) - ein('nb,mnej->mbej', t1, oovo)
                 - ein('jnfb,mnef->mbej', 0.5 * t2 + ein('jf,nb->jnfb', t1, t1), oovv))

        # T1 equation
        r1 = (fov + ein('ie,ae->ia', t1, Fae) - ein('ma,mi->ia', t1, Fmi)
              + ein('imae,me->ia', t2, Fme) - ein('nf,naif->ia', t1, ovov)
              - 0.5 * ein('imef,maef->ia', t2, ovvv)
              - 0.5 * ein('mnae,nmei->ia', t2, oovo))

        # T2 equation
        Fbe = Fae - 0.5 * ein('mb,me->be', t1, Fme)
        Fmj = Fmi + 0.5 * ein('je,me->mj', t1, Fme)
        P_ab = ein('ijae,be->ijab', t2, Fbe)
        P_ij = ein('imab,mj->ijab', t2, Fmj)
        ring = ein('imae,mbej->ijab', t2, Wmbej) - ein('ie,ma,mbej->ijab', t1, t1, ovvo)
        r2 = (oovv
              + P_ab - P_ab.transpose(0, 1, 3, 2)
              - P_ij + P_ij.transpose(1, 0, 2, 3)
              + 0.5 * ein('mnab,mnij->ijab', tau, Wmnij)
              + 0.5 * ein('ijef,abef->ijab', tau, Wabef)
              + ring - ring.transpose(1, 0, 2, 3) - ring.transpose(0, 1, 3, 2) + ring.transpose(1, 0, 3, 2))
        x = ein('ie,abej->ijab', t1, vvvo)
        r2 += x - x.transpose(1, 0, 2, 3)
        y = ein('ma,mbij->ijab', t1, ovoo)
        r2 -= y - y.transpose(0, 1, 3, 2)

        t1_new, t2_new = r1 / D1, r2 / D2
        dt = np.sqrt(np.mean((t2_new - t2) ** 2) + np.mean((t1_new - t1) ** 2))
        if use_diis:                                    # same DIIS as RHF, applied to the amplitudes
            t_vec = np.concatenate([t1_new.ravel(), t2_new.ravel()])
            err = t_vec - np.concatenate([t1.ravel(), t2.ravel()])
            t_vec = diis.extrapolate(t_vec, err)
            t1_new, t2_new = t_vec[:t1.size].reshape(t1.shape), t_vec[t1.size:].reshape(t2.shape)
        t1, t2 = t1_new, t2_new
        E = energy(t1, t2)
        history.append(E)
        dE = abs(E - E_old)
        if verbose:
            print(f"iter {it:3d}   E_corr = {E:.10f}   dE = {dE:.1e}   dT = {dt:.1e}")
        E_old = E
        if dE < e_conv and dt < t_conv:
            converged = True
            break

    # Diagnostics for Phase 4 (closed shell: spin-orbital t1 norm counts each spatial amplitude twice)
    t1_diag = np.sqrt(np.sum(t1 ** 2) / 2 / mol.nelectron)
    return {"energy": E, "t1": t1, "t2": t2, "n_iter": it, "converged": converged,
            "t1_diagnostic": t1_diag, "max_t2": np.max(np.abs(t2)), "history": history}
