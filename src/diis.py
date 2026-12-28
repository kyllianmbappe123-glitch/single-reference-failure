"""DIIS (Pulay) extrapolation for SCF convergence."""
import numpy as np


class DIIS:
    """Keeps the last few Fock matrices and their errors, and mixes them into a better guess."""

    def __init__(self, max_vec=8):
        self.max_vec = max_vec
        self.focks, self.errors = [], []

    def extrapolate(self, F, error):
        """Store F and its error, then return the mix of stored F matrices whose errors cancel best."""
        self.focks.append(F)
        self.errors.append(error)
        if len(self.focks) > self.max_vec:          # keep only the most recent ones
            self.focks.pop(0)
            self.errors.pop(0)

        n = len(self.focks)
        if n < 2:
            return F

        # Pulay's equations: minimise |sum c_i e_i| subject to sum c_i = 1
        B = -np.ones((n + 1, n + 1))
        B[n, n] = 0.0
        for i in range(n):
            for j in range(n):
                B[i, j] = np.vdot(self.errors[i], self.errors[j])
        rhs = np.zeros(n + 1)
        rhs[n] = -1.0
        c = np.linalg.lstsq(B, rhs, rcond=None)[0][:n]

        return sum(ci * Fi for ci, Fi in zip(c, self.focks))
