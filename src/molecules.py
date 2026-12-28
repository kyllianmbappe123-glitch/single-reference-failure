"""Test geometries in Angstrom (near-equilibrium)."""
GEOMETRIES = {
    'H2':  'H 0 0 0; H 0 0 0.74',
    'H2O': 'O 0 0 0.1173; H 0 0.7572 -0.4692; H 0 -0.7572 -0.4692',
    'NH3': 'N 0 0 0.1162; H 0 0.9377 -0.2711; H 0.8121 -0.4689 -0.2711; H -0.8121 -0.4689 -0.2711',
    'CH4': 'C 0 0 0; H 0.6291 0.6291 0.6291; H -0.6291 -0.6291 0.6291; H -0.6291 0.6291 -0.6291; H 0.6291 -0.6291 -0.6291',
}


def water(R, basis='6-31g'):
    """H2O with both O-H bonds at R Angstrom and the H-O-H angle fixed at 104.5 degrees."""
    import numpy as np
    from pyscf import gto
    half = np.deg2rad(104.5 / 2)
    y, z = R * np.sin(half), R * np.cos(half)
    return gto.M(atom=f'O 0 0 0; H 0 {y} {z}; H 0 {-y} {z}', basis=basis, verbose=0)


def nitrogen(R, basis='sto-3g'):
    """N2 with bond length R (Angstrom)."""
    from pyscf import gto
    return gto.M(atom=f'N 0 0 0; N 0 0 {R}', basis=basis, verbose=0)
