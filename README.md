# When do single-reference methods fail?

I wrote RHF (with DIIS), UHF, MP2 and CCSD from scratch in Python and NumPy, checked each one against PySCF, and then stretched the bonds in H₂, H₂O and N₂ to measure two things. First, where each method's error against the exact answer (FCI) starts to grow. Second, whether the standard "multireference diagnostics" warn before it does.

![Error growth and four diagnostics against bond length for H2, H2O and N2](figures/diagnostics_warning.png)

*Top row: how much each method's error against FCI has grown since equilibrium. Rows below: the four diagnostics, with their usual thresholds dashed. Dotted lines mark where each method fails; dots mark where a diagnostic warns.*

## Headline result

- **Every single-reference method fails early.** Its error against FCI grows by more than 1 kcal/mol within about 0.25 Å of equilibrium. CCSD lasts longest, and it is exact only for two-electron H₂.
- **No standard diagnostic warns in time.** For H₂ and H₂O, the T1 diagnostic, the largest T2 amplitude, UHF ⟨S²⟩ and the HOMO–LUMO gap all cross their thresholds 0.08–0.6 Å *after* the failure.
- **N₂ fails both ways.** T1 never crosses 0.02, while the largest T2 amplitude and ⟨S²⟩ are already over threshold at equilibrium.
- **The thresholds catch big failures.** They flag errors of 5 kcal/mol or more (for water), not the first loss of chemical accuracy.

## What is in this repo

| Method | Code | Checked against | Agreement |
| --- | --- | --- | --- |
| RHF + DIIS | `src/rhf.py`, `src/diis.py` | `pyscf.scf.RHF` (H₂, H₂O, NH₃, CH₄ in 3 basis sets) | < 2×10⁻¹³ Eh |
| MP2 | `src/mp2.py` | `pyscf.mp.MP2`, plus a second spin-orbital version | < 4×10⁻¹⁰ Eh |
| CCSD | `src/ccsd.py` | `pyscf.cc.CCSD`; equals FCI for H₂ | < 10⁻⁹ Eh |
| UHF + ⟨S²⟩ | `src/uhf.py` | `pyscf.scf.UHF` and `spin_square` (stretched H₂, OH, H₂O, N₂) | < 10⁻⁸ Eh |

PySCF supplies only the integrals and the exact reference (FCI). Every comparison runs as a test: **68 pytest tests** in `tests/`.

## Results

**1. Where each method fails.** Failure means the error against FCI has grown by more than 1 kcal/mol from its value at equilibrium.

| System | Equilibrium | RHF | UHF | MP2 | CCSD |
| --- | --- | --- | --- | --- | --- |
| H₂ / cc-pVTZ | 0.74 Å | 0.86 Å | 0.86 Å | 0.92 Å | never (CCSD = FCI) |
| H₂O / 6-31G (both O–H) | 0.98 Å | 1.00 Å | 1.00 Å | 1.12 Å | 1.22 Å |
| N₂ / STO-3G | 1.20 Å | 1.25 Å | 1.25 Å | 1.25 Å | 1.30 Å |

Each method fails for its own reason:
- **RHF** keeps an ionic H⁺…H⁻ part in the wavefunction at every distance.
- **UHF** dissociates correctly only by mixing singlet and triplet states.
- **MP2** divides by an orbital-energy gap that closes, so it diverges.
- **CCSD** is non-variational and falls *below* the exact energy for water (beyond about 2.3 Å) and N₂ (beyond 1.75 Å, by 75 kcal/mol at 2.05 Å), before it stops converging.

![H2O error growth against FCI](figures/h2o_error_growth.png)

**2. Do the diagnostics warn in time?** This table shows the lead of each diagnostic in Å: the failure distance minus the distance where it first crosses its threshold. Positive means it warned in time.

| System, method | T1 > 0.02 | Largest \|T2\| > 0.1 | ⟨S²⟩ > 0.1 | Gap < 0.5 Eh |
| --- | --- | --- | --- | --- |
| H₂O, RHF | −0.48 | −0.30 | −0.38 | −0.60 |
| H₂O, MP2 | −0.36 | −0.18 | −0.26 | −0.48 |
| H₂O, CCSD | −0.26 | −0.08 | −0.16 | −0.38 |
| N₂, CCSD | never | +0.10* | +0.10* | −0.25 |

\* Already over the threshold at equilibrium: an alarm that is always on, not a warning.

Three findings stand out:
- **False alarm.** CCSD is exact for H₂, yet T1 passes 0.02 at 1.28 Å. The diagnostics describe how far the wavefunction is from a single determinant, not whether a given method can cope with it.
- **The answer depends on the tolerance.** At 5 kcal/mol instead of 1, all four diagnostics warn 0.2–0.5 Å early for water.
- **Largest |T2| is not well defined for N₂.** It changes when degenerate π orbitals are rotated, while the energy and T1 do not. A test in `tests/test_n2.py` shows this.

![N2 potential energy curves](figures/n2_curves.png)

## Limitations

- These are small molecules in small basis sets, chosen so that FCI stays affordable. N₂ is in STO-3G only.
- Each molecule has one stretching coordinate, and no multireference method (such as CASSCF) was used.
- Only T1 > 0.02 has a literature source (Lee & Taylor, 1989). The other three thresholds are rules of thumb or my own choice.
- Beyond about 2.1 Å (water) and 1.5 Å (N₂), lower RHF solutions exist. The scans follow the smooth branch from equilibrium. This affects only long-range numbers, not the failure distances or the diagnostics.

## References

1. A. Szabo and N. S. Ostlund, *Modern Quantum Chemistry*, Dover (1996).
2. Q. Sun et al., "Recent developments in the PySCF program package", *J. Chem. Phys.* 153, 024109 (2020).
3. T. D. Crawford group, [Programming Projects](https://github.com/CrawfordGroup/ProgrammingProjects).
4. T. J. Lee and P. R. Taylor, "A diagnostic for determining the quality of single-reference electron correlation methods", *Int. J. Quantum Chem. Symp.* 23, 199 (1989).
5. J. A. Gomez, T. M. Henderson and G. E. Scuseria, *J. Chem. Phys.* 145, 134103 (2016).

## Author

Nguyen Tran Nguyen Khoi, BSc Chemistry, Nottingham Trent University
