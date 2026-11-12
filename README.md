# Near Black Holes

Modeling the emission spectrum of isolated black holes in the solar neighborhood (within ~15 pc) as they accrete from the interstellar medium (ISM).

## Description

This repository uses the GRMHD code **[KHARMA](https://github.com/AFD-Illinois/kharma)** to simulate gas accretion from the ISM onto nearby isolated black holes. It then uses the Monte Carlo radiative-transfer codes **grmonty** or **[GPUmonty](https://black-hole-group.github.io/gpumonty)** to post-process the simulations and reproduce the emission spectrum.

The project's motivation and target spectra come from the search for isolated black hole candidates within 15 pc of the Solar System in Gaia DR3 (Nosirov et al. 2026). The long-term goal is a general model of a black hole **moving through the ISM**. From that one model, we want to get all of the project's target emission components (thermal bremsstrahlung, synchrotron and inverse Compton).

## Branch structure

The repository is organized in four branches:

```
main ─────────────────────────────────────────────────────────►  (general model)
  │                                                    ▲
  ├── synchrotron ── magnetized gas + synchrotron ─────┤
  ├── compton ────── inverse Compton emission ─────────┤
  └── moving-bh ──── BH moving through the ISM ────────┘
```

| Branch | Purpose |
|---|---|
| `main` | Main project organization: documentation, shared tools, and everything that **is already running and validated**. Only working code is merged here. |
| `synchrotron` | Adds a magnetic field to the accreting gas and reproduces the **synchrotron** emission. |
| `compton` | Reproduces the **inverse Compton** (scattering) component of the spectrum. |
| `moving-bh` | First steps toward a **black hole moving through the ISM** (Bondi–Hoyle–Lyttleton accretion). |

### Long-term goal

Each branch develops one piece of the physics on its own. As each piece is validated, it is merged into `main`. At the end, `main` should hold the most general model: a black hole moving through the ISM, from which all of the target emission components can be computed in one consistent setup.

### Working conventions (tentative)

- `main` should always be in a working state. Experimental work stays in the feature branches.
- Merge `main` into each feature branch regularly so the branches don't drift too far apart.
- Merge a branch back into `main` only after its results have been checked (for example, against semi-analytical spectra).
- This structure is a starting point and may change as the project grows.

## References

### Scientific articles

1. Nosirov, A., Bambi, C., Gao, L., de Bruijne, J., Jiang, J., Santangelo, A., & Xie, F.-G. 2026, *Searching for Isolated Black Hole Candidates within 15 pc of the Solar System in Gaia DR3*, ApJ, 1004, 21. [doi:10.3847/1538-4357/ae6805](https://doi.org/10.3847/1538-4357/ae6805)
2. Kim, Y., & Most, E. R. 2025, *General relativistic magnetized Bondi-Hoyle-Lyttleton accretion with a spin-field misalignment: Jet nutation, polarity reversals, and Magnus drag*, Phys. Rev. D, 111, 083025. [doi:10.1103/PhysRevD.111.083025](https://doi.org/10.1103/PhysRevD.111.083025)
3. Galishnikova, A., Philippov, A., Quataert, E., Chatterjee, K., & Liska, M. 2025, *Strongly Magnetized Accretion with Low Angular Momentum Produces a Weak Jet*, ApJ, 978, 148. [doi:10.3847/1538-4357/ad9926](https://doi.org/10.3847/1538-4357/ad9926)
4. Kaaz, N., Murguia-Berthier, A., Chatterjee, K., Liska, M. T. P., & Tchekhovskoy, A. 2023, *Jet Formation in 3D GRMHD Simulations of Bondi–Hoyle–Lyttleton Accretion*, ApJ, 950, 31. [doi:10.3847/1538-4357/acc7a1](https://doi.org/10.3847/1538-4357/acc7a1)

### Codes

- **KHARMA**: Prather, B. S. 2024, *KHARMA: Flexible, Portable Performance for GRMHD*, [arXiv:2408.01361](https://arxiv.org/abs/2408.01361). Code: <https://github.com/AFD-Illinois/kharma>
- **grmonty**: Dolence, J. C., Gammie, C. F., Mościbrodzka, M., & Leung, P. K. 2009, *grmonty: a Monte Carlo Code for Relativistic Radiative Transport*, ApJS, 184, 387. [arXiv:0909.0708](https://arxiv.org/abs/0909.0708)
- **GPUmonty**: Motta, P. N., Nemmen, R., & Joshi, A. V. 2026, *GPUmonty: A GPU-accelerated relativistic Monte Carlo radiative transfer code*, [arXiv:2602.13198](https://arxiv.org/abs/2602.13198). Documentation: <https://black-hole-group.github.io/gpumonty>
