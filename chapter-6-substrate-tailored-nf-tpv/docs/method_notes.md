# Method notes

This repository contains research-code routines for evaluating photon-tunnelling probabilities in one-dimensional multilayer near-field radiative-transfer structures.

The implementation is based on a scattering-matrix / transfer-matrix style treatment of layered planar media. The general physical setting follows fluctuational-electrodynamics descriptions of thermal radiation in one-dimensional layered media, where the near-field exchange is decomposed into frequency and in-plane-wavevector channels.

The core quantity used in the application scripts is the photon-tunnelling probability:

```text
xi(omega, beta)
```

where `omega` is angular frequency and `beta = k_parallel/k0` is the normalized in-plane wavevector.

The routines were used to evaluate multilayer near-field TPV configurations involving an ITO emitter, vacuum gap, InAs cell, and different substrate models. These calculations support the substrate-engineering analysis in the ACS Applied Materials & Interfaces paper and Chapter 6 of the thesis.

## Notes for users

- The code is research code and reflects the numerical workflow used for the associated paper/thesis calculations.
- The `src/nf_multilayers` directory contains the reusable routines.
- The `scripts` directory contains application-specific scripts and may require adjustment for new parameter sweeps or output locations.
- Generated numerical data and figures are intentionally not tracked by git.
