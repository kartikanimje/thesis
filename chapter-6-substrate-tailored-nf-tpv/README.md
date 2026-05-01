# Near-field TPV multilayers

Python research codes for computing photon-tunnelling probabilities, ξ(ω, β), in one-dimensional planar multilayer structures for near-field radiative heat transfer.

The repository is organized around two layers:

1. **Reusable core routines** for multilayer photon-tunnelling calculations using a scattering-matrix / transfer-matrix style implementation.
2. **Application scripts** used for substrate-tailored near-field thermophotovoltaic (TPV) calculations associated with an ACS Applied Materials & Interfaces paper and Chapter 6 of Kartika N. Nimje's doctoral thesis.

## Scientific context

The core routines are intended for planar multilayer near-field calculations of the photon-tunnelling probability ξ(ω, β), following the type of fluctuational-electrodynamics and scattering-matrix methodology used in the literature for one-dimensional layered media, including the formalism of Francoeur, Mengüç, and Vaillon.

The application scripts support calculations related to:

> Kartika N. Nimje, Julien Legendre, Michela F. Picardi, Alejandro W. Rodriguez, and Georgia T. Papadakis, “The Critical Role of Substrates in Mitigating the Power–Efficiency Trade-Off in Near-Field Thermophotovoltaics,” *ACS Applied Materials & Interfaces* (2025). DOI: 10.1021/acsami.5c17909

These results also form the basis of Chapter 6, “Substrate-Tailored Near-Field TPVs,” of the doctoral thesis:

> Kartika N. Nimje, *Photonic Strategies for Approaching Fundamental Limits in Thermophotovoltaic Energy Conversion*, Doctoral Thesis in Photonics, ICFO / UPC, 2026.

## Repository structure

```text
nearfield-tpv-multilayers/
├── src/nf_multilayers/        # reusable core routines
├── scripts/                   # paper/thesis calculation scripts
├── examples/                  # minimal usage examples
├── docs/                      # notes on method and thesis context
├── README.md
├── requirements.txt
├── pyproject.toml
└── CITATION.cff
```

## Core files

- `src/nf_multilayers/compute_transmission.py`: multilayer transmission calculation.
- `src/nf_multilayers/gtot.py`: Green-tensor component combinations used in the transfer calculation.
- `src/nf_multilayers/helper_functions.py`: helper functions including ξ(ω, β) calculation and integration terms.
- `src/nf_multilayers/dielectric_functions.py`: dielectric models for emitter, cell, and substrate materials.
- `src/nf_multilayers/parameters.py`: default parameters for the ITO/InAs near-field TPV case study.
- `src/nf_multilayers/config.py`: integration utilities.

## Application scripts

- `scripts/Fig2_optimal_substrate.py`: substrate/cell-thickness calculations associated with the ACS paper and Chapter 6.
- `scripts/Fig4_P2V_finalrun.py`: power-voltage related calculation script.
- `scripts/Fig4_P2V_prev_init.py`: previous-initialization version of the Fig. 4 calculation script.
- `scripts/PEC_psi_vs_delta.py`: PEC reference calculation.

## Installation

For a local editable installation, run from the repository root:

```bash
python -m pip install -e .
```

Or install the dependencies directly:

```bash
python -m pip install -r requirements.txt
```

## Minimal example

After installing the package, run:

```bash
python examples/compute_xi_example.py
```

The example evaluates ξ(ω, β) for a simple multilayer ITO/vacuum/InAs/substrate/vacuum stack using the default parameters.

## Scope and status

This folder contains **research code** for reproducibility and reuse. It is organized with a package-like structure so that the multilayer photon-tunnelling routines are separated from the figure-generation and application scripts. It is not yet a fully supported software package with a stable public API, full tests, or complete documentation.

Later versions may include refactoring, additional examples, tests, and package-level documentation.

## Citation

If you use this code, please cite the repository and the associated paper listed in `CITATION.cff`.

## License

A formal license will be added in a later update. Until then, please contact the author before reusing or redistributing the code.
