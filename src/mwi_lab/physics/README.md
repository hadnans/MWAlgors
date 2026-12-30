# `physics/`: tissue and propagation physics

`tissue.py` provides the dielectric models used to simulate data and to set the propagation velocity:

- **Models**: `ColeColeModel` (multi-pole Cole-Cole), `ConstantModel`, `TabulatedModel` (from CSV via
  `load_dielectric_csv`), `MixtureModel` (`maxwell_garnett`, `bruggeman`) and `TemperatureAdjustedModel`.
- **Library**: `list_tissues`, `get_tissue`, `register_tissue`, `resolve_model`.
- **Derived quantities**: `tissue_properties` (ε′, ε″, σ, loss tangent, phase velocity, wavelength,
  attenuation in dB/cm, penetration depth and impedance vs frequency), `complex_wavenumber`, `conductivity_from_permittivity`.
- **Layered media**: `Layer`, `fresnel_coefficients`, `multilayer_reflection`, `predict_layer_echoes`,
  `layered_impulse_response`. These drive the *Tissue & Physics* page and dispersion-aware imaging
  (`bpa_dispersive`).

`sparam_analysis.py` reads what a measured S11 or S21 says, without a dataset or the GUI:

- `analyze_reflection(f, s)`: resonances with loaded Q (`fit_q`), bands below a level, VSWR, impedance, and the ripple of
  a mismatched cable with the distance it comes from (`find_ripple`, `gate_ripple`).
- `analyze_transmission(f, s)`: strongest band, delay and path length, notches, signal-to-noise.
- `resonance_shift(f_ref, f_new)`: how far a resonance moved and the change of permittivity that this means.
- `noise_level(s)`: the noise of a sweep, from the sweep itself.

To add a tissue, call `register_tissue(name, ColeColeModel(...))`, or load a CSV with
`load_dielectric_csv`. It then appears in the Tissue page search.
