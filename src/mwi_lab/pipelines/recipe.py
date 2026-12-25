"""The processing recipe: the ordered, editable list of steps between the loaded scan and the image (Qt-free).

A `Step` is plain data (operation, parameters, on/off). `RecipeRunner.run` replays the steps on the raw scan
and keeps the intermediate datasets, so after an edit only the changed step and the ones behind it run again.

The recipe travels with the data in ``dataset.metadata["recipe"]``: undo, redo and sessions need nothing extra.

Two operations need a dataset besides their parameters, looked up by step uid in a `StepData` dict:
- ``attach_empty``: the empty scan to attach. It can be replayed like any other step.
- ``fixed``: something the recipe cannot repeat by itself (for example a calibration dialog). The stored output
  is used as it is, so the steps before it are locked until it is removed.
"""

from __future__ import annotations

import json
import re
import threading
import uuid
from collections import OrderedDict
from dataclasses import dataclass, field, replace
from typing import Any, Callable, Mapping, Optional, Sequence

import numpy as np

from mwi_lab.algorithms._core.spec import ParamSpec
from mwi_lab.algorithms.registry import RegisteredAlgorithm, run_entry
from mwi_lab.core.dataset import MWIDataset
from mwi_lab.core.fingerprint import dataset_fingerprint
from mwi_lab.pipelines.history_names import friendly_step
from mwi_lab.preprocessing.time_conversion import AUTO_TIME_SETTINGS

RECIPE_KEY = "recipe"
FIXED = "fixed"
ALGO_PREFIX = "algo:"
StepData = Mapping[str, MWIDataset]

# Where a new step belongs when it is added (see `insert_position`).
SETUP, REFERENCE, SUBTRACT, MEDIUM, FREQUENCY, CONVERT, TIME = range(7)

WINDOWS = ("none", "hann", "hamming", "blackman", "kaiser", "tukey")
SUBTRACT_MODES = ("empty_reference", "drift_aware", "spatial_average", "rotational_differential", "mean_rotation")


@dataclass(frozen=True)
class Step:
    op: str
    params: dict[str, Any] = field(default_factory=dict)
    enabled: bool = True
    uid: str = field(default_factory=lambda: uuid.uuid4().hex[:12])
    title: str = ""  # only for `fixed` steps, which have no operation to take a name from

    def to_dict(self) -> dict[str, Any]:
        return {"op": self.op, "params": self.params, "enabled": self.enabled, "uid": self.uid, "title": self.title}

    @staticmethod
    def from_dict(d: Mapping[str, Any]) -> "Step":
        return Step(str(d["op"]), dict(d.get("params") or {}), bool(d.get("enabled", True)),
                    str(d.get("uid") or uuid.uuid4().hex[:12]), str(d.get("title") or ""))

    def signature(self) -> str:
        """Equal for steps that do the same thing."""
        uid = self.uid if self.op in (FIXED, "attach_empty") else ""
        return json.dumps([self.op, self.params, uid], sort_keys=True, default=str)


class RecipeStepError(ValueError):
    """One step could not run; `index` is its position in the recipe."""

    def __init__(self, index: int, step: Step, reason: str) -> None:
        super().__init__(f"Step {index + 1}, {step_title(step)}: {reason}")
        self.index, self.step, self.reason = index, step, reason


@dataclass(frozen=True)
class OpSpec:
    """One operation the recipe knows: its form, where it belongs and how to run it."""

    id: str
    title: str
    rank: int
    run: Callable[..., MWIDataset]
    params: tuple[ParamSpec, ...] = ()
    help: str = ""
    addable: bool = True  # offered in "Add step"; the others come from their own page
    needs_data: bool = False
    s_only: bool = False  # changes S(f) and leaves existing time signals as they are
    summary: Optional[Callable[[Mapping[str, Any]], str]] = None

    def defaults(self) -> dict[str, Any]:
        return {p.name: p.default for p in self.params}


# ---------------------------------------------------------------------- operations
def _positions(ds: MWIDataset, positions: Any) -> MWIDataset:
    from mwi_lab.core.setup_ops import set_positions

    return set_positions(ds, np.asarray(positions, dtype=np.float64))


def _subset(ds: MWIDataset, indices: Any) -> MWIDataset:
    from mwi_lab.core.setup_ops import subset_antennas

    return subset_antennas(ds, [int(i) for i in indices])


def _remap(ds: MWIDataset, records: Any) -> MWIDataset:
    from mwi_lab.core.setup_ops import remap_pairs

    return remap_pairs(ds, [dict(r) for r in records])


def _expand(ds: MWIDataset) -> MWIDataset:
    from mwi_lab.core.channels import expand_channels

    return expand_channels(ds)


def _attach_empty(ds: MWIDataset, data: MWIDataset) -> MWIDataset:
    from mwi_lab.preprocessing.reference import attach_reference

    return attach_reference(ds, data)


def _subtract(ds: MWIDataset, mode: str, step_shift: int = 1) -> MWIDataset:
    from mwi_lab.preprocessing.reference import subtract_background

    if mode == "empty_reference" and ds.reference_S is None and ds.reference_time_signals is None:
        raise ValueError("No empty scan is attached. Attach it first, or choose another method.")
    return subtract_background(ds, mode, int(step_shift))


def _guard_medium(ds: MWIDataset) -> None:
    from mwi_lab.preprocessing.propagation import is_dispersion_corrected

    if is_dispersion_corrected(ds):
        raise ValueError("The data is already corrected for dispersion with the earlier medium. Set the medium before that.")


def _medium(ds: MWIDataset, er: float) -> MWIDataset:
    from mwi_lab.preprocessing.propagation import set_propagation_medium

    _guard_medium(ds)
    return set_propagation_medium(ds, float(er))


def _known_medium(name: str) -> str:
    """Typed media live only in one run of the app, but their name states the values: register them again."""
    from mwi_lab.physics.tissue import TISSUE_LIBRARY, ConstantModel, get_tissue, register_tissue

    typed = re.fullmatch(r"custom_er([\d.e+-]+)_s([\d.e+-]+)", name)
    if typed and name not in TISSUE_LIBRARY:
        try:
            get_tissue(name)
        except (KeyError, ValueError):
            register_tissue(ConstantModel(name, float(typed[1]), float(typed[2]), description="Typed in the measurement setup"))
    return name


def _medium_tissue(ds: MWIDataset, tissue: str, f_ref_hz: Optional[float] = None) -> MWIDataset:
    from mwi_lab.preprocessing.propagation import set_propagation_medium_from_tissue

    _guard_medium(ds)
    return set_propagation_medium_from_tissue(ds, _known_medium(tissue), f_ref_hz)


def _cover_layers(ds: MWIDataset, layers: Any) -> MWIDataset:
    from mwi_lab.physics.measurement_setup import correct_cover_layers
    from mwi_lab.physics.tissue import Layer

    return correct_cover_layers(ds, [Layer(_known_medium(str(name)), float(t)) for name, t in layers])


def _dispersion(ds: MWIDataset, max_gain_db: float) -> MWIDataset:
    from mwi_lab.preprocessing.propagation import dispersion_input, is_dispersion_corrected

    if is_dispersion_corrected(ds):
        raise ValueError("The data is already corrected for dispersion.")
    return dispersion_input(ds, "", float(max_gain_db))


def _crop(ds: MWIDataset, f_min_ghz: Optional[float], f_max_ghz: Optional[float]) -> MWIDataset:
    from mwi_lab.preprocessing.frequency import crop_frequency_band

    hz = [None if v is None else float(round(float(v) * 1e9)) for v in (f_min_ghz, f_max_ghz)]
    return crop_frequency_band(ds, *hz)


def _window(ds: MWIDataset, window: str, beta: float = 6.0) -> MWIDataset:
    from mwi_lab.preprocessing.frequency import apply_frequency_window

    return apply_frequency_window(ds, window=window, beta=float(beta))  # type: ignore[arg-type]


def _outliers(ds: MWIDataset, z_thresh: float = 5.0) -> MWIDataset:
    from mwi_lab.preprocessing.frequency import remove_frequency_outliers

    return remove_frequency_outliers(ds, float(z_thresh))


def _resample(ds: MWIDataset) -> MWIDataset:
    from mwi_lab.preprocessing.frequency import resample_uniform_frequency

    return resample_uniform_frequency(ds)[0]


def _detrend(ds: MWIDataset) -> MWIDataset:
    from mwi_lab.preprocessing.frequency import detrend_linear_phase

    return detrend_linear_phase(ds)


def _normalize(ds: MWIDataset) -> MWIDataset:
    from mwi_lab.preprocessing.frequency import normalize_channel_amplitudes

    return normalize_channel_amplitudes(ds)


def _ref_plane(ds: MWIDataset, delay_ps: float) -> MWIDataset:
    from mwi_lab.preprocessing.calibration import apply_reference_plane_extension

    return apply_reference_plane_extension(ds, float(delay_ps) * 1e-12)


def _keep_delays(ds: MWIDataset, t_start_ns: Optional[float], t_stop_ns: Optional[float]) -> MWIDataset:
    from mwi_lab.preprocessing.conditioning import keep_delays

    return keep_delays(ds, *(None if v is None else float(v) * 1e-9 for v in (t_start_ns, t_stop_ns)))


def _system_cal(ds: MWIDataset, mode: str, gate_ns: float, noise_db: float) -> MWIDataset:
    from mwi_lab.preprocessing.conditioning import calibrate_system

    return calibrate_system(ds, mode, float(gate_ns), float(noise_db))


def _harmonic(ds: MWIDataset) -> MWIDataset:
    from mwi_lab.preprocessing.conditioning import to_harmonic_grid

    return to_harmonic_grid(ds)


def _to_time(ds: MWIDataset, mode: str, pad_factor: int, window: str, beta: float = 6.0,
             keep_complex: bool = True) -> MWIDataset:
    from mwi_lab.preprocessing.time_conversion import sparam_to_time

    return sparam_to_time(ds, mode=mode, pad_factor=int(pad_factor), window=window, beta=float(beta),  # type: ignore[arg-type]
                          keep_complex=bool(keep_complex))


def _zoom_time(ds: MWIDataset, t_start_ns: float, t_stop_ns: float, window: str, beta: float = 6.0) -> MWIDataset:
    from mwi_lab.preprocessing.time_conversion import iczt_to_time

    return iczt_to_time(ds, float(t_start_ns) * 1e-9, float(t_stop_ns) * 1e-9, n_time=512, window=window,  # type: ignore[arg-type]
                        beta=float(beta))


def _gate(ds: MWIDataset, t_start_ns: float, t_stop_ns: float, gate_type: str = "bandpass",
          shape: str = "tukey") -> MWIDataset:
    from mwi_lab.preprocessing.time_domain import apply_time_gate

    if float(t_stop_ns) <= float(t_start_ns):
        raise ValueError("The gate must stop later than it starts.")
    return apply_time_gate(ds, float(t_start_ns) * 1e-9, float(t_stop_ns) * 1e-9, gate_type=gate_type,  # type: ignore[arg-type]
                           shape=shape)  # type: ignore[arg-type]


def _envelope(ds: MWIDataset) -> MWIDataset:
    from mwi_lab.preprocessing.time_conversion import compute_hilbert_envelope

    return compute_hilbert_envelope(ds)


def _pulse(ds: MWIDataset) -> MWIDataset:
    from mwi_lab.preprocessing.time_domain import pulse_compression_matched_filter

    return pulse_compression_matched_filter(ds)


def _wavelet(ds: MWIDataset) -> MWIDataset:
    from mwi_lab.algorithms.signal.features import wavelet_denoise_dataset

    return wavelet_denoise_dataset(ds)


def _svd(ds: MWIDataset, n_components: int = 1) -> MWIDataset:
    from mwi_lab.algorithms.preprocessing.svd_clutter import svd_clutter_projection

    return svd_clutter_projection(ds, n_clutter_components=int(n_components))


def _fixed(_ds: MWIDataset, data: MWIDataset) -> MWIDataset:
    return data


_SUBTRACT_TEXT = {
    "empty_reference": "empty scan", "spatial_average": "average of all channels",
    "rotational_differential": "rotated by one step", "mean_rotation": "rotation mean",
}
_WINDOW = ParamSpec("window", "choice", "hann", choices=WINDOWS, label="Window", help="Taper over the band. Lowers echo side lobes.")
_BETA = ParamSpec("beta", "float", 6.0, min=0.0, max=30.0, step=0.5, label="Kaiser beta", help="Used by the Kaiser window only.")


def _ghz(p: Mapping[str, Any]) -> str:
    lo, hi = p.get("f_min_ghz"), p.get("f_max_ghz")
    return f"{'start' if lo is None else format(float(lo), 'g')} to {'end' if hi is None else format(float(hi), 'g')} GHz"


OPS: dict[str, OpSpec] = {o.id: o for o in (
    OpSpec("positions", "Antenna positions", SETUP, _positions, addable=False, help="Set on the Geometry page.",
           summary=lambda p: f"{len(p['positions'])} antennas"),
    OpSpec("subset", "Selected antennas", SETUP, _subset, addable=False, help="Set on the Geometry page.",
           summary=lambda p: f"{len(p['indices'])} kept"),
    OpSpec("remap", "File mapping", SETUP, _remap, addable=False, help="Set on the Geometry page.",
           summary=lambda p: f"{len(p['records'])} files"),
    OpSpec("expand", "Add reverse channels", SETUP, _expand, addable=False, help="Set on the Geometry page."),
    OpSpec("attach_empty", "Attach empty scan", REFERENCE, _attach_empty, addable=False, needs_data=True,
           help="The scan without the object, subtracted by the next step."),
    OpSpec("subtract", "Subtract background", SUBTRACT, _subtract, (
        ParamSpec("mode", "choice", "empty_reference", choices=SUBTRACT_MODES, label="Method",
                  help="An empty scan is the safest. The average also removes a target in the centre."),
        ParamSpec("step_shift", "int", 1, min=1, max=1000, label="Rotation shift", help="Used by rotational_differential only."),
    ), summary=lambda p: _SUBTRACT_TEXT.get(str(p.get("mode")), "")),
    OpSpec("medium", "Medium", MEDIUM, _medium, (
        ParamSpec("er", "float", 1.0, min=1.0, max=100.0, step=0.5, label="Permittivity ε′",
                  help="Sets the wave speed, which places the echoes in the image."),
    ), summary=lambda p: f"ε′ {float(p['er']):g}"),
    OpSpec("medium_tissue", "Medium", MEDIUM, _medium_tissue, addable=False, help="Set on the Tissue & Physics page.",
           summary=lambda p: str(p.get("tissue", ""))),
    OpSpec("cover_layers", "Cover layers", MEDIUM, _cover_layers, addable=False, help="Set on the Tissue & Physics page.",
           summary=lambda p: ", ".join(f"{n} {float(t) * 1e3:g} mm" for n, t in p["layers"] if float(t) > 0)),
    OpSpec("crop", "Bandwidth", FREQUENCY, _crop, (
        ParamSpec("f_min_ghz", "optional_float", None, min=0.0, unit="GHz", label="From", help="Empty keeps the first frequency."),
        ParamSpec("f_max_ghz", "optional_float", None, min=0.0, unit="GHz", label="To", help="Empty keeps the last frequency."),
    ), s_only=True, summary=_ghz),
    OpSpec("outliers", "Remove spikes", FREQUENCY, _outliers, (
        ParamSpec("z_thresh", "float", 5.0, min=1.0, max=50.0, step=0.5, label="Threshold", help="Lower removes more points."),
    ), s_only=True, help="Replaces single bad frequency points (interference)."),
    OpSpec("resample", "Even frequency steps", FREQUENCY, _resample, s_only=True,
           help="Needed before the time conversion when the steps are uneven."),
    OpSpec("detrend", "Remove linear phase", FREQUENCY, _detrend, s_only=True,
           help="Removes the delay of every channel. Echoes lose their distance, so do not use it before imaging."),
    OpSpec("normalize", "Equalize channels", FREQUENCY, _normalize, s_only=True, help="Gives every channel the same power."),
    OpSpec("ref_plane", "Cable delay", FREQUENCY, _ref_plane, (
        ParamSpec("delay_ps", "float", 0.0, min=-1e5, max=1e5, step=10.0, unit="ps", label="Delay"),
    ), s_only=True, help="Moves the measurement plane.", summary=lambda p: f"{float(p['delay_ps']):g} ps"),
    OpSpec("system_cal", "Calibrate antennas and cables", FREQUENCY, _system_cal, (
        ParamSpec("mode", "choice", "antenna", choices=("antenna", "pair", "common"), label="Correction",
                  help="antenna: a gain and delay per antenna. pair: every pair on its own. common: one for all."),
        ParamSpec("gate_ns", "float", 4.0, min=0.1, max=20.0, step=0.1, unit="ns", label="Antenna ringing",
                  help="How long the antennas ring. Later signals in the empty scan are reflections and are ignored."),
        ParamSpec("noise_db", "float", -25.0, min=-60.0, max=0.0, step=5.0, unit="dB", label="Weakest part used",
                  help="Lower gives sharper pulses and more noise."),
    ), s_only=True, help="Uses the direct signals of the attached empty scan and the antenna positions.", summary=lambda p: str(p["mode"])),
    OpSpec("keep_delays", "Keep possible echoes", FREQUENCY, _keep_delays, (
        ParamSpec("t_start_ns", "optional_float", None, min=-100.0, max=1e4, unit="ns", label="From", help="Empty: found from the scan."),
        ParamSpec("t_stop_ns", "optional_float", None, min=-100.0, max=1e4, unit="ns", label="To", help="Empty: found from the scan."),
    ), s_only=True, help="Removes noise and cable echoes that arrive too early or too late to come from the object.",
        summary=lambda p: "automatic" if p.get("t_start_ns") is None and p.get("t_stop_ns") is None else
        f"{'start' if p.get('t_start_ns') is None else format(float(p['t_start_ns']), 'g')} to {'end' if p.get('t_stop_ns') is None else format(float(p['t_stop_ns']), 'g')} ns"),
    OpSpec("harmonic", "Extend to DC (TDR)", FREQUENCY, _harmonic, s_only=True,
           help="Needed for the low-pass and step modes of To time. Not needed for imaging."),
    OpSpec("window", "Frequency window", FREQUENCY, _window, (replace(_WINDOW, default="hann"), _BETA), s_only=True,
           help="Usually not needed: To time already applies its own window.", summary=lambda p: str(p.get("window", ""))),
    OpSpec("dispersion", "Correct dispersion", FREQUENCY, _dispersion, (
        ParamSpec("max_gain_db", "float", 40.0, min=0.0, max=120.0, step=5.0, unit="dB", label="Loss gain limit",
                  help="Higher recovers deeper echoes and more noise."),
    ), help="Needs a medium from the Tissue & Physics page."),
    OpSpec("to_time", "To time", CONVERT, _to_time, (
        ParamSpec("mode", "choice", AUTO_TIME_SETTINGS["mode"], choices=("bandpass", "lowpass_impulse", "lowpass_step"), label="Mode"),
        replace(_WINDOW, default=AUTO_TIME_SETTINGS["window"]),
        ParamSpec("pad_factor", "int", AUTO_TIME_SETTINGS["pad_factor"], min=1, max=64, label="Zero padding",
                  help="Smoother curves. It does not improve the resolution."),
        _BETA,
        ParamSpec("keep_complex", "bool", AUTO_TIME_SETTINGS["keep_complex"], label="Keep the phase",
                  help="Imaging algorithms need the phase."),
    ), summary=lambda p: f"{p.get('window')}, {p.get('pad_factor')}×"),
    OpSpec("zoom_time", "To time (zoom)", CONVERT, _zoom_time, (
        ParamSpec("t_start_ns", "float", 0.0, min=0.0, max=1e4, step=0.1, unit="ns", label="From"),
        ParamSpec("t_stop_ns", "float", 5.0, min=0.0, max=1e4, step=0.1, unit="ns", label="To"),
        _WINDOW, _BETA,
    ), summary=lambda p: f"{float(p['t_start_ns']):g} to {float(p['t_stop_ns']):g} ns"),
    OpSpec("gate", "Time gate", TIME, _gate, (
        ParamSpec("t_start_ns", "float", 0.5, min=0.0, max=1e4, step=0.1, unit="ns", label="From"),
        ParamSpec("t_stop_ns", "float", 5.0, min=0.0, max=1e4, step=0.1, unit="ns", label="To"),
        ParamSpec("gate_type", "choice", "bandpass", choices=("bandpass", "notch"), label="Type",
                  help="bandpass keeps this part, notch removes it."),
        ParamSpec("shape", "choice", "tukey", choices=("tukey", "hard"), label="Edges"),
    ), help="Keeps only the echoes from the depths you want.",
        summary=lambda p: f"{float(p['t_start_ns']):g} to {float(p['t_stop_ns']):g} ns"),
    OpSpec("svd", "Remove clutter (SVD)", TIME, _svd, (
        ParamSpec("n_components", "int", 1, min=1, max=64, label="Components", help="How many of the strongest shared patterns to remove."),
    ), summary=lambda p: f"{p['n_components']} removed"),
    OpSpec("wavelet", "Wavelet denoise", TIME, _wavelet),
    OpSpec("pulse", "Matched filter", TIME, _pulse),
    OpSpec("envelope", "Envelope", TIME, _envelope, help="Drops the phase. Most imaging algorithms need it, so avoid this before imaging."),
    OpSpec(FIXED, "Step from another page", SETUP, _fixed, addable=False, needs_data=True,
           help="Made on another page and kept as it is. The steps before it cannot be edited while it is there."),
)}

#: Registry transforms that are the same operation as a built-in step, so "Add step" does not list them twice.
_DUPLICATES = frozenset({"tdg", "tdg_deembedding", "svd_clutter", "background_subtraction", "pulse_compression"})


def registry_ops(registry: Mapping[str, RegisteredAlgorithm]) -> dict[str, OpSpec]:
    """Every registered transform that needs no measured standards, as a recipe operation."""
    out: dict[str, OpSpec] = {}
    for aid, entry in registry.items():
        if entry.kind != "transform" or entry.manifest.requires_calibration_standards:
            continue
        time_lane = entry.manifest.requires_domain == "time"

        def _run(ds: MWIDataset, _aid: str = aid, **params: Any) -> MWIDataset:
            return run_entry(dict(registry), _aid, ds, None, params)

        out[ALGO_PREFIX + aid] = OpSpec(
            ALGO_PREFIX + aid, entry.manifest.name, TIME if time_lane else FREQUENCY, _run,
            tuple(entry.params), addable=aid not in _DUPLICATES,
        )
    return out


def step_title(step: Step, ops: Mapping[str, OpSpec] = OPS) -> str:
    if step.title:
        return step.title
    spec = ops.get(step.op)
    return spec.title if spec is not None else step.op.removeprefix(ALGO_PREFIX)


def step_summary(step: Step, ops: Mapping[str, OpSpec] = OPS) -> str:
    spec = ops.get(step.op)
    if spec is None or spec.summary is None:
        return ""
    try:
        return spec.summary({**spec.defaults(), **step.params})
    except (KeyError, TypeError, ValueError):
        return ""


# ---------------------------------------------------------------------- the recipe stored with the data
def get_recipe(ds: Optional[MWIDataset]) -> list[Step]:
    if ds is None:
        return []
    return [Step.from_dict(d) for d in (ds.metadata or {}).get(RECIPE_KEY) or []]


def set_recipe(ds: MWIDataset, steps: Sequence[Step]) -> None:
    """Store `steps` with `ds`. The metadata dict is replaced: `dataclasses.replace` copies may share it."""
    ds.metadata = {**(ds.metadata or {}), RECIPE_KEY: [s.to_dict() for s in steps]}


def clear_recipe(ds: MWIDataset) -> None:
    if RECIPE_KEY in (ds.metadata or {}):
        ds.metadata = {k: v for k, v in ds.metadata.items() if k != RECIPE_KEY}


def fixed_step(before: Optional[MWIDataset], after: MWIDataset) -> Step:
    """A step the recipe cannot repeat, named after what it added to the processing history."""
    old = list(before.processing_history) if before is not None else []
    new = list(after.processing_history)
    added = new[len(old):] if new[: len(old)] == old else new[-1:]
    return Step(FIXED, title=", ".join(dict.fromkeys(friendly_step(h) for h in added)) or OPS[FIXED].title)


def first_unlocked(steps: Sequence[Step]) -> int:
    """Index of the first step that may be edited: everything before the last fixed step is locked."""
    return max((i for i, s in enumerate(steps) if s.op == FIXED and s.enabled), default=0)


def insert_position(steps: Sequence[Step], op: str, ops: Mapping[str, OpSpec]) -> int:
    """Where a new step belongs: behind the steps that normally come before it."""
    rank = ops[op].rank
    lowest = max((i + 1 for i, s in enumerate(steps) if s.op == FIXED and s.enabled), default=0)
    ranks = [ops[s.op].rank if s.op in ops and s.op != FIXED else -1 for s in steps]
    return max([lowest, *(i + 1 for i, r in enumerate(ranks) if r <= rank)])


def order_notes(steps: Sequence[Step], ops: Mapping[str, OpSpec]) -> dict[int, str]:
    """Steps that run but change nothing in a time-domain image, because of their place in the list."""
    active = [(i, ops[s.op]) for i, s in enumerate(steps) if s.enabled and s.op in ops]
    converts = [i for i, o in active if o.rank == CONVERT]
    return {
        i: "Has no effect on the time signals here. Move it above To time."
        for i, o in active
        if o.s_only and any(c < i for c in converts) and not any(c > i for c in converts)
    }


# ---------------------------------------------------------------------- running
class RecipeRunner:
    """Replays recipes and remembers the last intermediate datasets. Use one per app; safe to call from a worker."""

    def __init__(
        self, registry: Mapping[str, RegisteredAlgorithm], max_cached: int = 12, max_bytes: int = 48 * 2**20
    ) -> None:
        self.ops: dict[str, OpSpec] = {**OPS, **registry_ops(registry)}
        self._cache: OrderedDict[tuple[str, ...], MWIDataset] = OrderedDict()
        self._max = max_cached
        self._max_bytes = max_bytes  # a large scan needs tens of megabytes per step
        self._lock = threading.Lock()  # an edit and a signal preview may run at the same time
        self.last_run: list[int] = []  # indices that really ran in the last call, for the status line and tests

    def apply(self, ds: MWIDataset, step: Step, data: Optional[StepData] = None) -> MWIDataset:
        """Run one step on `ds`, which is not changed."""
        spec = self.ops.get(step.op)
        if spec is None:
            raise ValueError(f"This version does not know the step '{step.op}'.")
        params = {**spec.defaults(), **step.params}
        for p in spec.params:
            params[p.name] = p.validate(params[p.name])
        if spec.needs_data:
            stored = (data or {}).get(step.uid)
            if stored is None:
                raise ValueError("The data of this step was not kept. Remove it and add it again.")
            params["data"] = stored
        return spec.run(ds, **params)

    def run(self, raw: MWIDataset, steps: Sequence[Step], data: Optional[StepData] = None,
            task_context: Any = None) -> MWIDataset:
        """The dataset after all enabled steps, with the recipe stored in it. Raises RecipeStepError."""
        with self._lock:
            return self._run(raw, steps, data, task_context)

    def _cached_bytes(self) -> int:
        return sum(v.nbytes for ds in self._cache.values() for v in vars(ds).values() if isinstance(v, np.ndarray))

    def _run(self, raw: MWIDataset, steps: Sequence[Step], data: Optional[StepData], task_context: Any) -> MWIDataset:
        key: tuple[str, ...] = (dataset_fingerprint(raw),)
        ds = raw.copy()
        clear_recipe(ds)
        self.last_run = []
        for i, step in enumerate(steps):
            if not step.enabled:
                continue
            if task_context is not None:
                task_context.check_cancelled()
                task_context.progress(int(100 * i / max(len(steps), 1)), step_title(step, self.ops))
            key = (*key, step.signature())
            hit = self._cache.get(key)
            if hit is not None:
                self._cache.move_to_end(key)
                ds = hit
                continue
            try:
                ds = self.apply(ds, step, data)
            except Exception as exc:  # noqa: BLE001 - the caller shows it on the step
                raise RecipeStepError(i, step, str(exc) or type(exc).__name__) from exc
            self.last_run.append(i)
            self._cache[key] = ds
            while len(self._cache) > self._max or (len(self._cache) > 1 and self._cached_bytes() > self._max_bytes):
                self._cache.popitem(last=False)
        out = ds.copy()
        set_recipe(out, steps)
        return out
