"""Core typed data containers for mwi_lab.

Dimension conventions (enforced strictly; arrays are never silently transposed):
- S: [n_tx, n_rx, n_freq] complex128
- frequencies: [n_freq] float64 (Hz, ascending)
- time_signals: [n_channels, n_time] complex128 or float64
- time: [n_time] float64 (seconds, ascending)
- antenna_positions: [n_antennas, 3] float64 (x, y, z in meters)
- tx_rx_pairs: [n_channels, 2] int64 mapping measurement channel k -> (tx_idx, rx_idx)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal, Optional
import copy
import numpy as np

from mwi_lab import C0

TimeSignalKind = Literal["rf_real", "complex_analytic", "envelope", "none"]
MeasurementMode = Literal["monostatic", "bistatic", "multistatic", "single_port", "unknown"]
ProvenanceTag = Literal["measured", "simulated", "reconstructed", "derived"]


@dataclass
class MWIDataset:
    """Universal typed container for microwave imaging & sensing measurements."""

    name: str = "untitled_dataset"
    S: Optional[np.ndarray] = None  # [n_tx, n_rx, n_freq] complex128
    frequencies: Optional[np.ndarray] = None  # [n_freq] float64 (Hz)
    time_signals: Optional[np.ndarray] = None  # [n_channels, n_time]
    time: Optional[np.ndarray] = None  # [n_time] float64 (s)
    time_signal_kind: TimeSignalKind = "none"
    antenna_positions: Optional[np.ndarray] = None  # [n_antennas, 3] (m)
    tx_rx_pairs: Optional[np.ndarray] = None  # [n_channels, 2] int64
    active_channel_indices: Optional[np.ndarray] = None  # [n_active] int64
    measurement_mode: MeasurementMode = "unknown"
    propagation_velocity: float = C0  # m/s in background medium
    permittivity_bg: float = 1.0  # relative real permittivity of background
    conductivity_bg: float = 0.0  # S/m of background
    time_harmonic_convention: Literal["exp(+jwt)", "exp(-jwt)"] = "exp(+jwt)"
    reference_S: Optional[np.ndarray] = None
    reference_time_signals: Optional[np.ndarray] = None
    calibration_status: str = "uncalibrated"
    calibration_info: dict[str, Any] = field(default_factory=dict)
    phantom_geometry: Optional[dict[str, Any]] = None
    ground_truth: Optional[dict[str, Any]] = None
    provenance: ProvenanceTag = "measured"
    processing_history: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.S is not None:
            self.S = np.asarray(self.S, dtype=np.complex128)
        if self.frequencies is not None:
            self.frequencies = np.asarray(self.frequencies, dtype=np.float64)
        if self.time_signals is not None:
            arr = np.asarray(self.time_signals)
            if np.iscomplexobj(arr):
                self.time_signals = arr.astype(np.complex128, copy=False)
                if self.time_signal_kind == "none":
                    self.time_signal_kind = "complex_analytic"
            else:
                self.time_signals = arr.astype(np.float64, copy=False)
                if self.time_signal_kind == "none":
                    self.time_signal_kind = "rf_real"
        if self.time is not None:
            self.time = np.asarray(self.time, dtype=np.float64)
        if self.antenna_positions is not None:
            pos = np.asarray(self.antenna_positions, dtype=np.float64)
            if pos.ndim == 2 and pos.shape[1] == 2:
                # Pad z=0 explicitly if user supplied 2D coordinates (x, y)
                pos = np.column_stack([pos, np.zeros(pos.shape[0], dtype=np.float64)])
            self.antenna_positions = pos
        if self.tx_rx_pairs is not None:
            self.tx_rx_pairs = np.asarray(self.tx_rx_pairs, dtype=np.int64)
        if self.active_channel_indices is not None:
            self.active_channel_indices = np.asarray(self.active_channel_indices, dtype=np.int64)
        validate_dataset_shapes(self)

    @property
    def n_freq(self) -> int:
        if self.frequencies is not None:
            return int(self.frequencies.size)
        if self.S is not None:
            return int(self.S.shape[2])
        return 0

    @property
    def n_tx(self) -> int:
        return int(self.S.shape[0]) if self.S is not None else 0

    @property
    def n_rx(self) -> int:
        return int(self.S.shape[1]) if self.S is not None else 0

    @property
    def n_antennas(self) -> int:
        return int(self.antenna_positions.shape[0]) if self.antenna_positions is not None else 0

    @property
    def n_channels(self) -> int:
        if self.tx_rx_pairs is not None:
            return int(self.tx_rx_pairs.shape[0])
        if self.time_signals is not None:
            return int(self.time_signals.shape[0])
        if self.S is not None:
            return int(self.S.shape[0] * self.S.shape[1])
        return 0

    @property
    def is_multistatic(self) -> bool:
        if self.S is None or self.S.shape[0] <= 1 or self.S.shape[1] <= 1:
            return False
        if self.measurement_mode == "monostatic":
            return False
        if self.tx_rx_pairs is not None:
            return bool(np.any(self.tx_rx_pairs[:, 0] != self.tx_rx_pairs[:, 1]))
        off_diag = self.S.copy()
        idx = np.arange(min(self.S.shape[0], self.S.shape[1]))
        off_diag[idx, idx, :] = 0.0
        return bool(np.any(np.abs(off_diag) > 0.0))

    @property
    def has_phase(self) -> bool:
        if self.time_signals is not None:
            return self.time_signal_kind in ("rf_real", "complex_analytic")
        if self.S is not None and np.iscomplexobj(self.S):
            return True
        return False

    def copy(self) -> "MWIDataset":
        """Deep copy preserving provenance and arrays."""
        return copy.deepcopy(self)

    def get_channel_S(self) -> Optional[np.ndarray]:
        """Return frequency-domain signals flattened by tx_rx_pairs -> [n_channels, n_freq]."""
        if self.S is None:
            return None
        if self.tx_rx_pairs is not None:
            tx = self.tx_rx_pairs[:, 0]
            rx = self.tx_rx_pairs[:, 1]
            return self.S[tx, rx, :]
        # Default row-major channel mapping if tx_rx_pairs not specified
        return self.S.reshape(-1, self.S.shape[2])

    def get_tx_rx_positions(self) -> tuple[np.ndarray, np.ndarray]:
        """Return (tx_pos [n_channels, 3], rx_pos [n_channels, 3]) in meters."""
        if self.antenna_positions is None:
            raise ValueError("Dataset has no antenna_positions defined.")
        if self.tx_rx_pairs is not None:
            tx_pos = self.antenna_positions[self.tx_rx_pairs[:, 0]]
            rx_pos = self.antenna_positions[self.tx_rx_pairs[:, 1]]
            return tx_pos, rx_pos
        if self.measurement_mode == "monostatic" or self.n_channels == self.n_antennas:
            return self.antenna_positions, self.antenna_positions
        raise ValueError(
            "tx_rx_pairs is required when n_channels != n_antennas for non-monostatic measurements."
        )

    def subset_channels(self, channel_indices: np.ndarray | list[int]) -> "MWIDataset":
        """Return a new MWIDataset restricted to the given measurement channel indices.

        Consistently updates time_signals, tx_rx_pairs, reference_time_signals, and metadata.
        Note: for S [n_tx, n_rx, n_freq], if the dataset is monostatic (diagonal or n_tx==n_channels),
        S and antenna_positions are also sliced consistently when unambiguous; otherwise
        tx_rx_pairs selects the exact active channels while preserving antenna indexing.
        """
        idx = np.asarray(channel_indices, dtype=np.int64)
        if idx.ndim != 1 or idx.size == 0:
            raise ValueError("channel_indices must be a non-empty 1D integer array.")
        total = self.n_channels
        if np.any(idx < 0) or np.any(idx >= total):
            raise IndexError(f"channel_indices out of bounds for {total} channels.")

        ds = self.copy()
        if ds.time_signals is not None:
            ds.time_signals = ds.time_signals[idx, :]
        if ds.reference_time_signals is not None:
            ds.reference_time_signals = ds.reference_time_signals[idx, :]

        if ds.tx_rx_pairs is not None:
            ds.tx_rx_pairs = ds.tx_rx_pairs[idx, :]
        elif ds.S is not None:
            # Build explicit tx_rx_pairs before slicing
            n_tx, n_rx = ds.S.shape[:2]
            pairs = np.array([(i, j) for i in range(n_tx) for j in range(n_rx)], dtype=np.int64)
            ds.tx_rx_pairs = pairs[idx, :]

        # If strictly monostatic (n_tx == n_rx == n_antennas or 1-to-1 channel-to-antenna),
        # keep tx_rx_pairs mapping into full antenna_positions so coordinates stay exact.
        ds.active_channel_indices = idx
        ds.provenance = "derived"
        ds.processing_history.append(f"subset_channels(count={idx.size})")
        validate_dataset_shapes(ds)
        return ds


def select_channel_indices(
    n_channels: int,
    strategy: Literal["all", "first_n", "uniform", "random", "manual"] = "all",
    count: Optional[int] = None,
    manual_indices: Optional[list[int]] = None,
    seed: int = 42,
) -> np.ndarray:
    """Compute reproducible channel subset indices according to a named strategy."""
    if n_channels <= 0:
        raise ValueError("n_channels must be positive.")
    if strategy == "all":
        return np.arange(n_channels, dtype=np.int64)
    if strategy == "manual":
        if not manual_indices:
            raise ValueError("manual_indices must be provided for 'manual' strategy.")
        return np.asarray(manual_indices, dtype=np.int64)

    if count is None or count <= 0 or count > n_channels:
        raise ValueError(f"count must be in [1, {n_channels}], got {count}.")

    if strategy == "first_n":
        return np.arange(count, dtype=np.int64)
    if strategy == "uniform":
        idx = np.linspace(0, n_channels - 1, count, endpoint=False if count < n_channels else True)
        # Ensure exact unique integer spacing around aperture
        idx = np.round(np.arange(count) * (n_channels / count)).astype(np.int64)
        idx = np.clip(idx, 0, n_channels - 1)
        if np.unique(idx).size < count:
            idx = np.unique(np.linspace(0, n_channels - 1, count, dtype=np.int64))
        return idx
    if strategy == "random":
        rng = np.random.default_rng(seed)
        return np.sort(rng.choice(n_channels, size=count, replace=False).astype(np.int64))
    raise ValueError(f"Unknown channel selection strategy: {strategy}")


def validate_dataset_shapes(ds: MWIDataset) -> None:
    """Strictly validate array dimensionalities and cross-field consistency."""
    if ds.S is not None:
        if ds.S.ndim != 3:
            raise ValueError(f"S must be 3D [n_tx, n_rx, n_freq], got shape {ds.S.shape}.")
        if ds.frequencies is not None and ds.frequencies.shape != (ds.S.shape[2],):
            raise ValueError(
                f"frequencies shape {ds.frequencies.shape} does not match S n_freq={ds.S.shape[2]}."
            )
    if ds.frequencies is not None and ds.frequencies.ndim != 1:
        raise ValueError(f"frequencies must be 1D [n_freq], got shape {ds.frequencies.shape}.")
    if ds.time_signals is not None:
        if ds.time_signals.ndim != 2:
            raise ValueError(
                f"time_signals must be 2D [n_channels, n_time], got shape {ds.time_signals.shape}."
            )
        if ds.time is not None and ds.time.shape != (ds.time_signals.shape[1],):
            raise ValueError(
                f"time shape {ds.time.shape} does not match time_signals n_time={ds.time_signals.shape[1]}."
            )
    if ds.time is not None and ds.time.ndim != 1:
        raise ValueError(f"time must be 1D [n_time], got shape {ds.time.shape}.")
    if ds.antenna_positions is not None:
        if ds.antenna_positions.ndim != 2 or ds.antenna_positions.shape[1] != 3:
            raise ValueError(
                f"antenna_positions must have shape [n_antennas, 3], got {ds.antenna_positions.shape}."
            )
    if ds.tx_rx_pairs is not None:
        if ds.tx_rx_pairs.ndim != 2 or ds.tx_rx_pairs.shape[1] != 2:
            raise ValueError(
                f"tx_rx_pairs must have shape [n_channels, 2], got {ds.tx_rx_pairs.shape}."
            )
        if ds.antenna_positions is not None:
            n_ant = ds.antenna_positions.shape[0]
            if np.any(ds.tx_rx_pairs < 0) or np.any(ds.tx_rx_pairs >= n_ant):
                raise ValueError(
                    f"tx_rx_pairs indices out of bounds for {n_ant} antenna_positions."
                )
        if ds.time_signals is not None and ds.tx_rx_pairs.shape[0] != ds.time_signals.shape[0]:
            raise ValueError(
                f"tx_rx_pairs rows ({ds.tx_rx_pairs.shape[0]}) != time_signals channels ({ds.time_signals.shape[0]})."
            )


@dataclass
class ReconstructionResult:
    """Unified container returned by every imaging/reconstruction algorithm."""

    algorithm_id: str
    algorithm_name: str
    image_shape: tuple[int, ...]
    grid_x: np.ndarray
    grid_y: np.ndarray
    grid_z: Optional[np.ndarray] = None
    complex_image: Optional[np.ndarray] = None
    magnitude: Optional[np.ndarray] = None
    intensity: Optional[np.ndarray] = None
    normalized_image: Optional[np.ndarray] = None
    log_image_db: Optional[np.ndarray] = None
    permittivity_map: Optional[np.ndarray] = None
    conductivity_map: Optional[np.ndarray] = None
    target_localization: Optional[dict[str, Any]] = None
    runtime_s: float = 0.0
    peak_memory_mb: float = 0.0
    config: dict[str, Any] = field(default_factory=dict)
    convergence_history: list[float] = field(default_factory=list)
    processing_history: list[str] = field(default_factory=list)
    provenance: ProvenanceTag = "reconstructed"
    warnings: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)

    def finalize_representations(self, db_floor: float = -40.0) -> None:
        """Populate magnitude, intensity, normalized [0,1], and log-compressed dB views."""
        if self.intensity is None:
            if self.complex_image is not None:
                self.magnitude = np.abs(self.complex_image)
                self.intensity = self.magnitude ** 2
            elif self.magnitude is not None:
                self.intensity = self.magnitude ** 2
            elif self.permittivity_map is not None:
                self.magnitude = np.abs(self.permittivity_map)
                self.intensity = self.magnitude.copy()

        if self.intensity is not None:
            if self.magnitude is None:
                self.magnitude = np.sqrt(np.maximum(self.intensity, 0.0))
            max_val = float(np.nanmax(self.intensity)) if self.intensity.size > 0 else 0.0
            if max_val > 0.0:
                self.normalized_image = self.intensity / max_val
                # Consistent amplitude-equivalent 20*log10 on magnitude or 10*log10 on intensity
                eps = 10.0 ** (db_floor / 10.0)
                self.log_image_db = np.clip(
                    10.0 * np.log10(np.maximum(self.normalized_image, eps)),
                    db_floor,
                    0.0,
                )
            else:
                self.normalized_image = np.zeros_like(self.intensity, dtype=np.float64)
                self.log_image_db = np.full_like(self.intensity, db_floor, dtype=np.float64)
