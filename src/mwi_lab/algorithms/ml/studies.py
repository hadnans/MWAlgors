"""Machine-learning studies whose numbers can be trusted on small microwave data sets.

- `check_channels`: which channels behave unlike their neighbours, and in what way (no labels needed)
- `group_channels`: natural groups of channels, or a plain "there are none"
- `cross_validate`: score of a classifier on groups it never saw, against guessing and against shuffled labels
- `detectability_study`: how often a target could be found with this antenna layout, from simulated scans
- `scan_features` / `load_scan_table`: turn the user's own labelled scans into a feature table

The rule throughout: scans of one phantom (session, subject) belong to one group, and a group is never split
between training and testing. Otherwise the score only shows that the model recognises the phantom.
"""

from __future__ import annotations

import inspect
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.ndimage import uniform_filter1d
from scipy.stats import norm
from sklearn.cluster import KMeans
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, confusion_matrix, roc_auc_score, silhouette_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from mwi_lab import HAS_XGBOOST
from mwi_lab.core.dataset import MWIDataset

Progress = Callable[[float], None]

# name, unit, smallest difference that matters (keeps noise-free data from being flagged)
FEATURES: tuple[tuple[str, str, float], ...] = (
    ("Level", "dB", 0.5),
    ("Tilt", "dB/GHz", 0.3),
    ("Roughness", "dB", 0.3),
    ("Delay", "ns", 0.05),
    ("Delay spread", "ns", 0.05),
    ("Range of levels", "dB", 1.0),
)
FEATURE_NAMES = tuple(name for name, _u, _s in FEATURES)


# ---------------------------------------------------------------- features
def _spectra(ds: MWIDataset) -> tuple[np.ndarray, np.ndarray]:
    """Channel spectra [C, F] and frequencies in Hz, from S-parameters or from time signals."""
    s = ds.get_channel_S()
    if s is not None and ds.frequencies is not None:
        return s, ds.frequencies
    if ds.time_signals is None or ds.time is None or ds.time.size < 8:
        raise ValueError("This needs S-parameters or time signals.")
    x = ds.time_signals
    spec = np.fft.fft(x, axis=1)
    f = np.fft.fftfreq(ds.time.size, float(np.median(np.diff(ds.time))))
    power = np.nanmean(np.abs(spec) ** 2, axis=0)
    keep = (f > 0) & (power > 1e-3 * np.nanmax(power))
    if np.count_nonzero(keep) < 8:
        raise ValueError("The time signals hold too little bandwidth for channel features.")
    return spec[:, keep], f[keep]


def spectrum_features(s: np.ndarray, f_hz: np.ndarray) -> np.ndarray:
    """Physical descriptors of each spectrum, [C, len(FEATURES)]; NaN for a dead or broken channel."""
    s = np.atleast_2d(np.asarray(s, dtype=np.complex128))
    out = np.full((s.shape[0], len(FEATURES)), np.nan)
    good = np.all(np.isfinite(s), axis=1) & (np.max(np.abs(np.nan_to_num(s)), axis=1) > 0)
    if not good.any():
        return out
    x = s[good]
    f = np.asarray(f_hz, dtype=np.float64)
    ghz = f / 1e9
    y = 20.0 * np.log10(np.maximum(np.abs(x), 1e-9 * np.max(np.abs(x), axis=1, keepdims=True)))
    centred = ghz - ghz.mean()
    tilt = y @ centred / np.sum(centred**2)
    smooth = uniform_filter1d(y, size=max(3, f.size // 12), axis=1, mode="nearest")
    level = 10.0 * np.log10(np.mean(np.abs(x) ** 2, axis=1))
    # Delay from the energy-weighted phase steps; spread from how much those steps disagree.
    turn = x[:, 1:] * np.conj(x[:, :-1])
    weight = np.abs(turn)
    total = np.sum(weight, axis=1)
    step = float(np.median(np.diff(f)))
    vector = np.sum(turn, axis=1) / np.maximum(total, 1e-300)
    delay = -np.angle(vector) / (2 * np.pi * step) * 1e9
    spread = np.sqrt(np.maximum(-2.0 * np.log(np.clip(np.abs(vector), 1e-12, 1.0)), 0.0)) / (2 * np.pi * step) * 1e9
    ranges = np.percentile(y, 95, axis=1) - np.percentile(y, 5, axis=1)
    out[good] = np.column_stack([level, tilt, np.std(y - smooth, axis=1), delay, spread, ranges])
    return out


def _channel_names(ds: MWIDataset, n: int) -> list[str]:
    if ds.tx_rx_pairs is not None and len(ds.tx_rx_pairs) == n:
        return [f"T{t + 1}→R{r + 1}" for t, r in ds.tx_rx_pairs]
    return [f"Ch {i + 1}" for i in range(n)]


def _path_lengths(ds: MWIDataset, n: int) -> np.ndarray | None:
    """Tx-Rx distance of each channel, or None when unknown."""
    try:
        tx, rx = ds.get_tx_rx_positions()
    except ValueError:
        return None
    return np.linalg.norm(tx - rx, axis=1) if len(tx) == n else None


# ---------------------------------------------------------------- channel check
@dataclass
class ChannelCheck:
    names: list[str]
    features: np.ndarray  # [C, K]
    score: np.ndarray  # largest robust z-score of each channel; inf for a dead channel
    reason: list[str]  # which feature stands out, in words
    limit: float
    compared_with: str

    @property
    def flagged(self) -> np.ndarray:
        return np.flatnonzero(self.score > self.limit)


def check_channels(ds: MWIDataset) -> ChannelCheck:
    """Compare each channel with those of similar Tx-Rx distance; flag it only if it clearly stands apart.

    Nothing is flagged by quota: healthy data gives an empty list. The limit is the z-score that chance would
    pass once in 100 data sets of this size, and at least 5.
    """
    s, f = _spectra(ds)
    x = spectrum_features(s, f)
    n = x.shape[0]
    alive = np.all(np.isfinite(x), axis=1)
    if np.count_nonzero(alive) < 6:
        raise ValueError("At least 6 working channels are needed to say which one is unusual.")
    dist = _path_lengths(ds, n)
    varied = dist is not None and np.ptp(dist) > 0.05 * max(float(np.max(dist)), 1e-12)
    residual = np.full_like(x, np.nan)
    k = min(max(8, n // 6), np.count_nonzero(alive) - 1)
    for i in np.flatnonzero(alive):
        others = np.flatnonzero(alive & (np.arange(n) != i))
        if varied:
            gap = np.abs(dist[others] - dist[i])
            others = others[gap <= np.sort(gap)[k - 1] + 1e-9]
        residual[i] = x[i] - np.median(x[others], axis=0)
    floor = np.array([s for _n, _u, s in FEATURES])
    spread = 1.4826 * np.nanmedian(np.abs(residual[alive]), axis=0)
    # With few channels the spread itself is uncertain, which the 5 sigma minimum covers.
    z = residual / np.maximum(spread, floor)
    limit = max(5.0, float(norm.isf(0.01 / (2 * z.size))))
    score = np.where(alive, np.nanmax(np.abs(np.nan_to_num(z)), axis=1), np.inf)
    reason = []
    for i in range(n):
        if not alive[i]:
            reason.append("no signal or invalid values")
            continue
        j = int(np.argmax(np.abs(z[i])))
        name, unit, _ = FEATURES[j]
        reason.append(f"{name.lower()} {residual[i, j]:+.1f} {unit}")
    return ChannelCheck(_channel_names(ds, n), x, score, reason, limit,
                        "channels of similar Tx-Rx distance" if varied else "all other channels")


# ---------------------------------------------------------------- grouping
@dataclass
class ChannelGroups:
    names: list[str]
    labels: np.ndarray  # -1 for a dead channel; all 0 if there are no clear groups
    map2d: np.ndarray  # [C, 2] principal components, for display
    explained: tuple[float, float]
    silhouettes: dict[int, float]  # by number of groups tried
    chance: float  # best silhouette that structureless data of this shape reaches
    clear: bool
    describe: list[str] = field(default_factory=list)


def _best_split(z: np.ndarray, seed: int) -> tuple[dict[int, float], dict[int, np.ndarray]]:
    scores, labels = {}, {}
    for k in range(2, min(6, z.shape[0] - 1) + 1):
        lab = KMeans(n_clusters=k, n_init=4, random_state=seed).fit_predict(z)
        if np.unique(lab).size > 1:
            scores[k], labels[k] = float(silhouette_score(z, lab)), lab
    return scores, labels


def group_channels(ds: MWIDataset, seed: int = 0, n_reference: int = 12) -> ChannelGroups:
    """Number of groups chosen by silhouette, and accepted only if structureless data does not reach it too."""
    s, f = _spectra(ds)
    x = spectrum_features(s, f)
    alive = np.all(np.isfinite(x), axis=1)
    if np.count_nonzero(alive) < 6:
        raise ValueError("At least 6 working channels are needed to look for groups.")
    scale = np.maximum(np.std(x[alive], axis=0), [s for _n, _u, s in FEATURES])
    z = (x[alive] - x[alive].mean(axis=0)) / scale
    scores, labels = _best_split(z, seed)
    rng = np.random.default_rng(seed)
    cov = np.cov(z.T) + 1e-9 * np.eye(z.shape[1])
    chance = max(
        max(_best_split(rng.multivariate_normal(np.zeros(z.shape[1]), cov, size=z.shape[0]), seed)[0].values(), default=0.0)
        for _ in range(n_reference)
    )
    best = max(scores, key=lambda k: scores[k]) if scores else 1
    clear = bool(scores) and scores[best] > max(chance, 0.4)
    full = np.full(x.shape[0], -1)
    full[alive] = labels[best] if clear else 0
    u, sv, _ = np.linalg.svd(z, full_matrices=False)
    share = sv**2 / max(float(np.sum(sv**2)), 1e-300)
    map2d = np.full((x.shape[0], 2), np.nan)
    map2d[alive] = u[:, :2] * sv[:2]
    names = _channel_names(ds, x.shape[0])
    describe = []
    if clear:
        for g in range(best):
            mine = full == g
            gap = (x[mine].mean(axis=0) - x[(full >= 0) & ~mine].mean(axis=0)) / scale
            j = int(np.argmax(np.abs(gap)))
            name, unit, _ = FEATURES[j]
            diff = gap[j] * scale[j]
            describe.append(f"Group {g + 1}: {np.count_nonzero(mine)} channels, {name.lower()} {diff:+.1f} {unit} compared with the rest")
    return ChannelGroups(names, full, map2d, (float(share[0]), float(share[1])), scores, chance, clear, describe)


# ---------------------------------------------------------------- classification
MODELS: dict[str, str] = {
    "logistic": "Logistic regression (best start for few scans)",
    "svm": "Support vector machine",
    "random_forest": "Random forest",
    **({"xgboost": "XGBoost"} if HAS_XGBOOST else {}),
}


# scikit-learn 1.10 renamed the regularisation strength (alpha = 1 / C).
_RIDGE = {"alpha": 1.0 / 0.3} if "alpha" in inspect.signature(LogisticRegression).parameters else {"C": 0.3}


def _make_model(kind: str, seed: int) -> Any:
    if kind == "logistic":
        return make_pipeline(StandardScaler(), LogisticRegression(**_RIDGE, class_weight="balanced", max_iter=1000))
    if kind == "svm":
        return make_pipeline(StandardScaler(), SVC(class_weight="balanced"))
    if kind == "random_forest":
        return RandomForestClassifier(n_estimators=100, class_weight="balanced", random_state=seed)
    if kind == "xgboost":
        if not HAS_XGBOOST:
            raise ImportError("Optional dependency 'xgboost' is not installed.")
        import xgboost as xgb

        return xgb.XGBClassifier(random_state=seed, eval_metric="logloss")
    raise ValueError(f"Unknown model: {kind}")


@dataclass
class CrossValidation:
    model: str
    classes: list[str]
    n_scans: int
    n_groups: int
    n_folds: int
    balanced_accuracy: float
    interval: tuple[float, float]  # 95 %, by resampling groups
    auc: float | None  # two classes only
    chance: float  # balanced accuracy of guessing
    p_value: float  # share of shuffled labellings that score as well
    confusion: np.ndarray
    predicted: np.ndarray
    warnings: list[str] = field(default_factory=list)

    @property
    def verdict(self) -> tuple[str, str]:
        """(good | note | warn, sentence)"""
        if self.p_value > 0.05:
            return "warn", f"Not shown to be better than luck: shuffled labels score as well in {100 * self.p_value:.0f}% of trials (5% or less is the usual bar)."
        if self.interval[0] <= self.chance:
            return "note", "Better than chance on average, but the uncertainty still includes guessing. More phantoms are needed."
        return "good", f"Clearly better than guessing ({100 * self.chance:.0f}%) on phantoms the model never saw."


def _out_of_fold(x: np.ndarray, y: np.ndarray, groups: np.ndarray, folds: int, kind: str, seed: int) -> tuple[np.ndarray, float | None]:
    pred = np.zeros(y.size, dtype=int)
    aucs, sizes = [], []
    n_classes = int(y.max()) + 1
    for train, test in StratifiedGroupKFold(folds, shuffle=True, random_state=seed).split(x, y, groups):
        if np.unique(y[train]).size < 2:
            pred[test] = y[train][0]
            continue
        model = _make_model(kind, seed)
        model.fit(x[train], y[train])  # the scaler is inside, so it never sees the test fold
        pred[test] = model.predict(x[test])
        if n_classes == 2 and np.unique(y[test]).size == 2:
            score = model.decision_function(x[test]) if hasattr(model, "decision_function") else model.predict_proba(x[test])[:, 1]
            aucs.append(roc_auc_score(y[test], score))
            sizes.append(test.size)
    return pred, float(np.average(aucs, weights=sizes)) if aucs else None


def cross_validate(
    x: np.ndarray, y: Any, groups: Any, model: str = "logistic", n_permutations: int = 100, seed: int = 0,
    progress: Progress | None = None,
) -> CrossValidation:
    """Grouped, stratified cross-validation with a confidence interval and a label-shuffling test."""
    x = np.asarray(x, dtype=np.float64)
    names, y = np.unique(np.asarray(y).astype(str), return_inverse=True)
    groups = np.unique(np.asarray(groups).astype(str), return_inverse=True)[1]
    if not x.shape[0] == y.size == groups.size:
        raise ValueError("Every scan needs features, a label and a group.")
    if names.size < 2:
        raise ValueError("At least two different labels are needed.")
    per_class = [np.unique(groups[y == c]).size for c in range(names.size)]
    if min(per_class) < 2:
        lone = names[int(np.argmin(per_class))]
        raise ValueError(
            f"Label '{lone}' has scans from only one group. Without a second one there is nothing unseen to test on "
            "(testing on the same phantom would be leakage)."
        )
    folds = min(5, min(per_class))
    pred, auc = _out_of_fold(x, y, groups, folds, model, seed)
    acc = float(balanced_accuracy_score(y, pred))

    rng = np.random.default_rng(seed)
    ids = np.unique(groups)
    boot = []
    for _ in range(400):
        pick = np.concatenate([np.flatnonzero(groups == g) for g in rng.choice(ids, ids.size)])
        if np.unique(y[pick]).size == names.size:
            boot.append(np.mean([np.mean(pred[pick][y[pick] == c] == c) for c in range(names.size)]))
    low, high = np.percentile(boot, [2.5, 97.5]) if boot else (0.0, 1.0)

    # Labels are shuffled the way they could have fallen: between groups if each group has one label, else inside groups.
    one_label = all(np.unique(y[groups == g]).size == 1 for g in ids)
    hits = 0
    for i in range(n_permutations):
        shuffled = y.copy()
        if one_label:
            of_group = rng.permutation([y[groups == g][0] for g in ids])
            shuffled = np.asarray(of_group)[groups]
        else:
            for g in ids:
                mine = np.flatnonzero(groups == g)
                shuffled[mine] = rng.permutation(y[mine])
        hits += balanced_accuracy_score(shuffled, _out_of_fold(x, shuffled, groups, folds, model, seed)[0]) >= acc - 1e-12
        if progress is not None:
            progress((i + 1) / n_permutations)

    warnings = []
    if min(per_class) < 5:
        warnings.append(f"Only {min(per_class)} groups for the smallest class. Treat the score as a first hint; aim for 10 or more phantoms per class.")
    if ids.size == y.size:
        warnings.append("Every scan counts as a different phantom. If some show the same one, give them the same phantom name, "
                        "or the score comes out too good.")
    if x.shape[1] > y.size:
        warnings.append("There are more features than scans, so the model can fit noise.")
    return CrossValidation(
        model, [str(n) for n in names], y.size, ids.size, folds, acc, (float(low), float(high)), auc, 1.0 / names.size,
        (1 + hits) / (1 + n_permutations), confusion_matrix(y, pred, labels=np.arange(names.size)), names[pred], warnings,
    )


# ---------------------------------------------------------------- simulated detectability
@dataclass
class Detectability:
    snr_db: np.ndarray
    auc_model: np.ndarray
    auc_simple: np.ndarray  # brightest image point alone, no learning
    low: np.ndarray
    high: np.ndarray
    n_phantoms: int
    n_channels: int
    clutter_db: float
    model: str

    def snr_for(self, auc: float = 0.9) -> float | None:
        """Lowest SNR from which the model keeps at least this AUC."""
        ok = self.auc_model >= auc
        if not ok[-1]:
            return None
        first = int(np.flatnonzero(~ok)[-1]) + 1 if not ok.all() else 0
        if first == 0:
            return float(self.snr_db[0])
        a0, a1 = self.auc_model[first - 1], self.auc_model[first]
        return float(self.snr_db[first - 1] + (auc - a0) / (a1 - a0) * (self.snr_db[first] - self.snr_db[first - 1]))


def _round_trip(points: np.ndarray, tx: np.ndarray, rx: np.ndarray, k: np.ndarray) -> np.ndarray:
    """Single-scattering response of unit point targets, [points, channels * frequencies]."""
    a = np.maximum(np.linalg.norm(points[:, None, :] - tx[None], axis=2), 1e-3)
    b = np.maximum(np.linalg.norm(points[:, None, :] - rx[None], axis=2), 1e-3)
    phase = np.exp(-1j * k[None, None, :] * (a + b)[:, :, None]) / np.sqrt(a * b)[:, :, None]
    return phase.reshape(points.shape[0], -1)


def detectability_study(
    ds: MWIDataset, snr_db: Any = (-30, -25, -20, -15, -10, -5, 0), clutter_db: float = -6.0, n_phantoms: int = 80,
    model: str = "logistic", seed: int = 0, progress: Progress | None = None,
) -> Detectability:
    """Simulated target / no-target scans with this data set's antennas and band, scored on unseen phantoms.

    Every phantom has its own leftover clutter (three weak scatterers, ``clutter_db`` against the target) and is
    scanned once with and once without a target at a random place. Features are statistics of the delay-and-sum
    image. SNR is per frequency sample; the image adds up all samples, so targets show well below 0 dB.
    """
    if ds.antenna_positions is None:
        raise ValueError("Set the antenna positions first (Geometry page): the study simulates your layout.")
    if ds.frequencies is None or ds.frequencies.size < 8:
        raise ValueError("This needs frequency-domain data, to know the measured band.")
    tx, rx = ds.get_tx_rx_positions()
    f = ds.frequencies[np.unique(np.linspace(0, ds.frequencies.size - 1, 41).round().astype(int))]
    if len(tx) > 64:
        keep = np.linspace(0, len(tx) - 1, 64).round().astype(int)
        tx, rx = tx[keep], rx[keep]
    k = 2 * np.pi * f / ds.propagation_velocity
    centre = 0.5 * (ds.antenna_positions.min(axis=0) + ds.antenna_positions.max(axis=0))
    reach = 0.6 * float(np.max(np.linalg.norm(ds.antenna_positions - centre, axis=1)))
    if reach <= 0:
        raise ValueError("All antennas are at the same place, so there is nothing to image with.")
    line = np.ptp(ds.antenna_positions[:, :2], axis=0)
    if min(line) < 0.05 * max(line):  # straight array: targets lie in front of it, not on it
        centre = centre + reach * 1.5 * np.array([0.0, 1.0, 0.0] if line[0] >= line[1] else [1.0, 0.0, 0.0])

    rng = np.random.default_rng(seed)

    def places(n: int) -> np.ndarray:
        r, a = reach * np.sqrt(rng.random(n)), 2 * np.pi * rng.random(n)
        return centre + np.column_stack([r * np.cos(a), r * np.sin(a), np.zeros(n)])

    axis = np.linspace(-reach, reach, 25)
    gx, gy = np.meshgrid(axis, axis)
    grid = centre + np.column_stack([gx.ravel(), gy.ravel(), np.zeros(gx.size)])
    steer = np.conj(_round_trip(grid, tx, rx, k))
    steer /= np.linalg.norm(steer, axis=1, keepdims=True)

    n_samples = len(tx) * f.size
    target = _round_trip(places(n_phantoms), tx, rx, k) * np.exp(2j * np.pi * rng.random((n_phantoms, 1)))
    target /= np.sqrt(np.mean(np.abs(target) ** 2, axis=1, keepdims=True))
    weights = (rng.standard_normal((n_phantoms, 3)) + 1j * rng.standard_normal((n_phantoms, 3))) / np.sqrt(6)
    clutter = np.stack([w @ _round_trip(places(3), tx, rx, k) for w in weights])
    clutter *= 10 ** (clutter_db / 20) / np.sqrt(np.mean(np.abs(clutter) ** 2))
    clean = np.concatenate([clutter + target, clutter])
    label = np.repeat([1, 0], n_phantoms)
    phantom = np.tile(np.arange(n_phantoms), 2)

    levels = np.sort(np.asarray(snr_db, dtype=np.float64))
    auc, simple, lows, highs = [], [], [], []
    for step, snr in enumerate(levels):
        noise = (rng.standard_normal(clean.shape) + 1j * rng.standard_normal(clean.shape)) * np.sqrt(0.5 * 10 ** (-snr / 10))
        image = np.abs((clean + noise) @ steer.T) / np.sqrt(n_samples)
        ordered = np.sort(image, axis=1)[:, ::-1]
        feats = np.log(np.maximum(np.column_stack([
            ordered[:, 0], ordered[:, 9], np.median(image, axis=1), ordered[:, 0] / np.median(image, axis=1),
            ordered[:, 0] / ordered[:, 24], np.sqrt(np.mean(image**2, axis=1)),
        ]), 1e-12))
        score = np.zeros(label.size)
        for train, test in StratifiedGroupKFold(5, shuffle=True, random_state=seed).split(feats, label, phantom):
            m = _make_model(model, seed).fit(feats[train], label[train])
            raw = m.decision_function(feats[test]) if hasattr(m, "decision_function") else m.predict_proba(feats[test])[:, 1]
            score[test] = raw
        auc.append(roc_auc_score(label, score))
        simple.append(roc_auc_score(label, feats[:, 0]))
        boot = []
        for _ in range(200):
            pick = rng.integers(0, n_phantoms, n_phantoms)
            both = np.concatenate([pick, pick + n_phantoms])
            boot.append(roc_auc_score(label[both], score[both]))
        lo, hi = np.percentile(boot, [2.5, 97.5])
        lows.append(lo)
        highs.append(hi)
        if progress is not None:
            progress((step + 1) / levels.size)
    return Detectability(levels, np.array(auc), np.array(simple), np.array(lows), np.array(highs), n_phantoms, len(tx), clutter_db, model)


# ---------------------------------------------------------------- the user's own scans
def scan_features(ds: MWIDataset, band_hz: tuple[float, float] | None = None, n_points: int = 201) -> dict[str, float]:
    """One row per scan: median and spread over channels, for reflection and transmission separately.

    ``band_hz`` and ``n_points`` put scans with different sweeps on the same footing.
    """
    if ds.S is None or ds.frequencies is None:
        raise ValueError(f"{ds.name}: S-parameters are needed.")
    f = ds.frequencies
    lo, hi = band_hz or (float(f[0]), float(f[-1]))
    grid = np.linspace(lo, hi, n_points)
    n_tx, n_rx, _ = ds.S.shape
    row: dict[str, float] = {}
    same = np.arange(n_tx)[:, None] == np.arange(n_rx)[None, :]
    for part, mask in (("reflection", same), ("transmission", ~same)):
        s = ds.S[mask]
        s = s[np.max(np.abs(np.nan_to_num(s)), axis=1) > 0] if s.size else s
        if s.shape[0] == 0:
            continue
        s = np.stack([np.interp(grid, f, c.real) + 1j * np.interp(grid, f, c.imag) for c in s])
        x = spectrum_features(s, grid)
        x = x[np.all(np.isfinite(x), axis=1)]
        if x.shape[0] == 0:
            continue
        for j, name in enumerate(FEATURE_NAMES):
            row[f"{part}: {name}"] = float(np.median(x[:, j]))
            if x.shape[0] > 3:
                row[f"{part}: {name} (between channels)"] = float(np.subtract(*np.percentile(x[:, j], [75, 25])))
    return row


def load_scan_table(paths: list[str | Path], progress: Progress | None = None) -> tuple[pd.DataFrame, list[str]]:
    """Feature table of the scans on their common band, and notes on what was left out."""
    from mwi_lab.io.loader import load_dataset

    scans = []
    for i, p in enumerate(paths):
        scans.append(load_dataset(str(p)))
        if progress is not None:
            progress((i + 1) / len(paths))
    bands = [(float(d.frequencies[0]), float(d.frequencies[-1])) for d in scans if d.frequencies is not None]
    if len(bands) < len(scans):
        raise ValueError("Some scans have no frequency axis.")
    lo, hi = max(b[0] for b in bands), min(b[1] for b in bands)
    if lo >= hi:
        raise ValueError("The scans share no common frequency band.")
    points = min(201, min(int(np.count_nonzero((d.frequencies >= lo) & (d.frequencies <= hi))) for d in scans))
    table = pd.DataFrame([scan_features(d, (lo, hi), max(points, 8)) for d in scans], index=[Path(p).name for p in paths])
    notes = [f"Compared on the common band {lo / 1e9:.2f} to {hi / 1e9:.2f} GHz."]
    partial = [c for c in table.columns if table[c].isna().any()]
    if partial:
        table = table.drop(columns=partial)
        notes.append(f"{len(partial)} features left out because not every scan has them.")
    if table.shape[1] == 0:
        raise ValueError("The scans have no measured quantity in common.")
    return table, notes


__all__ = [
    "ChannelCheck", "ChannelGroups", "CrossValidation", "Detectability", "FEATURES", "FEATURE_NAMES", "MODELS",
    "check_channels", "cross_validate", "detectability_study", "group_channels", "load_scan_table", "scan_features", "spectrum_features",
]
