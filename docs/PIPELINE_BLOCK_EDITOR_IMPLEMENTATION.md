# Block-Diagram Pipeline Editor: Implementation Plan

> **Who this is for:** an AI coding agent (Google Antigravity) working in this repository.
> **What it builds:** a Simulink-style visual editor where every algorithm is a **block** with its own
> parameter GUI. The user drags blocks onto a canvas, wires typed ports together (for example
> *Background subtraction → Time gate → DMAS → CF weight → Otsu mask → Classifier*), validates the
> diagram, runs it, and inspects any wire's data with **scope** blocks.
>
> **How to use it:** say *"Do Phase N of docs/PIPELINE_BLOCK_EDITOR_IMPLEMENTATION.md"*. Do one phase per
> agent task, and only start a phase after the previous phase's **Done when** checks pass.
> It fits into the shell from `docs/GUI_REDESIGN_IMPLEMENTATION.md` (Imaging workspace), but it also
> works on its own as a page in the current app.

---

## 0. Rules for the agent

1. **Engine/GUI split.** The graph model, validation and execution live in a new pure-Python package,
   `src/mwi_lab/graph/`, with **no Qt imports**. The editor lives in `src/mwi_lab/gui/graph_editor/`.
   The CLI and tests use the engine without the GUI.
2. **Don't change existing algorithm files or `pipelines/builder.py`.** Blocks wrap the registry
   (`build_algorithm_registry()`) and the existing preprocessing functions. The old linear
   `HybridPipeline` stays and gets an importer/exporter (Phase 7).
3. **No new runtime dependencies.** The canvas is `QGraphicsScene`/`QGraphicsView` from PySide6, and the maths is numpy.
4. **Long work goes through `MWILabMainWindow._run_async(...)`** (or `TaskDispatcher` directly). Never
   block the GUI thread, and never touch widgets in the worker.
5. **Styling goes only through the theme** (`gui/theme`): block colours come from `LANES`/`ROLES` colours and theme tokens.
6. Make one commit per numbered step (`graph(phaseN.M): ...`), and keep the tests green.

Test command (PowerShell):

```powershell
$env:QT_QPA_PLATFORM='offscreen'; $env:QT_QPA_FONTDIR='C:\Windows\Fonts'; python -m pytest tests/graph -q
```

---

## 1. Concepts (read this first)

### 1.1 Blocks, ports, wires

- A **block** is one step: an algorithm, a built-in operation, a data source, a viewer or a sink.
- A block has **input ports** (left side) and **output ports** (right side), each with a **port type**.
- A **wire** connects one output port to one input port. An output can feed many inputs, but each input takes exactly one wire.
- The diagram is a **directed acyclic graph (DAG)**: no loops. Iteration lives *inside* blocks, the way `n_iter` does today.

### 1.2 Port types (what flows on a wire)

| Port type | Python payload | Colour (from `LANES`) | Produced by |
|---|---|---|---|
| `Spectrum` | `MWIDataset` with `S` (complex S(f)) | `freq_complex` #8B5CF6 | sources, frequency transforms, calibration |
| `TimeTraces` | `MWIDataset` with `time_signals` | `time_traces` #3B82F6 | IFFT/ICZT block, time transforms |
| `Multistatic` | `MWIDataset` with full Tx×Rx `S` (`is_multistatic`) | `multistatic_K` #14B8A6 | sources, frequency transforms |
| `Image` | `ReconstructionResult` | `image` #F59E0B | imaging, inverse, post-process blocks, fusion |
| `Features` | `FeatureTable(X, y, groups, names)` (new, Phase 1) | `features` #EC4899 | feature blocks, Collect block |
| `Model` | `TrainedModel(estimator, scaler, meta)` (new) | grey #94A3B8 | Train block |
| `Metrics` | `dict[str, float]` | white/muted | Evaluate, Train blocks |
| `Curves` | analysis dict (`title`, `x`, `curves`, `summary`) | muted | `KIND == "analysis"` blocks |
| `Domain` | `ImagingDomain` | muted | Domain block (or the window's default) |

**Subtyping:** `Multistatic` is a `Spectrum` (a multistatic dataset can feed any `Spectrum` input).
`Spectrum` and `TimeTraces` are both `Dataset`. A port declared `Dataset` takes either. These rules live in one
function, `is_assignable(src: PortType, dst: PortType) -> bool`.

**Data facts on the wire.** Besides the type, each wire carries *facts* that validation can check
without running anything: `has_phase`, `windowed`, `bg_subtracted`, `calibrated`, `n_channels`,
`n_freq`, `uniform_freq`, `has_forward_model`, `has_ground_truth`. Blocks declare how they change the facts
(for example, Hilbert envelope sets `has_phase=False`). This replaces the ad-hoc flags in `validate_pipeline`.

### 1.3 Why "Regularization → DAS" needs care (the type system explains it to the user)

DAS reads **time traces**. Tikhonov/TSVD/FISTA read the **multistatic matrix** and output an **image**,
so an `Image` wire can't go into DAS. The editor must make this clear instead of failing:

- When the user drops a wire on an incompatible port, the port turns red and a tooltip explains why:
  *"DAS needs TimeTraces; this wire carries Image (from Tikhonov)."*
- **Quick-fix suggestions** come from a converter table. For `Spectrum → TimeTraces` it offers to insert
  an IFFT block. For `Image → ?` it lists the blocks that accept images (post-process, Fusion, CNN, Evaluate).
- Valid ways to combine them:
  - **Parallel + fusion:** `Source → Tikhonov → Image ┐` and `Source → IFFT → DAS → Image ┘ → Fusion(product) → Otsu`.
  - **Regularised preprocessing:** use a *transform* that regularises data (SVD clutter rank-k, wavelet
    denoise, Wiener on traces) **before** DAS.
  - **Image chain:** `DAS → CLEAN → Otsu → Features(image stats) → Classifier`.

### 1.4 Block categories (palette sections)

| Palette section | Blocks | Where they come from |
|---|---|---|
| **Sources** | Load file, Touchstone folder, Session dataset (the current dataset in the app), Simulate point scatterers, Simulate 2-D MoM phantom, Simulate tissue phantom, **Batch source** (folder + labels CSV) | `io/`, `synthetic/`, `AppState` |
| **Frequency ops** | Window, Band crop, Resample, Reference subtraction, RFI outliers, Phase detrend, Normalise | `preprocessing/frequency.py` |
| **Domain conversion** | IFFT (`sparam_to_time`), ICZT, Hilbert envelope | `preprocessing/time_conversion.py` |
| **Time ops** | Time gate, Time background subtraction, Pulse compression | `preprocessing/time_domain.py` |
| **Medium** | Set propagation medium, Dispersion compensation | `preprocessing/propagation.py` |
| **Calibration / Preprocessing / Imaging / Regularised inverse / Nonlinear inverse / Post-processing / Feature extraction / Learned** | **Generated automatically** from every registry entry (54 today), grouped by `SPEC.role` | `algorithms/registry.py` |
| **Fusion** | Weighted sum, Mean, Product, Coherence-weighted, Max | existing fusion code in `pipelines/builder.py` (re-use the logic) |
| **ML** | Image→Features, Signal→Features (statistical/PCA/wavelet), **Collect** (batch → FeatureTable), Train classifier (SVM/RF/XGBoost), Predict, Cluster (k-means/GMM/isolation forest) | `algorithms/ml/lab.py`, `algorithms/signal/features.py` |
| **Evaluate** | Image metrics (SCR, SMR, CR, CNR, FWHM, localisation error), Target detection | `metrics/evaluation.py`, `postprocessing/blobs.py` |
| **Sinks / Viewers** | **Scope** (plots any wire), Image viewer, Table viewer, Export (dataset/image/bundle), "Send to app" (makes the result the app's current dataset/result) | `gui/plotting.py`, `export/` |
| **Structure** | Subsystem (group of blocks with exposed ports), Note (comment box) | new |

New algorithms that are dropped into the registry show up in the palette with **no extra code**.

---

## 2. Engine package `src/mwi_lab/graph/`

```
graph/
  __init__.py
  types.py        PortType enum, is_assignable, Facts dataclass, FeatureTable, TrainedModel
  blocks.py       BlockSpec / PortSpec dataclasses, BlockLibrary (registry + built-ins)
  builtins.py     built-in block definitions (sources, ops, conversion, fusion, ML, evaluate, sinks)
  model.py        Graph, Node, Wire dataclasses; add/remove/connect; JSON (de)serialisation
  validate.py     type check, DAG check, required inputs, facts propagation, compatibility check
  execute.py      topological executor with caching, cancellation, progress, per-node results
  convert.py      HybridPipeline <-> Graph importer/exporter
  converters.py   quick-fix table: (src_type, dst_type) -> list of block ids to insert
```

### 2.1 Core types (exact signatures)

```python
class PortType(str, Enum):
    DATASET = "Dataset"; SPECTRUM = "Spectrum"; TIME = "TimeTraces"; MULTISTATIC = "Multistatic"
    IMAGE = "Image"; FEATURES = "Features"; MODEL = "Model"; METRICS = "Metrics"
    CURVES = "Curves"; DOMAIN = "Domain"; ANY = "Any"

@dataclass(frozen=True)
class PortSpec:
    name: str                 # "in", "image", "labels", ...
    type: PortType
    optional: bool = False
    multi: bool = False       # Fusion / Collect inputs accept N wires (auto-adds a new port when the last one is used)

@dataclass(frozen=True)
class BlockSpec:
    block_id: str             # "algo:das", "op:sparam_to_time", "src:point_scatterers", "ml:train"
    title: str
    section: str              # palette section
    color_key: str            # LANES / ROLES key for header colour
    inputs: tuple[PortSpec, ...]
    outputs: tuple[PortSpec, ...]
    params: tuple[ParamSpec, ...]                       # re-uses algorithms._core.spec.ParamSpec
    run: Callable[[dict[str, Any], dict[str, Any], "RunContext"], dict[str, Any]]  # (inputs, params, ctx) -> outputs
    facts: Callable[[dict[str, Facts], dict[str, Any]], dict[str, Facts]] | None = None  # static facts propagation
    manifest: AlgorithmManifest | None = None           # set for registry blocks (compatibility + docs)
    doc: str = ""

@dataclass
class Node:
    id: str                   # "n7"
    block_id: str
    params: dict[str, Any]
    pos: tuple[float, float]
    label: str = ""           # user rename
    enabled: bool = True      # bypass toggle: pass input 0 to output 0 if the types match

@dataclass
class Wire:
    id: str
    src: tuple[str, str]      # (node_id, output port name)
    dst: tuple[str, str]      # (node_id, input port name)

@dataclass
class Graph:
    name: str
    nodes: dict[str, Node]
    wires: dict[str, Wire]
    version: int = 1
    def to_json(self) -> dict: ...
    @classmethod
    def from_json(cls, d: dict, library: "BlockLibrary") -> "Graph": ...
```

### 2.2 Registry → block mapping (automatic)

| `KIND` | Inputs | Outputs | `run` calls |
|---|---|---|---|
| `image` | `in` (type from `input_lane`: `time_traces`→TIME, `freq_complex`→SPECTRUM, `multistatic_K`→MULTISTATIC), `domain` (DOMAIN, optional) | `image` (IMAGE) | `execute_algorithm(registry, id, ds, domain, params)` |
| `transform` | `in` (lane type) | `out` (the same type, or TIME if the transform creates time traces) | `entry.runner(ds, **params)` |
| `analysis` | `in` (lane type) | `curves` (CURVES) | `entry.runner(ds, **params)` |
| `postprocess` | `image` (IMAGE), `domain` (optional) | `image` (IMAGE) | `entry.runner(result, domain, **params)` |
| `unavailable` | as per lane | as per output_kind | not runnable: the block is drawn hatched, and its tooltip shows `HOW_TO_RUN` |

When the `domain` input is unconnected, the block uses the context domain (the window's current
`ImagingDomain`, or a default built from the dataset geometry).

### 2.3 Validation (`validate.py`)

```python
@dataclass
class Issue:
    severity: Literal["error", "warning", "info"]
    node_id: str | None
    wire_id: str | None
    message: str
    quick_fixes: list[str] = field(default_factory=list)   # block ids that can be inserted

def validate(graph: Graph, library: BlockLibrary, source_facts: dict[str, Facts]) -> list[Issue]: ...
```

The checks, in order:
1. Unknown block ids.
2. Cycles: return the cycle path.
3. Type mismatches on wires (`is_assignable`), with quick fixes from `converters.py`.
4. Required inputs that aren't connected.
5. Parameter validation (`ParamSpec.validate`) on every node.
6. Facts propagation in topological order. Then, for registry blocks, build a lightweight *virtual dataset*
   from the facts (or use the real upstream dataset if it's cached) and call `check_algorithm_compatibility`.
7. Integrity guards carried over from `validate_pipeline`: double windowing (error), double background
   subtraction (warning), phase stripped before a coherent algorithm (error), IFFT on a non-uniform grid
   (error), ML Train without ≥ 2 groups (error), and a test split that shares groups with train (error).
8. Dangling outputs: an info message when a block's outputs go nowhere and there's no scope or sink.

### 2.4 Execution (`execute.py`)

```python
@dataclass
class NodeRun:
    status: Literal["idle", "queued", "running", "done", "cached", "error", "skipped", "cancelled"]
    outputs: dict[str, Any]
    runtime_s: float
    error: str | None
    summary: str              # one line shown under the block, e.g. "24 ch · 512 t" or "SCR 15.4 dB"

class GraphExecutor:
    def __init__(self, library: BlockLibrary, cache: "ResultCache") -> None: ...
    def run(self, graph: Graph, ctx: RunContext, targets: set[str] | None = None) -> dict[str, NodeRun]: ...
```

- **Topological order.** `targets` limits the run to the ancestors of those nodes ("Run to here").
- **Cache key** = hash(block_id, validated params, cache keys of the upstream outputs). Re-running after a
  parameter change only recomputes that node and the nodes downstream of it. `ResultCache` is an LRU with a memory cap (default 1 GB).
- `RunContext` holds `domain`, `registry`, `progress(node_id, pct, msg)`, `check_cancelled()`, and
  `emit(node_id, NodeRun)`, which streams per-node status to the GUI.
- **Failure policy:** a failed node marks everything downstream of it `skipped`. Independent branches keep going.
- **Batch mode:** if the graph contains a *Batch source*, the executor runs the per-sample subgraph (everything
  between the Batch source and a **Collect** block) once per sample, then runs everything after Collect
  once. This is how `ML Train` gets a FeatureTable with labels and groups.

---

## 3. Editor package `src/mwi_lab/gui/graph_editor/`

```
graph_editor/
  __init__.py
  page.py          BlockDiagramPage(QWidget): toolbar + palette + canvas + issues list
  scene.py         DiagramScene(QGraphicsScene): owns NodeItems/WireItems, syncs with model.Graph
  view.py          DiagramView(QGraphicsView): zoom, pan, rubber-band select, minimap overlay
  items.py         NodeItem, PortItem, WireItem (cubic Bézier), NoteItem, SubsystemItem
  palette.py       BlockPalette(QWidget): searchable tree by section; drag source (MIME "application/x-mwi-block")
  block_dialog.py  BlockDialog(QDialog): parameter form + docs + live preview for one block
  inspector.py     BlockInspector(QWidget): compact form for the Properties dock
  scope.py         ScopeWindow: plots the data of a wire/port (re-uses MarkerPlotWidget / ImageMarkerWidget)
  commands.py      QUndoCommand subclasses: AddNode, RemoveNodes, MoveNodes, Connect, Disconnect, SetParam, Group, Ungroup
  layout.py        auto_layout(graph) -> positions (layered left-to-right, Sugiyama-style)
```

### 3.1 How the canvas looks

```
 ┌──────────────────────┐        ┌──────────────────────┐        ┌──────────────────────┐
 │▌ Point scatterers    │        │▌ IFFT (bandpass)     │        │▌ DMAS             ✓  │
 │                  S ●─┼────────┼─● in      out ●─────┼────────┼─● in       image ●─┼──► …
 │ 24 ch · 201 f        │        │ 24 ch · 512 t   ✓   │        │ SCR 15.4 dB · 1.1 s  │
 └──────────────────────┘        └──────────────────────┘        └──────────────────────┘
```

- **Header strip** in the role colour, with the title and a status icon: idle ○, running ◐, done ✓, cached ⟲, error ✗, skipped –.
- **Ports** are circles in the lane colour, labelled on hover. Compatible ports glow while a wire is being dragged, and incompatible ones fade.
- The **summary line** under the title comes from `NodeRun.summary`.
- **Wires** are Bézier curves coloured by port type. They're dashed when the source isn't computed yet and red when there's a validation error.
- There's a snap grid (8 px), a dot background, and a minimap in the bottom-right corner.

### 3.2 Interactions (Simulink-like)

| Action | Gesture | Shortcut |
|---|---|---|
| Add block | drag from palette, or double-click the empty canvas to open a quick-search popup | Ctrl+Space |
| Connect | drag from an output port to an input port; dropping on a block picks its first compatible input | — |
| Insert block into a wire | drop a palette block onto an existing wire | — |
| Edit parameters | double-click a block to open the **BlockDialog**; single-click shows the compact form in the Properties dock | Enter |
| Rename | F2 on a block | F2 |
| Bypass / enable | right-click → Bypass | Ctrl+B |
| Delete | select → Delete | Del |
| Copy / paste / duplicate | — | Ctrl+C / Ctrl+V / Ctrl+D |
| Undo / redo (per diagram) | — | Ctrl+Z / Ctrl+Y |
| Group into subsystem | select → right-click → Create subsystem | Ctrl+G |
| Run all / run to here | toolbar ▶ / right-click → Run to here | F5 / Shift+F5 |
| Stop | toolbar ■ | Esc |
| Probe a wire | right-click wire → Add scope (inserts a Scope sink) | — |
| Auto-arrange | toolbar | Ctrl+L |
| Zoom / pan / fit | wheel / middle-drag or Space+drag / toolbar | Ctrl+0 fits |

### 3.3 The per-block GUI (BlockDialog)

Every block gets a full dialog that's generated automatically, so all 54+ algorithms are usable without hand-made forms:

```
┌ DMAS — Delay-Multiply-and-Sum ────────────────────────────────────────────── ✕ ┐
│ ┌ Parameters ──────────────┐  ┌ Preview ─────────────────────────────────────┐ │
│ │ Band-pass low  [0.10 ] ⓘ │  │  (image of this block's output, computed on  │ │
│ │ Complex mode [phasor▾] ⓘ │  │   the cached upstream data; Auto-preview ☑)  │ │
│ │ Reset to defaults        │  │                                              │ │
│ └──────────────────────────┘  └──────────────────────────────────────────────┘ │
│ ┌ About ───────────────────────────────────────────────────────────────────────┐│
│ │ Principle · Requirements (✓/✗ against the incoming data) · Assumptions ·     ││
│ │ Failure modes · Complexity · PSF kind      (from SPEC.documentation)         ││
│ └──────────────────────────────────────────────────────────────────────────────┘│
│                               [Apply]  [Apply & Run to here]  [Cancel]        │
└─────────────────────────────────────────────────────────────────────────────────┘
```

- The form is built from `BlockSpec.params` (`ParamSpec`): float/int → spin box with min/max/step and unit
  suffix (a log slider if `log_scale`); bool → check box; choice → combo; optional → check box + spin box.
  Factor the existing ParamSpec form builder out of `gui/panels/algorithms_panel.py` into
  `gui/param_form.py` and **re-use the same builder** here and on the Algorithms page.
- **Live preview:** when the upstream outputs are cached, a parameter change (debounced 400 ms) runs
  *only this block* in a worker and shows the output in the right plot type (`Image` → ImageMarkerWidget,
  `TimeTraces`/`Spectrum` → MarkerPlotWidget with a channel selector, `Curves` → MarkerPlotWidget,
  `Features` → table, `Metrics` → metric cards).
- Every requirement line is ticked or crossed against the actual incoming facts.

### 3.4 Page layout

```
┌ Toolbar: New Open Save | Validate ▶Run ■Stop | Auto-arrange Fit | Presets ▾ | Export as pipeline ┐
├ Palette (search) ┬──────────────────────────── Canvas ───────────────────────┬ Properties ───────┤
│ ▸ Sources        │                                                          │ selected block    │
│ ▸ Frequency ops  │                                                          │ compact form      │
│ ▸ Imaging        │                                                          │ + status/runtime  │
│ ▸ ...            │                                                          │                   │
├──────────────────┴──────────────────────────────────────────────────────────┴───────────────────┤
│ Issues (validation): ✗ DAS: needs TimeTraces, got Image [Insert IFFT]   ⚠ double background sub │
└────────────────────────────────────────────────────────────────────────────────────────────────┘
```

Clicking an issue selects the block or wire. A quick-fix button applies the fix as one undoable command.

---

## 4. File format `.mwigraph` (JSON)

```json
{
  "format": "mwigraph",
  "version": 1,
  "name": "DMAS + CF + Otsu + SVM",
  "nodes": {
    "n1": {"block": "src:session_dataset", "params": {}, "pos": [0, 0]},
    "n2": {"block": "algo:background_subtraction", "params": {"mode": "spatial_average", "step_shift": 1}, "pos": [240, 0]},
    "n3": {"block": "op:sparam_to_time", "params": {"mode": "bandpass", "pad_factor": 4, "keep_complex": true}, "pos": [480, 0]},
    "n4": {"block": "algo:dmas", "params": {"bandpass_low_frac": 0.2, "complex_mode": "phasor"}, "pos": [720, 0]},
    "n5": {"block": "algo:adaptive_otsu", "params": {"n_bins": 128, "keep_intensity": true}, "pos": [960, 0]},
    "n6": {"block": "sink:scope", "params": {}, "pos": [1200, 0]}
  },
  "wires": {
    "w1": {"src": ["n1", "out"], "dst": ["n2", "in"]},
    "w2": {"src": ["n2", "out"], "dst": ["n3", "in"]},
    "w3": {"src": ["n3", "out"], "dst": ["n4", "in"]},
    "w4": {"src": ["n4", "image"], "dst": ["n5", "image"]},
    "w5": {"src": ["n5", "image"], "dst": ["n6", "in"]}
  },
  "view": {"zoom": 1.0, "center": [600, 0]}
}
```

Parameter names and values match the plugins' `PARAMS` as of this writing.
Unknown parameters fail validation and are never silently dropped. Loading a file whose `version` is newer
than the code's shows an error. Older versions go through `migrate(d)`.

---

## 5. Integration with the app

- **Page:** add `BlockDiagramPage` as `self.block_diagram_panel`. With the shell redesign, it's
  `PageSpec(id="imaging.blocks", title="Block Diagram", icon="git-branch", attr="block_diagram_panel", legacy_index=-1)`.
  Without it, append it as the 16th sidebar page and update the test that expects 15 pages.
- **Source of truth:** the `src:session_dataset` block reads `win.state.dataset`. The "Send to app" sink calls
  `state.push_step(ds)` or `state.set_result(res, metrics)`, so results appear on the other pages and in the explorer.
- **Results history:** every Image produced by a run is recorded through `ExperimentManager`, so Comparison sees it.
- **Actions:** register `graph.new`, `graph.open`, `graph.save`, `graph.run`, `graph.stop` and `graph.validate` in the
  ActionRegistry (redesign Phase 2), or in the menu if the redesign isn't done yet.
- **CLI:** `mwi-lab graph run diagram.mwigraph --data file.s2p --out results/` and `mwi-lab graph validate diagram.mwigraph`.
- **Sessions:** `.mwisession` stores the open diagram's JSON under the key `"graph"`. This is additive, and old sessions still load.

---

## 6. Phases

### Phase 1: Engine types, block library and model
**Files:** `graph/types.py`, `graph/blocks.py`, `graph/builtins.py` (sources + conversion + time/frequency ops only), `graph/model.py`, `tests/graph/test_model.py`.
1.1 Write `PortType`, `is_assignable`, `Facts`, `FeatureTable` and `TrainedModel`.
1.2 Write `BlockSpec`, `PortSpec` and `BlockLibrary.from_registry(registry)`, which maps every entry by the table in 2.2, plus `BlockLibrary.add(spec)` and `.get(block_id)` and `.sections()`.
1.3 Write the built-in sources, IFFT, ICZT, Hilbert envelope, window, time gate, background subtraction and pulse compression blocks, each wrapping the existing functions.
1.4 Write `Graph` (add_node, remove_node, connect with type check, disconnect, to_json, from_json).
**Done when:** the library has ≥ 54 registry blocks plus the built-ins; JSON round-trips; connecting `algo:born_tikhonov.image` to `algo:das.in` raises a `TypeMismatch` that says why.

### Phase 2: Validation
**Files:** `graph/validate.py`, `graph/converters.py`, `tests/graph/test_validate.py`.
2.1 Implement checks 1–8 from 2.3.
2.2 Write the converter table: Spectrum→TimeTraces = [`op:sparam_to_time`, `op:iczt_to_time`]; Image→Features = [`ml:image_features`]; TimeTraces→Features = [`ml:signal_features`]; Features→Model = [`ml:train`].
**Done when:** tests cover each check; double windowing is an error; envelope → DMAS(`complex_mode=phasor`) is an error; Tikhonov → DAS gives a mismatch issue with no fix, and Spectrum → DAS gives a mismatch issue with an IFFT fix.

### Phase 3: Execution
**Files:** `graph/execute.py`, `tests/graph/test_execute.py`.
3.1 Write topological execution, `NodeRun`, failure → skipped downstream, and cancellation through `check_cancelled`.
3.2 Write `ResultCache` (LRU, memory cap, key as in 2.4).
3.3 Add fusion blocks that re-use the fusion maths from `pipelines/builder.py` (move it into a shared helper `graph/fusion.py` and make `builder.py` call it; this is the only edit allowed in `builder.py`, and it must keep `builder.py` behaviour identical).
**Done when:** point scatterers → IFFT → DAS gives the same image as `execute_algorithm` directly (`np.allclose`); changing a DAS parameter re-runs only DAS (the IFFT node reports `cached`); two branches + product fusion run.

### Phase 4: Canvas MVP
**Files:** `gui/graph_editor/{page,scene,view,items,palette,commands}.py`, `tests/graph/test_editor_gui.py` (offscreen).
4.1 `DiagramScene` mirrors `Graph`: every change goes through a `QUndoCommand` that edits the model, then the scene updates from the model (one direction only).
4.2 NodeItem with header, ports and summary; WireItem with Bézier curves; port hit-testing; drag-to-connect with compatibility highlighting.
4.3 Palette with search, sections and drag-and-drop onto the canvas; quick-add popup (Ctrl+Space).
4.4 Zoom, pan, fit, snap grid, rubber-band select, delete, copy/paste, undo/redo.
4.5 Mount the page in the app (Section 5).
**Done when:** in an offscreen test, the code can add 3 blocks, connect them, undo the connect, redo it, save to JSON, reload, and get the same graph back; a screenshot shows the canvas in dark and light themes.

### Phase 5: Per-block GUI and running from the canvas
**Files:** `gui/param_form.py` (extracted), `gui/graph_editor/block_dialog.py`, `gui/graph_editor/inspector.py`.
5.1 Extract the ParamSpec form builder from `algorithms_panel.py` into `gui/param_form.py` with no behaviour change (the existing algorithm tests must pass).
5.2 Write `BlockDialog` (form + About from `SPEC.documentation` + requirements ticks) and the Properties-dock inspector.
5.3 Wire Run / Run-to-here / Stop to `GraphExecutor` through `_run_async`, and stream `NodeRun` updates to the NodeItems (status icon + summary).
5.4 Add live preview in BlockDialog (debounced, this block only, uses the cache).
**Done when:** the example graph from Section 4 runs from the toolbar; each block shows ✓ and a summary; double-clicking DMAS shows its parameters and a preview image; editing a knob updates the preview without re-running upstream blocks.

### Phase 6: Scopes, viewers, Send to app, issues panel
**Files:** `gui/graph_editor/scope.py`, issues list in `page.py`.
6.1 Scope sink and right-click "Add scope" on a wire. The plot type follows the port type.
6.2 Image viewer, Table viewer, and the "Send to app" sink (Section 5).
6.3 Issues panel with click-to-select and one-click quick fixes (undoable).
**Done when:** probing the IFFT output shows traces with markers; quick fix "Insert IFFT" repairs a Spectrum→DAS wire.

### Phase 7: Interop: presets, old pipelines, sessions, CLI
**Files:** `graph/convert.py`, CLI command in `cli/main.py`, session key.
7.1 `from_hybrid_pipeline(p) -> Graph` and `to_hybrid_pipeline(g) -> HybridPipeline` (the latter only for linear-shaped graphs; otherwise it gives a clear error).
7.2 "Presets ▾" menu: every `get_preset_pipelines()` entry, imported as a graph and auto-arranged.
7.3 `mwi-lab graph run|validate`.
7.4 Save and restore the diagram in `.mwisession`.
**Done when:** every preset imports, validates and runs; the CLI run writes the same images as the GUI run.

### Phase 8: ML blocks and batch execution
**Files:** `graph/builtins.py` (ML section), `graph/execute.py` (batch mode).
8.1 Batch source: folder + `labels.csv` (`file, label, group`). Each sample emits a dataset plus its label and group.
8.2 Image→Features (peak, energy, FWHM, Otsu area, region statistics) and Signal→Features (re-use `extract_statistical_features`, PCA, wavelet scattering).
8.3 Collect (multi-input or batch) → FeatureTable; Train classifier (`run_supervised_classifier`, group-split enforced) → Model + Metrics; Predict; Cluster.
8.4 Batch mode in the executor (Section 2.4), with per-sample progress.
**Done when:** a synthetic batch (e.g. 20 phantoms with and without an inclusion, 5 groups) runs Source → IFFT → DAS → Image features → Collect → Train SVM, and reports accuracy and F1 with no group leakage (a test asserts the train and test groups don't overlap).

### Phase 9: Subsystems, polish, docs
9.1 Subsystems: group the selection into one block with exposed ports, double-click to open it, and save it as a reusable block in `~/.mwi_lab/blocks/*.mwiblock`, where it appears in the palette under "My blocks".
9.2 Auto-arrange (`layout.py`), minimap, notes, and wire reroute points.
9.3 Parameter sweep on a block: right-click → "Sweep parameter…" runs `optimization/sweeps.py` on the subgraph and shows the convergence plot.
9.4 Docs: `docs/BLOCK_EDITOR_GUIDE.md` (user guide with screenshots), plus a "how to add a built-in block" section.
**Done when:** the full test suite is green, the guide has screenshots, and a subsystem round-trips through save and load.

---

## 7. Acceptance checklist

- [ ] Every registry algorithm appears in the palette automatically, grouped by role and coloured by lane.
- [ ] Ports are typed; wrong wires are refused or flagged with a reason; quick fixes insert converters.
- [ ] Each block has a generated parameter GUI with docs, requirement ticks and live preview.
- [ ] The diagram validates (types, cycles, facts, compatibility, integrity guards) before running.
- [ ] Run, run-to-here and stop work; unchanged upstream results are cached; branches and fusion work.
- [ ] Scopes can probe any wire; results can be sent to the main app and appear in Comparison.
- [ ] Old `HybridPipeline` presets import; diagrams save as `.mwigraph`, in sessions, and run from the CLI.
- [ ] ML chains train with group-based splits from a batch source.
- [ ] Undo/redo covers every edit. Dark, light and high-contrast themes are supported. Offscreen tests are green.

## 8. Out of scope

- Feedback loops or algebraic loops in the diagram (iteration stays inside blocks).
- Distributed or remote execution, GPU scheduling across blocks.
- Code generation (exporting a diagram as a Python script) is a possible later feature, not part of this plan.
