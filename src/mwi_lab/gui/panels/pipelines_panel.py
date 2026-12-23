"""Visual Hybrid Pipeline Builder Panel (drag-to-reorder stages, load/save YAML/JSON, validate & fuse)."""

from __future__ import annotations

from typing import Any, Callable, Optional
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QAbstractItemView,
    QComboBox,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QPlainTextEdit,
    QPushButton,
    QSplitter,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from mwi_lab.gui.paths import remember_dir, start_dir
from mwi_lab.gui.widgets import (
    constrain_input,
    make_card,
    make_scroll_column,
    make_page_header,
    make_primary_button,
    make_secondary_button,
    right_aligned_row,
    safe_text,
)
from mwi_lab.pipelines.builder import (
    BUILTIN_STAGES,
    HybridPipeline,
    PipelineStage,
    get_multistatic_presets,
    get_preset_pipelines,
    load_pipeline,
    save_pipeline,
)


#: Built-in entries of the "Add Stage" box.
_STAGE_MENU = {
    "frequency_window (kaiser)": PipelineStage("preprocessing", "frequency_window", {"window": "kaiser"}),
    "sparam_to_time (bandpass)": PipelineStage("preprocessing", "sparam_to_time", {"mode": "bandpass", "pad_factor": 8}),
    "freq_background_sub (spatial_average)": PipelineStage("clutter", "freq_background_sub", {"mode": "spatial_average"}),
    "time_background_subtraction (spatial_average)": PipelineStage("clutter", "time_background_sub", {"mode": "spatial_average"}),
    "time_gate (bandpass)": PipelineStage("preprocessing", "time_gate", {"t_start_s": 0.5e-9, "t_stop_s": 4.5e-9}),
    "pulse_compression": PipelineStage("clutter", "pulse_compression", {}),
    "svd_clutter_removal": PipelineStage("clutter", "svd_clutter", {"n_clutter_components": 1}),
    "hilbert_envelope": PipelineStage("preprocessing", "hilbert_envelope", {}),
}


def _all_presets() -> dict[str, HybridPipeline]:
    return {**get_preset_pipelines(), **get_multistatic_presets()}


class PipelinesPanel(QWidget):
    """Compose, reorder, validate, save/load, and execute sequential/parallel hybrid pipelines."""

    def __init__(
        self,
        on_validate: Callable[[], None],
        on_run: Callable[[], None],
        on_save: Callable[[], None],
        parent: QWidget | None = None,
        registry: Optional[dict[str, Any]] = None,
        on_check: Optional[Callable[[HybridPipeline], Any]] = None,
        on_chain_run: Optional[Callable[[str], None]] = None,
        on_chain_undo: Optional[Callable[[], None]] = None,
        on_chain_reset: Optional[Callable[[], None]] = None,
        on_chain_to_editor: Optional[Callable[[], None]] = None,
    ) -> None:
        super().__init__(parent)
        self.dataset_buttons: list[QPushButton] = []
        self._registry = dict(registry or {})
        self._on_check = on_check
        self._on_chain_run = on_chain_run

        root = QVBoxLayout(self)
        root.setContentsMargins(16, 12, 16, 12)
        root.setSpacing(8)
        root.addWidget(
            make_page_header(
                "Hybrid Pipeline Builder",
                "Build, reorder, validate, and execute multi-stage preprocessing, parallel reconstruction branches, and fusion.",
            )
        )

        splitter = QSplitter(Qt.Orientation.Horizontal)

        left_w = QWidget()
        left_lay = QVBoxLayout(left_w)
        left_lay.setContentsMargins(0, 0, 8, 0)
        left_lay.setSpacing(8)

        c_sel, l_sel = make_card("Preset & File Operations")
        f_sel = QFormLayout()
        f_sel.setSpacing(8)
        f_sel.setLabelAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        self.cb_presets = QComboBox()
        for k in _all_presets():
            self.cb_presets.addItem(k)
        self.cb_presets.setMinimumWidth(240)
        self.cb_presets.setMaximumWidth(400)
        self.cb_presets.setToolTip("Select a verified preset multi-stage or parallel-fusion pipeline.")
        self.cb_presets.currentTextChanged.connect(self._load_preset_into_editor)
        f_sel.addRow("Preset:", self.cb_presets)
        l_sel.addLayout(f_sel)

        self.btn_load = make_secondary_button("Load YAML / JSON...", "Load a custom pipeline from disk.", self._on_load_file)
        self.btn_save = make_secondary_button("Save YAML / JSON...", "Serialize current pipeline to JSON or YAML.", on_save)
        self.btn_val = make_secondary_button("Validate", "Check domain compatibility, phase preservation, and double-op guards.", on_validate)
        self.btn_run_p = make_primary_button("Execute Pipeline", "Validate and execute the pipeline in the background.", on_run)
        self.dataset_buttons.extend([self.btn_val, self.btn_run_p])
        l_sel.addLayout(right_aligned_row(self.btn_load, self.btn_save))
        l_sel.addLayout(right_aligned_row(self.btn_val, self.btn_run_p))
        left_lay.addWidget(c_sel)

        # Visual stage list (drag-to-reorder)
        c_stg, l_stg = make_card("Preprocessing Stages (Drag to Reorder)")
        self.lst_stages = QListWidget()
        self.lst_stages.setDragDropMode(QAbstractItemView.DragDropMode.InternalMove)
        self.lst_stages.setDefaultDropAction(Qt.DropAction.MoveAction)
        self.lst_stages.setMaximumHeight(160)
        l_stg.addWidget(self.lst_stages)

        add_row = QHBoxLayout()
        self.cb_add_stage = QComboBox()
        self.cb_add_stage.addItems(list(_STAGE_MENU))
        for aid, entry in self._registry.items():
            if entry.kind == "transform" and aid not in BUILTIN_STAGES and not entry.manifest.requires_calibration_standards:
                self.cb_add_stage.addItem(aid)
        constrain_input(self.cb_add_stage, 180, 260)
        btn_add_s = make_secondary_button("Add Stage", "Append selected preprocessing stage.", self._add_stage)
        btn_rem_s = make_secondary_button("Remove", "Remove selected stage.", self._remove_stage)
        add_row.addWidget(self.cb_add_stage, 1)
        add_row.addWidget(btn_add_s)
        add_row.addWidget(btn_rem_s)
        l_stg.addLayout(add_row)
        left_lay.addWidget(c_stg)

        # Reconstruction branches + fusion
        c_br, l_br = make_card("Parallel Branches & Fusion")
        f_br = QFormLayout()
        f_br.setSpacing(6)
        self.lst_branches = QListWidget()
        self.lst_branches.setMaximumHeight(90)
        f_br.addRow("Branches:", self.lst_branches)

        br_add_row = QHBoxLayout()
        self.cb_add_branch = QComboBox()
        self.cb_add_branch.addItems([
            "born_tikhonov", "tv_regularization", "tsvd", "sbl_bayesian_inversion", "csi",
            "das", "dmas", "f_dmas", "cf_das", "gcf_das", "bpa", "mvdr", "itdas", "tr_music",
        ])
        constrain_input(self.cb_add_branch, 130, 180)
        btn_add_b = make_secondary_button("Add Branch", "Add reconstruction branch.", self._add_branch)
        btn_rem_b = make_secondary_button("Remove", "Remove selected branch.", self._remove_branch)
        br_add_row.addWidget(self.cb_add_branch)
        br_add_row.addWidget(btn_add_b)
        br_add_row.addWidget(btn_rem_b)
        l_br.addLayout(f_br)
        l_br.addLayout(br_add_row)

        f_fus = QFormLayout()
        self.cb_fusion = QComboBox()
        self.cb_fusion.addItems(["weighted_sum", "product", "max", "min", "mean"])
        constrain_input(self.cb_fusion, 150, 220)
        f_fus.addRow("Fusion Rule:", self.cb_fusion)
        l_br.addLayout(f_fus)
        left_lay.addWidget(c_br)

        # Stage 3: Post-Processing & ML Enhancement
        c_post, l_post = make_card("Stage 3: Image Post-Processing")
        self.lst_post = QListWidget()
        self.lst_post.setMaximumHeight(85)
        l_post.addWidget(self.lst_post)
        post_row = QHBoxLayout()
        self.cb_add_post = QComboBox()
        self.cb_add_post.addItems([
            "contrast_enhance",
            "richardson_lucy_clean",
            "adaptive_otsu",
            "cfar_2d_ca_os",
            "clutter_adaptive_np_threshold",
            "detect_targets",
        ])
        constrain_input(self.cb_add_post, 170, 240)
        btn_add_p = make_secondary_button("Add Post", "Append an image post-processing stage.", self._add_post)
        btn_rem_p = make_secondary_button("Remove", "Remove selected post-processing stage.", self._remove_post)
        post_row.addWidget(self.cb_add_post, 1)
        post_row.addWidget(btn_add_p)
        post_row.addWidget(btn_rem_p)
        l_post.addLayout(post_row)
        self.lbl_chain_guide = QLabel("")
        self.lbl_chain_guide.setWordWrap(True)
        self.lbl_chain_guide.setProperty("role", "muted")
        l_post.addWidget(self.lbl_chain_guide)
        left_lay.addWidget(c_post)
        left_lay.addStretch(1)

        c_log, l_log = make_card("Stage Trace, Validation & Fusion Output")
        self.txt_pipeline_log = QPlainTextEdit()
        self.txt_pipeline_log.setReadOnly(True)
        l_log.addWidget(self.txt_pipeline_log, 1)

        splitter.addWidget(make_scroll_column(left_w, min_width=380))
        splitter.addWidget(c_log)
        splitter.setSizes([480, 620])
        self.tabs_mode = QTabWidget()
        self.tabs_mode.addTab(self._build_chain_tab(on_chain_undo, on_chain_reset, on_chain_to_editor), "Guided chain")
        self.tabs_mode.addTab(splitter, "Editor")
        root.addWidget(self.tabs_mode, 1)

        self._loaded_pipeline: Optional[HybridPipeline] = None
        self._load_preset_into_editor(self.cb_presets.currentText())

    def _load_preset_into_editor(self, name: str) -> None:
        presets = _all_presets()
        if name not in presets:
            return
        self._set_pipeline(presets[name])

    def _set_pipeline(self, p: HybridPipeline) -> None:
        self._loaded_pipeline = p
        self.lst_stages.clear()
        for st in p.preprocess_stages:
            it = QListWidgetItem(f"{st.op_name} | {st.params}")
            it.setData(Qt.ItemDataRole.UserRole, st)
            self.lst_stages.addItem(it)
        self.lst_branches.clear()
        for br in p.reconstruction_branches:
            it = QListWidgetItem(f"{br.op_name} | {br.params}")
            it.setData(Qt.ItemDataRole.UserRole, br)
            self.lst_branches.addItem(it)
        self.lst_post.clear()
        for ps in p.postprocess_stages:
            it = QListWidgetItem(f"{ps.op_name} | {ps.params}")
            it.setData(Qt.ItemDataRole.UserRole, ps)
            self.lst_post.addItem(it)
        idx = self.cb_fusion.findText(p.fusion_method)
        if idx >= 0:
            self.cb_fusion.setCurrentIndex(idx)
        self._update_chain_guide()

    def current_pipeline(self) -> HybridPipeline:
        stages: list[PipelineStage] = []
        for i in range(self.lst_stages.count()):
            st = self.lst_stages.item(i).data(Qt.ItemDataRole.UserRole)
            if isinstance(st, PipelineStage):
                stages.append(st)
        branches: list[PipelineStage] = []
        for i in range(self.lst_branches.count()):
            br = self.lst_branches.item(i).data(Qt.ItemDataRole.UserRole)
            if isinstance(br, PipelineStage):
                branches.append(br)
        if not branches:
            branches = [PipelineStage("reconstruction", "das", {})]
        base_name = self.cb_presets.currentText() or (self._loaded_pipeline.name if self._loaded_pipeline else "Custom_Pipeline")
        post_stages: list[PipelineStage] = []
        for i in range(self.lst_post.count()):
            ps = self.lst_post.item(i).data(Qt.ItemDataRole.UserRole)
            if isinstance(ps, PipelineStage):
                post_stages.append(ps)
        fusion = "none" if len(branches) <= 1 else self.cb_fusion.currentText()
        return HybridPipeline(
            name=base_name,
            preprocess_stages=stages,
            reconstruction_branches=branches,
            fusion_method=fusion,  # type: ignore[arg-type]
            postprocess_stages=post_stages,
        )

    def _add_stage(self) -> None:
        sel = self.cb_add_stage.currentText()
        mapping = dict(_STAGE_MENU)
        if sel in self._registry:
            role = "clutter" if self._registry[sel].manifest.role == "preprocessing" else "preprocessing"
            mapping[sel] = PipelineStage(role, sel, {})
        st = mapping.get(sel)
        if st:
            it = QListWidgetItem(f"{st.op_name} | {st.params}")
            it.setData(Qt.ItemDataRole.UserRole, st)
            self.lst_stages.addItem(it)
            self._update_chain_guide()

    def _remove_stage(self) -> None:
        r = self.lst_stages.currentRow()
        if r >= 0:
            self.lst_stages.takeItem(r)
            self._update_chain_guide()

    def _add_branch(self) -> None:
        aid = self.cb_add_branch.currentText()
        br = PipelineStage("reconstruction", aid, {})
        it = QListWidgetItem(f"{br.op_name} | {br.params}")
        it.setData(Qt.ItemDataRole.UserRole, br)
        self.lst_branches.addItem(it)
        self._insert_ifft_stage(aid)
        self._update_chain_guide()

    def _remove_branch(self) -> None:
        if self.lst_branches.count() <= 1:
            return
        r = self.lst_branches.currentRow()
        if r >= 0:
            self.lst_branches.takeItem(r)
            self._update_chain_guide()

    def _add_post(self) -> None:
        op = self.cb_add_post.currentText()
        ps = PipelineStage("postprocessing", op, {})
        it = QListWidgetItem(f"{ps.op_name} | {ps.params}")
        it.setData(Qt.ItemDataRole.UserRole, ps)
        self.lst_post.addItem(it)
        self._update_chain_guide()

    def _remove_post(self) -> None:
        r = self.lst_post.currentRow()
        if r >= 0:
            self.lst_post.takeItem(r)
            self._update_chain_guide()

    def _insert_ifft_stage(self, aid: str) -> None:
        """Show the IFFT a time-domain branch needs as a real stage."""
        entry = self._registry.get(aid)
        if entry is None or entry.manifest.requires_domain != "time":
            return
        if any(st.op_name == "sparam_to_time" for st in self.current_pipeline().preprocess_stages):
            return
        st = PipelineStage("preprocessing", "sparam_to_time", {"mode": "bandpass", "pad_factor": 4, "keep_complex": True})
        it = QListWidgetItem(f"{st.op_name} (auto) | {st.params}")
        it.setData(Qt.ItemDataRole.UserRole, st)
        self.lst_stages.insertItem(0, it)

    def _update_chain_guide(self) -> None:
        p = self.current_pipeline()
        flow = " -> ".join(
            part for part in [
                f"Pre({', '.join(s.op_name for s in p.preprocess_stages)})" if p.preprocess_stages else "Raw data",
                f"Recon({' + '.join(b.op_name for b in p.reconstruction_branches)})",
                f"Post({', '.join(s.op_name for s in p.postprocess_stages)})" if p.postprocess_stages else "",
            ] if part
        )
        report = self._on_check(p) if self._on_check is not None else None
        if report is None:
            self.lbl_chain_guide.setText(f"{flow}\nLoad a dataset to check.")
            return
        head = "✓ Valid chain" if report.is_valid else "✗ Invalid chain"
        lines = [f"{head}: {flow}"] + [f"Error: {e}" for e in report.errors] + [f"Note: {w}" for w in report.warnings]
        self.lbl_chain_guide.setText("\n".join(lines))

    def refresh(self, ds: Any) -> None:
        """Disable multistatic-only presets on monostatic data and re-check the editor."""
        model = self.cb_presets.model()
        mono = ds is not None and not ds.is_multistatic
        multi = get_multistatic_presets()
        for i in range(self.cb_presets.count()):
            if self.cb_presets.itemText(i) in multi:
                model.item(i).setEnabled(not mono)
                model.item(i).setToolTip("Needs multistatic data; the loaded data is monostatic." if mono else "")
        self._update_chain_guide()

    # ---- Guided chain tab ----
    def _build_chain_tab(
        self, on_undo: Optional[Callable[[], None]], on_reset: Optional[Callable[[], None]],
        on_to_editor: Optional[Callable[[], None]],
    ) -> QWidget:
        tab = QWidget()
        lay = QHBoxLayout(tab)
        c_next, l_next = make_card("Next runnable step")
        self.lst_chain_options = QListWidget()
        self.lst_chain_options.itemDoubleClicked.connect(lambda *_: self._run_selected_step())
        l_next.addWidget(self.lst_chain_options)
        self.btn_chain_run = make_primary_button("Run Step", "Run the selected step.", self._run_selected_step)
        self.dataset_buttons.append(self.btn_chain_run)
        l_next.addLayout(right_aligned_row(self.btn_chain_run))
        c_done, l_done = make_card("Chain so far")
        self.lst_chain_steps = QListWidget()
        l_done.addWidget(self.lst_chain_steps)
        self.btn_chain_undo = make_secondary_button("Undo Step", "Remove the last step.", on_undo)
        self.btn_chain_reset = make_secondary_button("Start Over", "Restart from the active dataset.", on_reset)
        self.btn_chain_to_editor = make_secondary_button("Copy to Editor", "Turn this chain into a pipeline.", on_to_editor)
        l_done.addLayout(right_aligned_row(self.btn_chain_undo, self.btn_chain_reset, self.btn_chain_to_editor))
        lay.addWidget(c_next, 1)
        lay.addWidget(c_done, 1)
        return tab

    def _run_selected_step(self) -> None:
        item = self.lst_chain_options.currentItem()
        if item is not None and self._on_chain_run is not None and item.flags() & Qt.ItemFlag.ItemIsEnabled:
            self._on_chain_run(item.data(Qt.ItemDataRole.UserRole))

    def show_chain(self, options: list[Any], steps: list[str]) -> None:
        self.lst_chain_options.clear()
        for o in sorted(options, key=lambda o: (not o.enabled, {"transform": 0, "image": 1}.get(o.kind, 2))):
            it = QListWidgetItem(safe_text(f"[{o.kind}] {o.name}"))
            it.setData(Qt.ItemDataRole.UserRole, o.id)
            it.setToolTip(o.reason)
            if not o.enabled:
                it.setFlags(it.flags() & ~Qt.ItemFlag.ItemIsEnabled)
            self.lst_chain_options.addItem(it)
        self.lst_chain_steps.clear()
        self.lst_chain_steps.addItems(steps)

    def set_pipeline(self, p: HybridPipeline) -> None:
        self._set_pipeline(p)
        self.tabs_mode.setCurrentIndex(1)

    def _on_load_file(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "Load Pipeline YAML/JSON", start_dir("open"), "YAML/JSON (*.yaml *.yml *.json)")
        remember_dir("open", path)
        if not path:
            return
        try:
            p = load_pipeline(path)
            self._set_pipeline(p)
            self.txt_pipeline_log.setPlainText(f"Loaded pipeline '{p.name}' from {path}")
        except Exception as exc:  # noqa: BLE001
            self.txt_pipeline_log.setPlainText(f"Load failed: {exc}")
