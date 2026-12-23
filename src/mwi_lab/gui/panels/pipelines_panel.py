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
    QVBoxLayout,
    QWidget,
)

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
    HybridPipeline,
    PipelineStage,
    get_preset_pipelines,
    load_pipeline,
    save_pipeline,
)


class PipelinesPanel(QWidget):
    """Compose, reorder, validate, save/load, and execute sequential/parallel hybrid pipelines."""

    def __init__(
        self,
        on_validate: Callable[[], None],
        on_run: Callable[[], None],
        on_save: Callable[[], None],
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.dataset_buttons: list[QPushButton] = []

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
        for k in get_preset_pipelines():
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
        self.cb_add_stage.addItems([
            "frequency_window (kaiser)",
            "sparam_to_time (bandpass)",
            "time_background_subtraction (spatial_average)",
            "time_gate (bandpass)",
            "svd_clutter_removal",
            "hilbert_envelope",
        ])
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
        c_post, l_post = make_card("Stage 3: Post-Processing & ML Enhancement")
        self.lst_post = QListWidget()
        self.lst_post.setMaximumHeight(85)
        l_post.addWidget(self.lst_post)
        post_row = QHBoxLayout()
        self.cb_add_post = QComboBox()
        self.cb_add_post.addItems([
            "ml_contrast_enhancer",
            "richardson_lucy_clean",
            "adaptive_otsu",
            "cfar_2d_ca_os",
            "clutter_adaptive_np_threshold",
            "detect_targets",
        ])
        constrain_input(self.cb_add_post, 170, 240)
        btn_add_p = make_secondary_button("Add Post/ML", "Append an image post-processing or ML enhancement stage.", self._add_post)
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
        root.addWidget(splitter, 1)

        self._loaded_pipeline: Optional[HybridPipeline] = None
        self._load_preset_into_editor(self.cb_presets.currentText())

    def _load_preset_into_editor(self, name: str) -> None:
        presets = get_preset_pipelines()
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
        mapping = {
            "frequency_window (kaiser)": PipelineStage("preprocessing", "frequency_window", {"window": "kaiser"}),
            "sparam_to_time (bandpass)": PipelineStage("preprocessing", "sparam_to_time", {"mode": "bandpass", "pad_factor": 8}),
            "time_background_subtraction (spatial_average)": PipelineStage("clutter", "time_background_sub", {"mode": "spatial_average"}),
            "time_gate (bandpass)": PipelineStage("preprocessing", "time_gate", {"t_start_s": 0.5e-9, "t_stop_s": 4.5e-9}),
            "svd_clutter_removal": PipelineStage("clutter", "svd_clutter", {"n_clutter_components": 1}),
            "hilbert_envelope": PipelineStage("preprocessing", "hilbert_envelope", {}),
        }
        st = mapping.get(sel)
        if st:
            it = QListWidgetItem(f"{st.op_name} | {st.params}")
            it.setData(Qt.ItemDataRole.UserRole, st)
            self.lst_stages.addItem(it)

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

    def _update_chain_guide(self) -> None:
        stages = [self.lst_stages.item(i).data(Qt.ItemDataRole.UserRole) for i in range(self.lst_stages.count())]
        branches = [self.lst_branches.item(i).data(Qt.ItemDataRole.UserRole) for i in range(self.lst_branches.count())]
        posts = [self.lst_post.item(i).data(Qt.ItemDataRole.UserRole) for i in range(self.lst_post.count())]
        st_names = [s.op_name for s in stages if isinstance(s, PipelineStage)]
        br_names = [b.op_name for b in branches if isinstance(b, PipelineStage)]
        po_names = [p.op_name for p in posts if isinstance(p, PipelineStage)]
        time_algos = {"das", "dmas", "f_dmas", "cf_das", "gcf_das", "mvdr", "itdas"}
        needs_time = any(b in time_algos for b in br_names)
        has_ifft = "sparam_to_time" in st_names
        flow = " -> ".join(
            [p for p in [
                f"Pre({', '.join(st_names)})" if st_names else "Raw S(f)",
                f"Recon/Reg({' + '.join(br_names)})" if br_names else "No Recon",
                f"Post/ML({', '.join(po_names)})" if po_names else "",
            ] if p]
        )
        if needs_time and not has_ifft:
            self.lbl_chain_guide.setText(f"⚠ Guidance: {flow} — Add 'sparam_to_time' before time-domain beamformers (DAS/DMAS/CF-DAS).")
        else:
            self.lbl_chain_guide.setText(f"✓ Compatible Chain: {flow}")

    def _on_load_file(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "Load Pipeline YAML/JSON", "", "YAML/JSON (*.yaml *.yml *.json)")
        if not path:
            return
        try:
            p = load_pipeline(path)
            self._set_pipeline(p)
            self.txt_pipeline_log.setPlainText(f"Loaded pipeline '{p.name}' from {path}")
        except Exception as exc:  # noqa: BLE001
            self.txt_pipeline_log.setPlainText(f"Load failed: {exc}")
