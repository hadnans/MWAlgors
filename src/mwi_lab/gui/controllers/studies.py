"""Comparison, channel reduction, parameter optimization, the ML / DL lab and the recommender.

Mixin for ``MWILabMainWindow``: ``self`` is the main window, so handlers use its panels,
``self.state`` / ``self.dataset`` and ``self._run_async`` directly. Signal wiring stays in app.py.
"""

from __future__ import annotations

from typing import Any
import json

from PySide6.QtWidgets import QMessageBox

from mwi_lab.experiments.manager import run_channel_reduction_study
from mwi_lab.preprocessing.time_conversion import sparam_to_time
from mwi_lab.recommender.assistant import RecommenderQuery, recommend_algorithms

from mwi_lab.gui.controllers._common import os_headless


class StudiesController:
    """Comparison, channel reduction, parameter optimization, the ML / DL lab and the recommender."""

    # ---- Comparison & Channel Reduction Actions ----
    def _on_run_multi_compare(self) -> None:
        if self.dataset is None:
            if not os_headless():
                QMessageBox.information(self, "No Dataset", "Load or generate a dataset first.")
            return
        algos = self.comparison_panel.selected_multi_algorithms()
        if len(algos) < 2 or len(algos) > 5:
            if not os_headless():
                QMessageBox.warning(self, "Select 2–5 Algorithms", f"Please check between 2 and 5 algorithms (currently {len(algos)}).")
            return
        ds = self.dataset
        if ds.time_signals is None and ds.S is not None and ds.frequencies is not None:
            # Same step a single run takes, so the recorded images match the active data.
            ds = sparam_to_time(ds, mode="bandpass", pad_factor=4, window="hann", keep_complex=True)
            self._push_dataset_step(ds)
        domain = self._current_domain()
        ctx = dict(self.context_flags)
        algos = [a for a in algos if a in self.registry]

        def _task(task_context: Any = None) -> Any:
            return self.experiment_mgr.run_many(ds, domain, algos, context=ctx, task_context=task_context)

        def _done(out: Any) -> None:
            self.comparison_panel.btn_multi_cancel.setEnabled(False)
            recs = [rec for _, rec, _err in out if rec is not None]
            failed = [(aid, err) for aid, rec, err in out if rec is None]
            self.comparison_panel.refresh_history(self.experiment_mgr.records)
            self._comparison_done = True
            self.comparison_panel.show_multi_comparison(
                recs, db_floor=self.algorithms_panel.sp_db_floor.value(), failures=failed
            )
            msg = f"1-Click Comparison complete ({len(recs)} algorithms)."
            if failed:
                msg += f" Not run: {', '.join(a for a, _ in failed)}"
            self.state.status_message.emit(msg)

        self.comparison_panel.btn_multi_cancel.setEnabled(True)
        self._compare_task_id = self._run_async(
            _task,
            _done,
            f"Comparing {len(algos)} algorithms ({', '.join(algos)})...",
            trigger_widgets=[self.comparison_panel.btn_multi_cmp],
            guard_dataset=True,
        )

    def _on_cancel_multi_compare(self) -> None:
        if getattr(self, "_compare_task_id", None) is not None:
            self.tasks.cancel(self._compare_task_id)
            self.comparison_panel.btn_multi_cancel.setEnabled(False)

    def _on_compare_runs(self) -> None:
        df, warns = self.experiment_mgr.compare_records(self.experiment_mgr.records)
        self.comparison_panel.txt_comp_out.setPlainText(df.to_string(index=False) + "\n\nWarnings:\n" + "\n".join(warns))

    def _on_run_channel_reduction(self) -> None:
        if self.dataset is None or self.dataset.n_channels < 4:
            if not os_headless():
                QMessageBox.information(self, "Dataset Needed", "Load/generate a multi-channel dataset (>=4 channels) first.")
            return
        ds = self.dataset
        if ds.time_signals is None:
            ds = sparam_to_time(ds, mode="bandpass", pad_factor=8, keep_complex=True)
        domain = self._current_domain()
        n = ds.n_channels
        counts = sorted({n, max(4, n // 2), max(4, n // 4)}, reverse=True)

        def _task() -> Any:
            return run_channel_reduction_study(ds, domain, self.registry, ["das", "cf_das"], counts)

        def _done(df: Any) -> None:
            self.comparison_panel.txt_comp_out.setPlainText(df.to_string(index=False))
            self.comparison_panel.plot_channel_reduction(df)

        self._run_async(
            _task,
            _done,
            "Running Channel Reduction Study...",
            trigger_widgets=[self.comparison_panel.btn_cr],
            guard_dataset=True,
        )


    # ---- Parameter Optimization Actions ----
    def _on_run_opt(self) -> None:
        if self.dataset is None:
            if not os_headless():
                QMessageBox.information(self, "No Dataset", "Load or generate a dataset first.")
            return
        try:
            grid = json.loads(self.optimization_panel.ed_opt_grid.text())
        except Exception as exc:  # noqa: BLE001
            if not os_headless():
                QMessageBox.warning(self, "Invalid JSON", str(exc))
            return
        from mwi_lab.optimization.sweeps import run_parameter_sweep

        ds = self.dataset
        aid = self.optimization_panel.cb_opt_algo.currentText()
        if self.registry[aid].manifest.requires_domain == "time" and ds.time_signals is None:
            ds = sparam_to_time(ds, mode="bandpass", pad_factor=8, keep_complex=True)
        domain = self._current_domain()
        strat = self.optimization_panel.cb_opt_strat.currentText()
        self.optimization_panel.btn_stop.setEnabled(True)

        def _task() -> Any:
            return run_parameter_sweep(ds, domain, self.registry, aid, grid, strategy=strat)  # type: ignore[arg-type]

        def _done(out: Any) -> None:
            self.optimization_panel.btn_stop.setEnabled(False)
            df, best = out
            self.optimization_panel.show_results(aid, df, best, list(grid.keys()))

        self._active_opt_task_id = self._run_async(
            _task,
            _done,
            f"Optimizing {aid} ({strat})...",
            trigger_widgets=[self.optimization_panel.btn_opt],
            guard_dataset=True,
        )

    def _on_stop_opt(self) -> None:
        if self._active_opt_task_id is not None:
            self.tasks.cancel(self._active_opt_task_id)
            self.optimization_panel.btn_stop.setEnabled(False)

    def _on_apply_best_opt(self, algo_id: str, best_params: dict[str, Any]) -> None:
        idx = self.algorithms_panel.cb_algo.findData(algo_id)
        if idx >= 0:
            self.algorithms_panel.cb_algo.setCurrentIndex(idx)
            self._on_algo_changed()
            self.algorithms_panel.set_params_dict(best_params)
            self._jump_to_panel_name("algorithms")


    # ---- ML / DL Lab Actions ----
    def _on_run_ml_demo(self) -> None:
        if self.dataset is None:
            if not os_headless():
                QMessageBox.information(self, "No Dataset", "Load or generate a dataset first.")
            return
        import numpy as np
        from mwi_lab.algorithms.ml.lab import run_supervised_classifier, run_unsupervised_learning
        from mwi_lab.algorithms.signal.features import (
            extract_kpca_features,
            extract_pca_features,
            extract_statistical_features,
            wavelet_scattering_1d,
        )

        ds = self.dataset
        sig = ds.time_signals if ds.time_signals is not None else ds.get_channel_S()
        if sig is None:
            return
        feats = extract_statistical_features(sig)
        mode = self.mldl_panel.cb_ml_mode.currentText()

        if "IsolationForest" in mode:
            res = run_unsupervised_learning(feats, method="isolation_forest")
            _, pca = extract_pca_features(feats, n_components=min(3, feats.shape[0], feats.shape[1]))
            self.mldl_panel.txt_ml_out.setPlainText(
                f"Unsupervised Isolation Forest + PCA (leakage-free):\n"
                f"  Channel feature matrix: {feats.shape}\n"
                f"  Anomaly flags (-1 outlier, +1 normal): {res['labels'].tolist()}\n"
                f"  PCA explained variance ratio: {pca.explained_variance_ratio_.tolist()}"
            )
            evr = pca.explained_variance_ratio_
            self.mldl_panel.plot_series(np.arange(1, evr.size + 1), evr * 100.0, "PCA Variance %", "PCA Explained Variance", "Component", "% Variance")
        elif "KMeans" in mode:
            k_res = run_unsupervised_learning(feats, method="kmeans", n_clusters=min(2, feats.shape[0]))
            g_res = run_unsupervised_learning(feats, method="gmm", n_clusters=min(2, feats.shape[0]))
            self.mldl_panel.txt_ml_out.setPlainText(
                f"Unsupervised Clustering on Channel Features {feats.shape}:\n"
                f"  KMeans labels: {k_res['labels'].tolist()}\n"
                f"  GMM labels:    {g_res['labels'].tolist()}"
            )
            lbls = k_res["labels"].astype(float)
            self.mldl_panel.plot_series(np.arange(lbls.size), lbls, "KMeans Cluster", "Channel Cluster Assignment", "Channel", "Cluster")
        elif "Feature Spectrum" in mode:
            z_pca, pca = extract_pca_features(feats, n_components=min(4, feats.shape[0], feats.shape[1]))
            z_kpca, _ = extract_kpca_features(feats, n_components=min(4, feats.shape[0], feats.shape[1]))
            ws = wavelet_scattering_1d(np.abs(sig[0]))
            self.mldl_panel.txt_ml_out.setPlainText(
                f"Feature Extraction Summary:\n"
                f"  PCA shape: {z_pca.shape}, KPCA shape: {z_kpca.shape}\n"
                f"  1D Wavelet Scattering vector length (Ch 0): {ws.size}"
            )
            self.mldl_panel.plot_series(np.arange(ws.size), ws, "Wavelet Scattering", "1D Wavelet Scattering Coeffs (Ch 0)", "Index", "log(1+|S|)")
        elif "GroupShuffleSplit" in mode:
            if feats.shape[0] < 4:
                self.mldl_panel.txt_ml_out.setPlainText("Need at least 4 channels to demonstrate GroupShuffleSplit CV.")
                return
            y = np.array([1 if i % 2 == 0 else 0 for i in range(feats.shape[0])])
            groups = np.repeat(np.arange(max(2, feats.shape[0] // 2)), 2)[: feats.shape[0]]
            out = run_supervised_classifier(feats, y, groups, model_type="random_forest")
            self.mldl_panel.txt_ml_out.setPlainText(
                f"Leakage-Free Supervised Demo ({out.split_mode}, 0 shared groups):\n"
                f"  Train samples: {out.n_train} | Test samples: {out.n_test}\n"
                f"  Accuracy: {out.accuracy:.3f} | F1: {out.f1:.3f} | ROC AUC: {out.roc_auc}\n\n"
                f"{out.classification_report_text}"
            )
            self.mldl_panel.plot_series(
                np.arange(4),
                np.array([out.accuracy, out.precision, out.recall, out.f1], dtype=np.float64),
                "Metrics",
                "Supervised Group-Split Metrics",
                "Metric Index (Acc/Prec/Rec/F1)",
                "Score",
            )
        else:
            self.mldl_panel.txt_ml_out.setPlainText(
                "Optional extra dependency not installed in this CPU environment.\n"
                "Install with `pip install -e .[dl]` or use `notebooks/Colab_Engine_Bridge.ipynb`."
            )


    # ---- Recommender Actions ----
    def _on_recommend(self) -> None:
        q = RecommenderQuery(
            objective=self.recommender_panel.cb_obj.currentText(),  # type: ignore[arg-type]
            speed_priority=self.recommender_panel.cb_speed.currentText(),  # type: ignore[arg-type]
        )
        recs = recommend_algorithms(self.registry, self.dataset, q, context=self.context_flags)
        self.recommender_panel.set_recommendations(recs)
        if not recs:
            self.recommender_panel.txt_rec.setPlainText("No compatible algorithms for current dataset and objective.")
            return
        lines = [
            f"[{r.fit_score}] {r.name} ({r.algorithm_id}) — {r.compatibility_status}\n"
            f"  Why: {r.why_it_fits}\n  Needs: {r.requirements}\n  Limits: {r.limitations}"
            for r in recs
        ]
        self.recommender_panel.txt_rec.setPlainText("\n\n".join(lines))

    def _on_run_recommended(self, algo_id: str) -> None:
        idx = self.algorithms_panel.cb_algo.findData(algo_id)
        if idx >= 0:
            self.algorithms_panel.cb_algo.setCurrentIndex(idx)
            self._on_algo_changed()
            self._jump_to_panel_name("algorithms")
            if self.dataset is not None:
                self._on_run_algorithm()
