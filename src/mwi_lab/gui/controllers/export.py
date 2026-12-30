"""Dataset / image / bundle export, report builder, batch run and the pytest runner.

Mixin for ``MWILabMainWindow``: ``self`` is the main window, so handlers use its panels,
``self.state`` / ``self.dataset`` and ``self._run_async`` directly. Signal wiring stays in app.py.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any
import subprocess
import sys

from PySide6.QtWidgets import QFileDialog, QMessageBox

from mwi_lab.gui.error_box import show_problem
from mwi_lab.gui.paths import remember_dir, start_dir, start_path
from mwi_lab.experiments.batch import run_batch
from mwi_lab.export.writers import export_dataset, export_reconstruction_bundle, export_reconstruction_output
from mwi_lab.io.loader import is_touchstone_path, load_dataset
from mwi_lab.preprocessing.time_conversion import auto_time

from mwi_lab.gui.controllers._common import os_headless


class ExportController:
    """Dataset / image / bundle export, report builder, batch run and the pytest runner."""

    def _stale_note(self, folder: Any = None) -> str:
        """Warning text when the image is older than the data; also written into the report in `folder`."""
        if not self.state.result_is_stale():
            return ""
        note = "Warning: this image was made before the last change to the data. Run the algorithm again to update it."
        report = Path(folder) / "REPORT.md" if folder is not None else None
        if report is not None and report.is_file():
            report.write_text(f"> **{note}**\n\n" + report.read_text(encoding="utf-8"), encoding="utf-8")
        return "\n" + note

    # ---- Export, Report Builder, Batch-Run & Pytest Actions ----
    def _on_export_dataset(self) -> None:
        if self.dataset is None:
            if not os_headless():
                QMessageBox.information(self, "No Dataset", "Load or generate a dataset first.")
            return
        path, _ = QFileDialog.getSaveFileName(
            self,
            "Export Dataset",
            start_path("save", f"{self.dataset.name}.csv"),
            "CSV Signals (*.csv);;NumPy Archive (*.npz);;MATLAB (*.mat);;HDF5 (*.h5 *.hdf5)",
        )
        remember_dir("save", path)
        if not path:
            return
        try:
            out = export_dataset(self.dataset, path)
            self.export_panel.record_export_path(out, f"Exported dataset to:\n{out}")
        except Exception as exc:  # noqa: BLE001
            if not os_headless():
                show_problem(self, "Export Error", str(exc))

    def _on_export_image(self) -> None:
        if self.last_result is None:
            if not os_headless():
                QMessageBox.information(self, "Nothing to Export", "Run an algorithm or hybrid pipeline first.")
            return
        path, _ = QFileDialog.getSaveFileName(
            self,
            "Export Reconstruction Image / Plot",
            start_path("save", f"{self.last_result.algorithm_id}_image.png"),
            "PNG Image (*.png);;SVG Vector (*.svg);;PDF Document (*.pdf);;Interactive Plotly HTML (*.html);;Image Grid CSV (*.csv);;NumPy (*.npz);;MATLAB (*.mat);;HDF5 (*.h5)",
        )
        remember_dir("save", path)
        if not path:
            return
        try:
            scale = self.export_panel.cb_export_scale.currentText()
            dpi = int(self.export_panel.cb_export_dpi.currentText())
            out = export_reconstruction_output(self.last_result, path, scale=scale, dpi=dpi)
            self.export_panel.record_export_path(out, f"Exported reconstruction output ({scale}, {dpi} DPI) to:\n{out}{self._stale_note()}")
        except Exception as exc:  # noqa: BLE001
            if not os_headless():
                show_problem(self, "Export Error", str(exc))

    def _on_export_bundle(self) -> None:
        if self.last_result is None or self.dataset is None:
            if not os_headless():
                QMessageBox.information(self, "Nothing to Export", "Run an algorithm first.")
            return
        folder = QFileDialog.getExistingDirectory(self, "Select Export Directory", start_dir("save"))
        remember_dir("save", folder)
        if not folder:
            return
        out = export_reconstruction_bundle(self.last_result, self.last_metrics, self.dataset, folder)
        # Also save current marker table into the bundle
        df_m = self.marker_table.to_dataframe()
        if not df_m.empty:
            df_m.to_csv(Path(out) / "markers.csv", index=False)
        self.export_panel.record_export_path(out, f"Exported complete experiment bundle to:\n{out}{self._stale_note(out)}")

    def _on_export_lab_report(self) -> None:
        if self.dataset is None and self.last_result is None:
            if not os_headless():
                QMessageBox.information(self, "Nothing to Report", "Load a dataset or run an algorithm first.")
            return
        folder = QFileDialog.getExistingDirectory(self, "Select Lab Report Output Directory", start_dir("save"))
        remember_dir("save", folder)
        if not folder:
            return
        from mwi_lab.export.lab_report import generate_lab_report
        recs = list(getattr(self.experiment_mgr, "records", []))
        current = self.state.dataset_hash()
        matching = [r for r in recs if r.result.metadata.get("dataset_hash") == current]
        recs = (matching or recs)[-6:]  # other states are labelled as such in the report
        if recs:
            results = [r.result for r in recs]
            metrics_list = [r.metrics for r in recs]
        elif self.last_result is not None:
            results = [self.last_result]
            metrics_list = [self.last_metrics or {}]
        else:
            results, metrics_list = [], []
        dataset = self.dataset
        db_floor = self.algorithms_panel.sp_db_floor.value()

        def _task() -> Any:
            return generate_lab_report(
                dataset, results=results, metrics_list=metrics_list, output_dir=folder, db_floor=db_floor
            )

        def _done(paths: Any) -> None:
            html_p, pdf_p = paths
            self.export_panel.record_export_path(
                str(html_p),
                f"1-Click Lab Report generated:\n  HTML: {html_p}\n  PDF:  {pdf_p}",
            )

        self._run_async(_task, _done, "Building lab report...", guard_dataset=False)

    def _on_picture_report(self, folder: str = "") -> None:
        """One press: the picture in view with everything said about it (`export/lab_report.py`)."""
        result = self.algorithms_panel._last_result
        if result is None or self.dataset is None:
            self.state.status_message.emit("Make a picture first.")
            return
        if not folder:
            folder = QFileDialog.getExistingDirectory(self, "Folder for the report", start_dir("save"))
            remember_dir("save", folder)
        if not folder:
            return
        from mwi_lab.export.lab_report import generate_lab_report

        dataset, db_floor = self.dataset, self.algorithms_panel.sp_db_floor.value()

        def _task() -> Any:
            return generate_lab_report(dataset, results=[result], output_dir=folder, db_floor=db_floor,
                                       title="MWI Lab — Picture report")

        def _done(paths: Any) -> None:
            self.export_panel.record_export_path(str(paths[0]), f"Report written:\n  HTML: {paths[0]}\n  PDF:  {paths[1]}")
            self.state.status_message.emit(f"Report written to {paths[0]}")

        self._run_async(_task, _done, "Writing the report...", trigger_widgets=[self.algorithms_panel.btn_report])

    def _on_build_report(self) -> None:
        if self.last_result is None or self.dataset is None:
            if not os_headless():
                QMessageBox.information(self, "Nothing to Report", "Run an algorithm first.")
            return
        folder = QFileDialog.getExistingDirectory(self, "Select Report Output Directory", start_dir("save"))
        remember_dir("save", folder)
        if not folder:
            return
        out = export_reconstruction_bundle(self.last_result, self.last_metrics, self.dataset, folder)
        df_m = self.marker_table.to_dataframe()
        if not df_m.empty:
            df_m.to_csv(Path(out) / "markers.csv", index=False)
            md_p = Path(out) / "REPORT.md"
            md_txt = md_p.read_text(encoding="utf-8")
            cols = [str(c) for c in df_m.columns]
            header = "| " + " | ".join(cols) + " |"
            sep = "|" + "|".join("---" for _ in cols) + "|"
            rows_md = [
                "| " + " | ".join(str(v) for v in row) + " |"
                for row in df_m.itertuples(index=False, name=None)
            ]
            md_txt += "\n\n## Curve Markers\n\n" + "\n".join([header, sep, *rows_md])
            md_p.write_text(md_txt, encoding="utf-8")
        # Generate consolidated PDF report figure
        pdf_path = Path(out) / "REPORT.pdf"
        export_reconstruction_output(
            self.last_result,
            pdf_path,
            scale=self.export_panel.cb_export_scale.currentText(),
            dpi=int(self.export_panel.cb_export_dpi.currentText()),
        )
        self.export_panel.record_export_path(out, f"Built REPORT.md + REPORT.pdf + bundle in:\n{out}{self._stale_note(out)}")

    def _on_batch_run_folder(self) -> None:
        folder = QFileDialog.getExistingDirectory(self, "Select Folder of Measurement Files for Batch Run", start_dir("open"))
        remember_dir("open", folder)
        if not folder:
            return
        in_dir = Path(folder)
        files = sorted(
            p for p in in_dir.iterdir()
            if p.is_file() and (is_touchstone_path(p) or p.suffix.lower() in (".npz", ".mat", ".h5", ".hdf5"))
        )
        if not files:
            if not os_headless():
                QMessageBox.information(self, "No Files", "No Touchstone/NPZ/MAT/HDF5 files found in that folder.")
            return
        aid = self._selected_algo_id()
        domain = self._current_domain()
        ctx = dict(self.context_flags)

        positions = self.dataset.antenna_positions if self.dataset is not None else None

        def _run_file(ds: Any) -> tuple[Any, dict[str, Any]]:
            if self.registry[aid].manifest.requires_domain == "time" and ds.time_signals is None and ds.n_freq >= 2:
                ds = auto_time(ds)
            rec = self.experiment_mgr.run_and_record(ds, domain, aid, context=ctx, prepare=None)  # other files: no medium set
            return rec.result, {"background_er": ds.permittivity_bg, **rec.metrics}

        def _task() -> tuple[str, list[dict[str, Any]]]:
            import pandas as pd

            rows = run_batch(files, load_dataset, _run_file, positions)
            out_csv = in_dir / f"batch_{aid}_summary.csv"
            pd.DataFrame(rows).to_csv(out_csv, index=False)
            return str(out_csv), rows

        def _done(out: tuple[str, list[dict[str, Any]]]) -> None:
            out_csv, rows = out
            skipped = [r for r in rows if r["status"] != "ok"]
            text = f"Batch run: {len(rows) - len(skipped)} of {len(rows)} files imaged.\nSummary: {out_csv}"
            text += "".join(f"\n  {r['file']}: {r['status']}" for r in skipped)
            self.export_panel.record_export_path(out_csv, text)

        self._run_async(
            _task,
            _done,
            f"Batch-running {aid} over {len(files)} files...",
            trigger_widgets=[self.export_panel.btn_batch],
            guard_dataset=False,
        )

    def _on_run_pytest(self) -> None:
        if getattr(sys, "frozen", False):  # there sys.executable is the app itself, not Python
            self.export_panel.txt_export_log.setPlainText(
                "The test suite is not part of the packaged app. Run it from the source folder."
            )
            return

        def _task() -> str:
            proc = subprocess.run(
                [sys.executable, "-m", "pytest", "-v"],
                capture_output=True,
                text=True,
                cwd=str(Path(__file__).resolve().parents[4]),  # gui/controllers/export.py -> project root
            )
            return f"Exit Code: {proc.returncode}\n\n{proc.stdout}\n{proc.stderr}"

        self._run_async(
            _task,
            lambda txt: self.export_panel.txt_export_log.setPlainText(txt),
            "Running pytest validation suite...",
            trigger_widgets=[self.export_panel.btn_pytest],
            guard_dataset=False,
        )
