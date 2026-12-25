"""SAMAT entry point: ``python -m src [dataset_folder]``."""

import os

# The weights load from a local folder with local_files_only=True, which makes
# no network request. This is a guard: should a library version ever try one,
# it fails at once instead of waiting for a timeout on an offline machine.
# Read by huggingface_hub at import time, so it is set before any import.
os.environ["HF_HUB_OFFLINE"] = "1"
# Console output in development is limited to SAMAT's own log lines: no download
# progress bars and no transformers notices (both read at import time).
os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
os.environ["TRANSFORMERS_VERBOSITY"] = "error"

import logging
import sys
import traceback
from pathlib import Path

from PyQt5.QtCore import QSettings, Qt
from PyQt5.QtWidgets import QApplication, QFileDialog, QMessageBox

from src.classes import ClassesError, ClassSet
from src.config import (
    AppConfig,
    ConfigError,
    is_frozen,
    load_config,
    model_dir_problem,
    resource_path,
)
from src.core.dataset import Dataset, DatasetError

LAST_DATASET_KEY = "last_dataset"
MODEL_DIR_KEY = "model_dir"
# Also accepted when the user picks the folder above the weights.
MODEL_SUBFOLDERS = (".", "sam3", "assets/sam3")
log = logging.getLogger("src")


def main() -> int:
    """Start the app: config, dataset, window, then the model in the background.

    Returns:
        The process exit code.
    """
    setup_output()
    sys.excepthook = exit_on_unexpected_error
    QApplication.setAttribute(Qt.AA_EnableHighDpiScaling, True)
    app = QApplication(sys.argv)
    app.setApplicationName("SAMAT")
    try:
        classes = ClassSet.load(resource_path("assets/configs/classes.json"))
        cfg = load_config(classes)
    except (ClassesError, ConfigError) as exc:
        QMessageBox.critical(
            None,
            "SAMAT cannot start",
            f"The application configuration is invalid:\n\n{exc}",
        )
        return 1

    dataset = open_dataset(sys.argv[1:])
    if dataset is None:
        return 0

    from src.ui.main_window import MainWindow

    try:
        window = MainWindow(dataset, classes, cfg)
    except (OSError, ValueError) as exc:
        QMessageBox.critical(None, "Cannot open dataset", f"{dataset.root}\n\n{exc}")
        return 1
    window.show()
    if not window.start():
        return 1
    app.processEvents()
    start_model(window, cfg)  # torch loads on the worker thread, after the window
    return app.exec_()


def setup_output() -> None:
    """Log to the console in development; log nothing in the built app.

    A windowed exe starts with ``sys.stdout``/``sys.stderr`` set to None, and
    anything written there (a library warning, a traceback) would raise, so
    they are pointed at ``os.devnull``.
    """
    if not is_frozen():
        logging.basicConfig(
            level=logging.WARNING,  # other libraries: warnings only
            format="%(asctime)s %(levelname)s %(name)s: %(message)s",
            datefmt="%H:%M:%S",
        )
        log.setLevel(logging.INFO)
        return
    if sys.stdout is None or sys.stderr is None:
        devnull = open(os.devnull, "w", encoding="utf-8")  # noqa: SIM115
        sys.stdout = sys.stdout or devnull
        sys.stderr = sys.stderr or devnull


def exit_on_unexpected_error(exc_type, exc, tb) -> None:
    """``sys.excepthook``: show the error, then exit without saving.

    Exiting keeps the data safe: the state on disk is the last one saved
    (on image switch, Ctrl+S or Mark complete), never a half-applied change.

    Args:
        exc_type: Type of the error.
        exc: The error.
        tb: Its traceback.
    """
    log.critical("Unexpected error", exc_info=(exc_type, exc, tb))
    if QApplication.instance() is not None:
        box = QMessageBox(
            QMessageBox.Critical,
            "SAMAT has to close",
            f"An unexpected error occurred:\n\n{exc_type.__name__}: {exc}\n\n"
            "Work saved before it (on image change, Ctrl+S or Mark complete) is "
            "kept; changes made after that are lost.",
        )
        box.setDetailedText("".join(traceback.format_exception(exc_type, exc, tb)))
        box.exec_()
    os._exit(1)


def open_dataset(argv: list[str]) -> Dataset | None:
    """Open the dataset given on the command line, or ask for a folder.

    Args:
        argv: Command-line arguments without the program name.

    Returns:
        The dataset, or None if the user cancelled or the folder is invalid.
    """
    paths = [arg for arg in argv if not arg.startswith("-")]
    if not paths:
        return choose_dataset(QSettings("SAMAT", "SAMAT"))
    try:
        return Dataset(Path(paths[0]))
    except DatasetError as exc:
        QMessageBox.critical(None, "Not a dataset folder", str(exc))
        return None


def choose_dataset(settings: QSettings) -> Dataset | None:
    """Ask for a dataset folder until a valid one is chosen or the user cancels.

    Args:
        settings: Remembers the last chosen folder.

    Returns:
        The dataset, or None if cancelled.
    """
    while True:
        folder = QFileDialog.getExistingDirectory(
            None,
            "Select the dataset folder (it contains 'images')",
            settings.value(LAST_DATASET_KEY, "", type=str),
            QFileDialog.ShowDirsOnly,
        )
        if not folder:
            return None
        try:
            dataset = Dataset(Path(folder))
        except DatasetError as exc:
            QMessageBox.warning(None, "Not a dataset folder", str(exc))
            continue
        settings.setValue(LAST_DATASET_KEY, folder)
        return dataset


def start_model(window, cfg: AppConfig) -> None:
    """Start the worker, which imports torch and loads SAM3 on its own thread.

    ``SAMAT_DEVICE=cpu`` forces the CPU. A broken install (e.g. a torch DLL
    that fails to load) is reported by the worker's ``load_failed`` signal and
    the app stays usable without the model.

    Args:
        window: The ``MainWindow``.
        cfg: Application settings.
    """
    from src.model.worker import ModelWorker  # no torch import

    model_dir = locate_model_dir(window, cfg.model_dir, QSettings("SAMAT", "SAMAT"))

    def make_engine():
        """Import torch and build the engine (runs on the worker thread)."""
        from src.model.sam3_engine import Sam3Engine

        return Sam3Engine(
            model_dir,
            cfg.min_vram_gb,
            force_device=os.environ.get("SAMAT_DEVICE") or None,
            ignore_artifact_rules=cfg.ignore_artifact_rules,
        )

    window.attach_worker(ModelWorker(make_engine))


def locate_model_dir(parent, configured: Path, settings: QSettings) -> Path:
    """Find the SAM3 weights folder, asking the user when it is not where expected.

    The weights ship separately from the app. The configured folder
    (``annotator.json`` ``model.dir``) is tried first, then the folder chosen on
    an earlier start. Otherwise a folder dialog opens at the configured folder
    until a complete folder is chosen or the user cancels.

    Args:
        parent: Parent widget of the dialogs.
        configured: The folder from ``annotator.json``.
        settings: Remembers the chosen folder.

    Returns:
        The folder to load the weights from. On cancel: ``configured``, so the
        engine reports what is missing and the app runs without the model.
    """
    remembered = settings.value(MODEL_DIR_KEY, "", type=str)
    candidates = [configured, Path(remembered)] if remembered else [configured]
    for folder in candidates:
        if not model_dir_problem(folder):
            return folder

    while True:
        chosen = QFileDialog.getExistingDirectory(
            parent,
            "Locate the SAM3 model folder (assets/sam3)",
            str(nearest_existing(configured)),
            QFileDialog.ShowDirsOnly,
        )
        if not chosen:
            return configured
        found = find_model_dir(Path(chosen))
        if found is None:
            QMessageBox.warning(
                parent, "Not a SAM3 model folder", model_dir_problem(Path(chosen))
            )
            continue
        settings.setValue(MODEL_DIR_KEY, str(found))
        return found


def find_model_dir(chosen: Path) -> Path | None:
    """Return the complete weights folder at or just below ``chosen``, if any.

    Args:
        chosen: The folder the user picked.

    Returns:
        The weights folder, or None.
    """
    for sub in MODEL_SUBFOLDERS:
        folder = (chosen / sub).resolve()
        if not model_dir_problem(folder):
            return folder
    return None


def nearest_existing(path: Path) -> Path:
    """Return ``path`` or its closest existing parent (a dialog's start folder).

    Args:
        path: A folder that may not exist.

    Returns:
        An existing folder.
    """
    while not path.exists() and path != path.parent:
        path = path.parent
    return path


if __name__ == "__main__":
    sys.exit(main())
