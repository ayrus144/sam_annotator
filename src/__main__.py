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
from src.config import AppConfig, ConfigError, is_frozen, load_config, resource_path
from src.core.dataset import Dataset, DatasetError

LAST_DATASET_KEY = "last_dataset"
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
    window.start()
    app.processEvents()
    start_model(window, cfg)  # importing torch takes seconds: after the window is up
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
    """Create the engine and worker; on failure keep the app usable without them.

    ``SAMAT_DEVICE=cpu`` forces the CPU.

    Args:
        window: The ``MainWindow``.
        cfg: Application settings.
    """
    try:
        from src.model.sam3_engine import Sam3Engine
        from src.model.worker import ModelWorker

        engine = Sam3Engine(
            cfg.model_dir,
            cfg.min_vram_gb,
            force_device=os.environ.get("SAMAT_DEVICE") or None,
        )
        window.attach_worker(ModelWorker(engine))
    except Exception as exc:  # a broken install
        log.exception("The model runtime could not be started")
        window.set_model_unavailable(f"The model runtime could not be started:\n{exc}")


if __name__ == "__main__":
    sys.exit(main())
