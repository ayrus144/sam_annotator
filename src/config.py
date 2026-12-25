"""Paths and the internal ``assets/configs/annotator.json`` (never shown in the GUI).

``resource_path`` resolves files bundled with the app (inside ``_MEIPASS`` when
frozen). ``app_dir`` is the folder of the exe (the repo root in development): the
SAM3 weights ship next to the exe, not inside the bundle.
"""

from __future__ import annotations

import json
import sys
from dataclasses import dataclass, field
from pathlib import Path

from .classes import ClassSet
from .core.ignore_artifact import (
    IgnoreArtifactRule,
    IgnoreArtifactRuleError,
    parse_rules,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
CONFIG_FOLDER = "assets/configs"
CONFIG_SECTIONS = {"model", "ignore_artifact", "defaults", "cleanup", "classes"}
# Files the SAM3 weights folder must hold (the HF ``facebook/sam3`` folder).
MODEL_FILES = (
    "config.json",
    "model.safetensors",
    "processor_config.json",
    "tokenizer.json",
)


class ConfigError(ValueError):
    """``annotator.json`` is missing or invalid."""


@dataclass(frozen=True)
class ClassConfig:
    """SAM3 settings for one class.

    Attributes:
        name: Class name.
        prompts: Text prompts whose detections are united into the class mask.
        det_threshold: Minimum detection score.
        mask_threshold: Mask probability threshold.
    """

    name: str
    prompts: list[str]
    det_threshold: float
    mask_threshold: float


@dataclass(frozen=True)
class AppConfig:
    """Validated application settings.

    Attributes:
        model_dir: Folder holding the SAM3 weights.
        min_vram_gb: GPUs with less memory fall back to the CPU.
        ignore_artifact_rules: The ignore-artifact rules (see
            ``core/ignore_artifact.py``); empty = none.
        det_threshold: Default detection score threshold.
        mask_threshold: Default mask probability threshold.
        small_area_below: Specks, conflict slivers and holes smaller than this
            are fixed automatically or suggested (0 = off; see ``cleanup.py``).
        classes: Per-class settings keyed by class name.
    """

    model_dir: Path
    min_vram_gb: float
    ignore_artifact_rules: list[IgnoreArtifactRule]
    det_threshold: float
    mask_threshold: float
    small_area_below: int
    classes: dict[str, ClassConfig] = field(default_factory=dict)


def load_config(classes: ClassSet, path: Path | None = None) -> AppConfig:
    """Read and validate the annotator config.

    Args:
        classes: The class set the config must match.
        path: Config file; defaults to the bundled ``annotator.json``.

    Returns:
        The validated settings.

    Raises:
        ConfigError: If the file cannot be read or is invalid.
    """
    path = Path(path or resource_path(f"{CONFIG_FOLDER}/annotator.json"))
    try:
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ConfigError(f"Cannot read {path}: {exc}") from exc
    return parse_config(raw, classes, path.parent)


def parse_config(raw: dict, classes: ClassSet, folder: Path | None = None) -> AppConfig:
    """Validate a parsed config object.

    Args:
        raw: The JSON object.
        classes: The class set the config must match.
        folder: Folder that ``mask_image`` paths are relative to; defaults to
            the bundled ``assets/configs``.

    Returns:
        The validated settings. Classes missing from the config get their name
        (underscores replaced by spaces) as the only prompt.

    Raises:
        ConfigError: On unknown sections or classes, or invalid values.
    """
    if not isinstance(raw, dict):
        raise ConfigError("annotator.json must contain an object")
    if unknown := set(raw) - CONFIG_SECTIONS:
        raise ConfigError(f"Unknown config sections: {sorted(unknown)}")
    sections = {
        name: raw.get(name, {}) for name in CONFIG_SECTIONS - {"ignore_artifact"}
    }
    if not all(isinstance(section, dict) for section in sections.values()):
        raise ConfigError("Config sections other than ignore_artifact must be objects")
    model, cleanup = sections["model"], sections["cleanup"]
    try:
        ignore_artifact_rules = parse_rules(
            raw.get("ignore_artifact", []), folder or resource_path(CONFIG_FOLDER)
        )
    except IgnoreArtifactRuleError as exc:
        raise ConfigError(f"ignore_artifact: {exc}") from exc

    model_dir = Path(model.get("dir", "assets/sam3"))
    if not model_dir.is_absolute():
        model_dir = app_dir() / model_dir
    defaults = sections["defaults"]
    det_threshold = _probability(defaults, "det_threshold", 0.4, "defaults.")
    mask_threshold = _probability(defaults, "mask_threshold", 0.5, "defaults.")
    return AppConfig(
        model_dir=model_dir,
        min_vram_gb=_number(model, "min_vram_gb", 6, low=0, where="model."),
        ignore_artifact_rules=ignore_artifact_rules,
        det_threshold=det_threshold,
        mask_threshold=mask_threshold,
        small_area_below=_count(cleanup, "small_area_below", 200, "cleanup."),
        classes=_parse_classes(
            sections["classes"], classes, det_threshold, mask_threshold
        ),
    )


def _parse_classes(
    raw: dict, classes: ClassSet, det_threshold: float, mask_threshold: float
) -> dict[str, ClassConfig]:
    """Validate the ``classes`` section, filling defaults for missing classes."""
    if unknown := set(raw) - set(classes.names):
        raise ConfigError(
            f"Config lists classes not in classes.json: {sorted(unknown)}"
        )
    per_class = {}
    for name in classes.names:
        entry = raw.get(name, {})
        where = f"classes.{name}."
        prompts = entry.get("prompts", [name.replace("_", " ")])
        if not _is_prompt_list(prompts):
            raise ConfigError(f"{where}prompts must be a non-empty list of strings")
        per_class[name] = ClassConfig(
            name=name,
            prompts=[p.strip() for p in prompts],
            det_threshold=_probability(entry, "det_threshold", det_threshold, where),
            mask_threshold=_probability(entry, "mask_threshold", mask_threshold, where),
        )
    return per_class


def _is_prompt_list(prompts) -> bool:
    """True for a non-empty list of non-blank strings."""
    return (
        isinstance(prompts, list)
        and bool(prompts)
        and all(isinstance(p, str) and p.strip() for p in prompts)
    )


def _probability(section: dict, key: str, default: float, where: str) -> float:
    """Read a number in ``[0, 1]``."""
    return _number(section, key, default, low=0.0, high=1.0, where=where)


def _count(section: dict, key: str, default: int, where: str) -> int:
    """Read a non-negative integer."""
    return _number(section, key, default, kind=int, low=0, where=where)


def _number(section: dict, key, default, kind=float, low=None, high=None, where=""):
    """Read a number of type ``kind`` within ``[low, high]`` (bounds optional)."""
    value = section.get(key, default)
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise ConfigError(f"{where}{key} must be a number, got {value!r}")
    if kind is int and int(value) != value:
        raise ConfigError(f"{where}{key} must be an integer, got {value!r}")
    value = kind(value)
    if (low is not None and value < low) or (high is not None and value > high):
        raise ConfigError(f"{where}{key}={value} is out of range [{low}, {high}]")
    return value


def model_dir_problem(model_dir: Path) -> str:
    """Check that a folder holds the SAM3 weights, without importing torch.

    Args:
        model_dir: The weights folder.

    Returns:
        A message for the user, or an empty string if the folder looks complete.
    """
    if not model_dir.is_dir():
        return f"The SAM3 model folder was not found:\n{model_dir}"
    missing = [name for name in MODEL_FILES if not (model_dir / name).is_file()]
    if missing:
        return (
            f"The SAM3 model folder is incomplete (missing {', '.join(missing)}):"
            f"\n{model_dir}"
        )
    return ""


def resource_path(relative: str | Path) -> Path:
    """Resolve a file bundled with the app.

    Args:
        relative: Path relative to the repo root (or the PyInstaller bundle).

    Returns:
        The absolute path.
    """
    base = Path(sys._MEIPASS) if is_frozen() else REPO_ROOT  # type: ignore[attr-defined]
    return base / relative


def app_dir() -> Path:
    """Return the exe folder when frozen, else the repo root."""
    return Path(sys.executable).resolve().parent if is_frozen() else REPO_ROOT


def is_frozen() -> bool:
    """Return True when running from a PyInstaller bundle."""
    return bool(getattr(sys, "frozen", False)) and hasattr(sys, "_MEIPASS")
