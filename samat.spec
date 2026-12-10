# PyInstaller spec for SAMAT: a onedir build (dist/SAMAT/ holding SAMAT.exe, or
# SAMAT on Linux, and _internal/) on Windows or Linux.
#
#   pyinstaller --noconfirm --clean samat.spec
#
# Windowed by default (no console for annotators). Set SAMAT_CONSOLE=1 for a
# console build that shows the errors and tracebacks of a broken build.
# The SAM3 weights are not bundled: each user downloads them, and the app asks
# for their folder when assets/sam3 next to the exe does not hold them.

import os
from pathlib import Path

import torchvision
from PyInstaller.utils.hooks import (
    collect_data_files,
    collect_submodules,
    copy_metadata,
)

ROOT = Path(SPECPATH)  # noqa: F821 (defined by PyInstaller)
CONSOLE = os.environ.get("SAMAT_CONSOLE") == "1"
# transformers and its dependencies check package metadata at import time.
METADATA_PACKAGES = (
    "transformers",
    "tokenizers",
    "huggingface_hub",
    "safetensors",
    "torch",
    "torchvision",
    "pillow",
    "numpy",
    "tqdm",
    "regex",
    "packaging",
    "filelock",
    "pyyaml",
)
# Development tools and backends SAMAT never uses (kept out if installed).
EXCLUDES = [
    "IPython",
    "ipykernel",
    "jupyter",
    "jupyterlab",
    "matplotlib",
    "notebook",
    "pytest",
    "tkinter",
    "tensorflow",
    "jax",
    "flax",
]


def torchvision_kernels():
    """torchvision loads its kernels with torch.ops.load_library, which
    PyInstaller does not detect (without them: "torchvision::nms does not
    exist"): _C_stable.pyd/.so and image_stable.pyd/.so."""
    folder = Path(torchvision.__file__).parent
    kernels = [
        (str(path), "torchvision")
        for path in folder.glob("*_stable.*")
        if path.suffix in (".pyd", ".so")
    ]
    if not kernels:
        raise SystemExit(f"No torchvision *_stable kernels found in {folder}")
    return kernels


datas = [
    (str(ROOT / "assets" / "configs"), "assets/configs"),  # see resource_path
    (str(ROOT / "LICENSE"), "."),
    *collect_data_files("transformers"),
]
for package in METADATA_PACKAGES:
    datas += copy_metadata(package)

a = Analysis(
    [str(ROOT / "src" / "__main__.py")],
    pathex=[str(ROOT)],
    binaries=torchvision_kernels(),
    datas=datas,
    hiddenimports=collect_submodules("src"),
    excludes=EXCLUDES,
    noarchive=False,
)
pyz = PYZ(a.pure)
exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="SAMAT",
    console=CONSOLE,
    upx=False,
)
coll = COLLECT(exe, a.binaries, a.datas, name="SAMAT", upx=False)
