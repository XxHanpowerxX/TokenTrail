# PyInstaller spec for tokentrail.exe (one file, console). Build on Windows: python build_exe.py
from PyInstaller.utils.hooks import collect_submodules

a = Analysis(
    ["tokentrail/__main__.py"],
    pathex=[".", "poc/src"],  # poc/src modules are imported by name
    hiddenimports=(
        collect_submodules("tokentrail") + collect_submodules("recovery") + collect_submodules("gguf")
        + ["e1_transcript", "e2_invert", "parse_state", "tt_common", "pytsk3"]
    ),
    datas=[("tokentrail/assets/logo.png", "tokentrail/assets")],  # the report's logo
    excludes=["matplotlib", "pandas", "scipy", "IPython", "pytest"],
)
pyz = PYZ(a.pure)
exe = EXE(
    pyz, a.scripts, a.binaries, a.datas,
    name="tokentrail",
    console=True,
    upx=False,
    icon="tokentrail/assets/tokentrail.ico",
)
