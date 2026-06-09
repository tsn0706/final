# -*- mode: python ; coding: utf-8 -*-
from PyInstaller.utils.hooks import collect_submodules

hiddenimports = ['engineio.async_drivers.threading']
hiddenimports += collect_submodules('flask_socketio')


a = Analysis(
    ['..\\launcher.py'],
    pathex=[],
    binaries=[('C:\\Users\\user\\Desktop\\tetrio_ai_web_runner_v56_7_cold_clear_strict_debug\\backend\\cold_clear\\cold_clear.dll', 'backend\\cold_clear')],
    datas=[('C:\\Users\\user\\Desktop\\tetrio_ai_web_runner_v56_7_cold_clear_strict_debug\\frontend', 'frontend')],
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=['torch', 'numpy', 'pandas', 'matplotlib'],
    noarchive=False,
    optimize=0,
)
pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    a.binaries,
    a.datas,
    [],
    name='Headtris',
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=True,
    upx_exclude=[],
    runtime_tmpdir=None,
    console=True,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
)
