"""Load the optional nonlinear solver only for a trajectory or a runtime check."""

from functools import cache
from pathlib import Path
import sys


@cache
def _windows_plugin(directory):
    import ctypes

    # Keep the handle alive. The native plugin search in the 3.8.2 wheel can
    # fail on non-ASCII paths. Use the same DLL from the imported wheel by
    # its absolute Unicode name, with dependencies from its folder or System32.
    plugin = directory / "libcasadi_nlpsol_ipopt.dll"
    if plugin.is_symlink() or not plugin.is_file():
        raise OSError("Missing IPOPT library in the CasADi installation")
    dll_load_dir, system32 = 0x100, 0x800
    return ctypes.CDLL(str(plugin), winmode=dll_load_dir | system32)


def ipopt():
    import casadi

    if sys.platform == "win32" and casadi.__version__ == "3.8.2":
        directory = Path(casadi.__file__).resolve(strict=True).parent
        if getattr(sys, "frozen", False) and directory != Path(sys._MEIPASS).resolve() / "casadi":
            raise ImportError("Unexpected CasADi directory in the Windows preview")
        _windows_plugin(directory)
    if not casadi.has_nlpsol("ipopt"):
        raise ImportError("The installed CasADi does not provide IPOPT")
    return casadi
