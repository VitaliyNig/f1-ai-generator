"""Optional Windows file drops for the main window. No external Tk extensions."""

import os
from pathlib import Path


def register(root, callback):
    """Keep the original Tk procedure and pass all other messages to it."""
    if os.name != "nt":
        return False
    import ctypes as c
    from ctypes import wintypes as w

    root.update_idletasks()
    shell, controls, user = c.windll.shell32, c.windll.comctl32, c.windll.user32
    uint_ptr = c.c_size_t
    msg = (w.HWND, w.UINT, w.WPARAM, w.LPARAM)
    proc = c.WINFUNCTYPE(c.c_ssize_t, *msg, uint_ptr, uint_ptr)
    user.GetParent.argtypes = [w.HWND]
    user.GetParent.restype = w.HWND
    hwnd = user.GetParent(root.winfo_id()) or root.winfo_id()
    shell.DragAcceptFiles.argtypes = [w.HWND, w.BOOL]
    shell.DragAcceptFiles.restype = None
    shell.DragQueryFileW.argtypes = [w.HANDLE, w.UINT, w.LPWSTR, w.UINT]
    shell.DragQueryFileW.restype = w.UINT
    shell.DragFinish.argtypes = [w.HANDLE]
    shell.DragFinish.restype = None
    controls.DefSubclassProc.argtypes = list(msg)
    controls.DefSubclassProc.restype = c.c_ssize_t
    controls.SetWindowSubclass.argtypes = [w.HWND, proc, uint_ptr, uint_ptr]
    controls.SetWindowSubclass.restype = w.BOOL
    controls.RemoveWindowSubclass.argtypes = [w.HWND, proc, uint_ptr]
    controls.RemoveWindowSubclass.restype = w.BOOL

    @proc
    def receive(window, message, wp, lp, ident, data):
        if message == 0x0233:  # WM_DROPFILES
            try:
                count = shell.DragQueryFileW(wp, 0xFFFFFFFF, None, 0)
                size = shell.DragQueryFileW(wp, 0, None, 0)
                path = None
                if count == 1 and 0 < size < 32768:
                    name = c.create_unicode_buffer(size + 1)
                    if shell.DragQueryFileW(wp, 0, name, size + 1) == size:
                        path = Path(name.value)
                root.after_idle(callback, path)
            finally:
                shell.DragFinish(wp)
            return 0
        if message == 0x0082:  # WM_NCDESTROY
            controls.RemoveWindowSubclass(window, receive, ident)
        return controls.DefSubclassProc(window, message, wp, lp)

    if not controls.SetWindowSubclass(hwnd, receive, 1, 0):
        return False
    root._file_drop_handler = receive
    shell.DragAcceptFiles(hwnd, True)
    return True
