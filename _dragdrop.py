# -*- coding: utf-8 -*-
"""Windows 拖放支持（纯 ctypes，单文件，免依赖）。

给 tkinter 窗口挂上 WM_DROPFILES 处理：把文件拖进窗口，回调收到路径列表。
思路同 windnd（MIT），改成只走 Unicode 接口 + 严格指针类型，中文路径不乱码。

用法：
    import _dragdrop
    _dragdrop.hook_dropfiles(tk_root, on_drop)   # on_drop(paths: list[str])
"""
import ctypes
from ctypes import wintypes

WM_DROPFILES = 0x0233
GWL_WNDPROC = -4

_user32 = ctypes.windll.user32
_shell32 = ctypes.windll.shell32

_CallWindowProc = _user32.CallWindowProcW
_CallWindowProc.restype = wintypes.LPARAM
_CallWindowProc.argtypes = [wintypes.LPVOID, wintypes.HWND, wintypes.UINT,
                            wintypes.WPARAM, wintypes.LPARAM]

_SetWindowLong = _user32.SetWindowLongPtrW
_SetWindowLong.restype = ctypes.c_void_p
_SetWindowLong.argtypes = [wintypes.HWND, ctypes.c_int, ctypes.c_void_p]

_GetWindowLong = _user32.GetWindowLongPtrW
_GetWindowLong.restype = ctypes.c_void_p
_GetWindowLong.argtypes = [wintypes.HWND, ctypes.c_int]

_shell32.DragAcceptFiles.argtypes = [wintypes.HWND, wintypes.BOOL]
_shell32.DragQueryFileW.argtypes = [wintypes.HANDLE, wintypes.UINT,
                                    wintypes.LPWSTR, wintypes.UINT]
_shell32.DragQueryFileW.restype = wintypes.UINT

_WNDPROC = ctypes.WINFUNCTYPE(wintypes.LPARAM, wintypes.HWND, wintypes.UINT,
                              wintypes.WPARAM, wintypes.LPARAM)
_old_procs = {}      # hwnd -> 原 wndproc
_new_procs = {}      # hwnd -> 新 wndproc（保引用，防 GC 回收）


def _make_handler(func):
    def py_drop_func(hwnd, msg, wp, lp):
        if msg == WM_DROPFILES:
            try:
                n = _shell32.DragQueryFileW(wintypes.HANDLE(wp), 0xFFFFFFFF, None, 0)
                paths = []
                for i in range(n):
                    need = _shell32.DragQueryFileW(wintypes.HANDLE(wp), i, None, 0)
                    buf = ctypes.create_unicode_buffer(need + 1)
                    _shell32.DragQueryFileW(wintypes.HANDLE(wp), i, buf, need + 1)
                    if buf.value:
                        paths.append(buf.value)
                if paths:
                    func(paths)
            except Exception:
                pass
            finally:
                try:
                    _shell32.DragFinish(wintypes.HANDLE(wp))
                except Exception:
                    pass
        return _CallWindowProc(wintypes.LPVOID(_old_procs.get(hwnd, 0)),
                               hwnd, msg, wp, lp)
    return _WNDPROC(py_drop_func)


def hook_dropfiles(tkwindow, func):
    """把文件拖到窗口上松手 → func(路径列表) 被调用。返回是否挂上。"""
    hwnd = tkwindow.winfo_id()
    if hwnd in _old_procs:
        return False
    _shell32.DragAcceptFiles(wintypes.HWND(hwnd), True)
    old = _GetWindowLong(wintypes.HWND(hwnd), GWL_WNDPROC)
    proc = _make_handler(func)
    _old_procs[hwnd] = old or 0
    _new_procs[hwnd] = proc
    _SetWindowLong(wintypes.HWND(hwnd), GWL_WNDPROC,
                   ctypes.cast(proc, ctypes.c_void_p))
    return True
