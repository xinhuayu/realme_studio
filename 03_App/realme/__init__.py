"""RealMe."""
import os as _os

# When Windows refuses to load a DLL -- Device Guard or Smart App Control
# rejecting a locally built, unsigned engine library -- the loader shows a
# modal "Bad Image" box and the program waits until someone clicks OK; a
# launcher run unattended just hangs. Fail the load with an ordinary error
# instead (SEM_FAILCRITICALERRORS | SEM_NOOPENFILEERRORBOX), so the caller
# reports it and carries on.
if _os.name == "nt":
    try:
        import ctypes as _ctypes
        _kernel32 = _ctypes.windll.kernel32
        _kernel32.SetErrorMode(_kernel32.GetErrorMode() | 0x0001 | 0x8000)
    except Exception:
        pass
