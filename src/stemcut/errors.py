class StemcutError(Exception):
    """An error with a message meant for the user (no traceback needed)."""


def friendly_message(exc: BaseException) -> str:
    """Turn low-level engine errors into something actionable."""
    if isinstance(exc, StemcutError):
        return str(exc)
    msg = str(exc)
    low = msg.lower()
    if "out of memory" in low or isinstance(exc, MemoryError):
        return (
            "ran out of memory while separating. Try --device cpu, close other GPU apps, "
            "or split long files into shorter parts"
        )
    if "no kernel image" in low or "invalid device function" in low:
        return (
            "the installed PyTorch build does not support this GPU. "
            "Use --device cpu or install a PyTorch build that matches your GPU"
        )
    return (msg[:400] or exc.__class__.__name__).strip()
