import os
import sys

_COLORS = {
    "cyan": "36",
    "green": "32",
    "yellow": "33",
    "red": "31",
    "magenta": "35",
    "dim": "2",
    "bold": "1",
}


def _enable_ansi():
    # Windows 终端默认不解析 ANSI 颜色，需要手动打开
    if os.name != "nt":
        return
    try:
        import ctypes

        kernel32 = ctypes.windll.kernel32
        kernel32.SetConsoleMode(kernel32.GetStdHandle(-11), 7)
    except Exception:
        pass


_enable_ansi()
_COLOR_ON = sys.stdout.isatty() and not os.getenv("NO_COLOR")
ANSI_ON = _COLOR_ON


def paint(text, *styles):
    """给文字加颜色；输出被重定向时自动退化为纯文本。"""
    if not _COLOR_ON or not styles:
        return text
    codes = ";".join(_COLORS[s] for s in styles if s in _COLORS)
    return f"\033[{codes}m{text}\033[0m" if codes else text
