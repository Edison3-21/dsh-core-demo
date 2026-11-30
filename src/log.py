import os

from src.ui import paint

# 日志级别：debug 打印最多，info 只打印关键步骤，off 完全关闭
_LEVELS = {"debug": 10, "info": 20, "off": 100}
_level = _LEVELS.get(os.getenv("DSH_LOG", "info").lower(), _LEVELS["info"])


def set_log_level(level: str) -> None:
    """level 可选 debug / info / off。"""
    global _level
    level = level.lower()
    if level not in _LEVELS:
        raise ValueError("日志级别只能是 debug、info 或 off")
    _level = _LEVELS[level]


def log_enabled() -> bool:
    return _level < _LEVELS["off"]


def log(message: str = "", level: str = "info", color: str = None) -> None:
    """过程日志，关闭后不输出。最终答案和错误提示不走这里。"""
    if _LEVELS.get(level, 20) >= _level:
        print(paint(message, color) if color else message)
