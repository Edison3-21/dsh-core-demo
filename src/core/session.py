import threading
from typing import List, Dict, Callable
from src.core.event import SessionEvent

class Session:
    def __init__(self):
        self._events: List[SessionEvent] = []
        self._lock = threading.Lock()
        self._listeners: List[Callable[[SessionEvent], None]] = []

    def append(self, event: SessionEvent) -> None:
        with self._lock:
            self._events.append(event)
            for listener in self._listeners:
                listener(event)

    def derive_messages(self) -> List[Dict[str, str]]:
        with self._lock:
            messages = []
            for event in self._events:
                if event.type in ("user/message", "assistant/message"):
                    messages.append({
                        "role": event.data["role"],
                        "content": event.data["content"]
                    })
            return messages

    def take_snapshot(self) -> List[SessionEvent]:
        with self._lock:
            return list(self._events)

    def subscribe(self, listener: Callable[[SessionEvent], None]):
        self._listeners.append(listener)