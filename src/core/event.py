from dataclasses import dataclass, field
from typing import Any, Dict
import time
import uuid

@dataclass
class SessionEvent:
    type: str
    data: Dict[str, Any]
    event_id: str = field(default_factory=lambda: str(uuid.uuid4())[:8])
    timestamp: float = field(default_factory=time.time)