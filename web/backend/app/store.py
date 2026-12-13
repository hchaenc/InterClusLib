"""In-memory storage of data sets, runs and background jobs.

Everything lives in the server process and is lost on restart. That is enough for a single-user
app; a database can replace this module later without touching the routers.
"""
import threading
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Optional

from interClusLib import IntervalData

# The library uses warnings.catch_warnings and matplotlib's global state, neither of which is
# thread safe, so all library calls run one at a time.
compute_lock = threading.RLock()


def new_id(prefix):
    return f"{prefix}_{uuid.uuid4().hex[:10]}"


@dataclass
class Dataset:
    id: str
    name: str
    data: IntervalData
    # How the data were obtained, for the exported code: {"kind": "example", "name": ...},
    # {"kind": "file", "filename": ...}, plus "renames" and "steps" added on derived data sets.
    source: dict
    parent_id: Optional[str] = None
    steps: list = field(default_factory=list)
    reports: list = field(default_factory=list)
    created: float = field(default_factory=time.time)


@dataclass
class Run:
    id: str
    dataset_id: str
    algorithm: str
    params: dict
    labels: Any
    centroids: Any
    metrics: dict
    warnings: list
    elapsed: float
    distance_func: str
    is_similarity: bool
    extra: dict = field(default_factory=dict)
    created: float = field(default_factory=time.time)
    # The fitted model, for figures that need it (dendrogram, memberships, SOM maps).
    model: Any = None


@dataclass
class Job:
    id: str
    kind: str
    total: int
    done: int = 0
    status: str = "running"  # running, finished, cancelled, failed
    current: Optional[str] = None
    result: Any = None
    error: Optional[str] = None
    cancel: threading.Event = field(default_factory=threading.Event)
    created: float = field(default_factory=time.time)


class Store:
    def __init__(self):
        self.datasets: dict[str, Dataset] = {}
        self.runs: dict[str, Run] = {}
        self.jobs: dict[str, Job] = {}
        self._lock = threading.Lock()

    def add(self, table, obj):
        with self._lock:
            getattr(self, table)[obj.id] = obj
        return obj


store = Store()
