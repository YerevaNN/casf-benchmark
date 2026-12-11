"""Checksummed method-local work queues with leased SQLite state."""

from __future__ import annotations

import hashlib
import json
import os
import socket
import socketserver
import sqlite3
import threading
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from casf_benchmark.pilot.identity import file_sha256
from casf_benchmark.pilot.workload import load_workload, method_attempts

QUEUE_SCHEMA_VERSION = 2
METHODS = ("qwen_1p7b_fsq", "loqi")
LEGACY_CONFIG_HASH = hashlib.sha256(b"legacy-unbound-generator-config").hexdigest()


class QueueError(RuntimeError):
    """Queue manifests or mutable scheduler state are inconsistent."""


@dataclass(frozen=True)
class WorkItem:
    item_id: str
    method: str
    target_ordinal: int
    topology_id: str
    attempt_start: int
    attempt_stop: int
    config_hash: str
    batch_group: str
    row: dict[str, str]

    @property
    def n_attempts(self) -> int:
        return self.attempt_stop - self.attempt_start


def _canonical_json(payload: Any) -> bytes:
    return (json.dumps(payload, sort_keys=True, separators=(",", ":")) + "\n").encode()


def _atomic_write(path: Path, payload: bytes) -> None:
    temporary = path.with_name(f".{path.name}.tmp")
    temporary.write_bytes(payload)
    os.replace(temporary, path)


def _items_payload(
    rows: list[dict[str, str]],
    *,
    config_hashes: dict[str, str],
    optimization_ligand_ids: set[str],
    attempts_per_item: int | None,
) -> tuple[bytes, list[WorkItem]]:
    items: list[WorkItem] = []
    lines: list[bytes] = []
    for method in METHODS:
        for ordinal, row in enumerate(rows):
            count = method_attempts(row, method)
            if count == 0:
                continue
            chunk = count if attempts_per_item is None else attempts_per_item
            for start in range(0, count, chunk):
                stop = min(start + chunk, count)
                batch_group = (
                    "optimization"
                    if row["topology_id"] in optimization_ligand_ids
                    else ("production" if optimization_ligand_ids else "all")
                )
                item = WorkItem(
                    item_id=(
                        f"{method}:{ordinal}:{start}:{stop}:"
                        f"{config_hashes[method][:12]}"
                    ),
                    method=method,
                    target_ordinal=ordinal,
                    topology_id=row["topology_id"],
                    attempt_start=start,
                    attempt_stop=stop,
                    config_hash=config_hashes[method],
                    batch_group=batch_group,
                    row=dict(row),
                )
                items.append(item)
                lines.append(_canonical_json(asdict(item)))
    return b"".join(lines), items


def materialize_work_queues(
    workload_path: Path,
    queue_root: Path,
    *,
    config_hashes: dict[str, str] | None = None,
    optimization_ligand_ids: set[str] | None = None,
    attempts_per_item: int | None = None,
) -> dict[str, Any]:
    """Freeze disjoint method-local attempt ranges from one workload."""
    workload_path = Path(workload_path)
    rows = load_workload(workload_path)
    config_hashes = dict(config_hashes or {method: LEGACY_CONFIG_HASH for method in METHODS})
    if set(config_hashes) != set(METHODS) or any(
        len(value) != 64 or any(char not in "0123456789abcdef" for char in value)
        for value in config_hashes.values()
    ):
        raise QueueError("Queue materialization requires one lowercase SHA-256 per method")
    if attempts_per_item is not None and attempts_per_item < 1:
        raise QueueError("attempts_per_item must be positive")
    optimization_ligand_ids = set(optimization_ligand_ids or ())
    workload_ids = {row["topology_id"] for row in rows}
    missing = optimization_ligand_ids - workload_ids
    if missing:
        raise QueueError(
            f"Optimization group contains {len(missing)} ligand IDs outside the workload"
        )
    payload, items = _items_payload(
        rows,
        config_hashes=config_hashes,
        optimization_ligand_ids=optimization_ligand_ids,
        attempts_per_item=attempts_per_item,
    )
    items_sha = hashlib.sha256(payload).hexdigest()
    workload_sha = file_sha256(str(workload_path))
    summary = {
        "schema_version": QUEUE_SCHEMA_VERSION,
        "workload_path_recorded": str(workload_path),
        "workload_sha256": workload_sha,
        "items_file": "items.jsonl",
        "items_sha256": items_sha,
        "n_targets": len(rows),
        "n_items": len(items),
        "attempts_per_item": attempts_per_item,
        "config_hashes": config_hashes,
        "batch_groups": {
            group: {
                method: {
                    "items": sum(
                        item.method == method and item.batch_group == group for item in items
                    ),
                    "attempts": sum(
                        item.n_attempts
                        for item in items
                        if item.method == method and item.batch_group == group
                    ),
                }
                for method in METHODS
            }
            for group in sorted({item.batch_group for item in items})
        },
        "methods": {
            method: {
                "items": sum(item.method == method for item in items),
                "attempts": sum(
                    item.n_attempts for item in items if item.method == method
                ),
            }
            for method in METHODS
        },
    }
    queue_root = Path(queue_root)
    if queue_root.exists():
        existing = validate_queue_manifest(queue_root)
        if (
            existing["workload_sha256"] != workload_sha
            or existing["items_sha256"] != items_sha
        ):
            raise QueueError(f"Refusing to replace a different queue at {queue_root}")
        return existing
    partial = queue_root.with_name(queue_root.name + ".partial")
    if partial.exists():
        raise QueueError(f"Incomplete queue materialization exists: {partial}")
    partial.mkdir(parents=True)
    _atomic_write(partial / "items.jsonl", payload)
    _atomic_write(partial / "queue_manifest.json", _canonical_json(summary))
    os.replace(partial, queue_root)
    return summary


def validate_queue_manifest(queue_root: Path) -> dict[str, Any]:
    queue_root = Path(queue_root)
    manifest_path = queue_root / "queue_manifest.json"
    items_path = queue_root / "items.jsonl"
    try:
        manifest = json.loads(manifest_path.read_text())
    except (OSError, json.JSONDecodeError) as exc:
        raise QueueError(f"Unreadable queue manifest in {queue_root}") from exc
    if manifest.get("schema_version") != QUEUE_SCHEMA_VERSION:
        raise QueueError(f"Unsupported queue schema in {queue_root}")
    if not items_path.is_file() or file_sha256(str(items_path)) != manifest.get(
        "items_sha256"
    ):
        raise QueueError(f"Queue item checksum mismatch in {queue_root}")
    return manifest


def load_work_items(queue_root: Path) -> list[WorkItem]:
    manifest = validate_queue_manifest(queue_root)
    items = []
    with (Path(queue_root) / manifest["items_file"]).open() as handle:
        for line in handle:
            if not line.strip():
                continue
            payload = json.loads(line)
            items.append(WorkItem(**payload))
    if len(items) != int(manifest["n_items"]):
        raise QueueError("Queue item count does not match its manifest")
    validate_disjoint_ranges(items)
    return items


def validate_disjoint_ranges(items: list[WorkItem]) -> None:
    ranges: dict[tuple[str, str], list[tuple[int, int]]] = {}
    for item in items:
        if item.method not in METHODS:
            raise QueueError(f"Unknown method in queue: {item.method}")
        if len(item.config_hash) != 64 or not item.batch_group:
            raise QueueError(f"Missing config hash or batch group in {item.item_id}")
        if item.attempt_start < 0 or item.attempt_stop < item.attempt_start:
            raise QueueError(f"Invalid attempt range in {item.item_id}")
        ranges.setdefault((item.method, item.topology_id), []).append(
            (item.attempt_start, item.attempt_stop)
        )
    for identity, spans in ranges.items():
        previous_stop = 0
        for start, stop in sorted(spans):
            if start != previous_stop:
                raise QueueError(f"Gapped or overlapping attempt ranges for {identity}")
            previous_stop = stop
        representative = next(
            item for item in items if (item.method, item.topology_id) == identity
        )
        expected = method_attempts(representative.row, representative.method)
        if previous_stop != expected:
            raise QueueError(
                f"Attempt ranges for {identity} end at {previous_stop}, expected {expected}"
            )


class QueueState:
    """Transactional claim/completion state beside an immutable queue manifest."""

    def __init__(self, queue_root: Path):
        self.queue_root = Path(queue_root)
        self.manifest = validate_queue_manifest(self.queue_root)
        self.items = {item.item_id: item for item in load_work_items(self.queue_root)}
        self.database = self.queue_root / "queue_state.sqlite"
        self._initialize()

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.database, timeout=60)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA journal_mode=WAL")
        connection.execute("PRAGMA synchronous=FULL")
        return connection

    def _initialize(self) -> None:
        with self._connect() as connection:
            connection.executescript(
                """
                CREATE TABLE IF NOT EXISTS items (
                    item_id TEXT PRIMARY KEY,
                    method TEXT NOT NULL,
                    target_ordinal INTEGER NOT NULL,
                    topology_id TEXT NOT NULL,
                    attempt_start INTEGER NOT NULL,
                    attempt_stop INTEGER NOT NULL,
                    config_hash TEXT NOT NULL,
                    batch_group TEXT NOT NULL,
                    status TEXT NOT NULL CHECK(status IN ('pending','running','complete')),
                    worker_id TEXT,
                    lease_expires REAL,
                    shard_path TEXT,
                    shard_sha256 TEXT,
                    completed_at REAL
                );
                CREATE TABLE IF NOT EXISTS worker_roles (
                    worker_id TEXT PRIMARY KEY,
                    method TEXT NOT NULL,
                    changed_at REAL NOT NULL
                );
                CREATE TABLE IF NOT EXISTS events (
                    sequence INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp REAL NOT NULL,
                    event TEXT NOT NULL,
                    worker_id TEXT,
                    method TEXT,
                    payload_json TEXT NOT NULL
                );
                """
            )
            count = int(connection.execute("SELECT COUNT(*) FROM items").fetchone()[0])
            if count == 0:
                connection.executemany(
                    """INSERT INTO items
                       (item_id, method, target_ordinal, topology_id, attempt_start,
                        attempt_stop, config_hash, batch_group, status)
                       VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'pending')""",
                    [
                        (
                            item.item_id,
                            item.method,
                            item.target_ordinal,
                            item.topology_id,
                            item.attempt_start,
                            item.attempt_stop,
                            item.config_hash,
                            item.batch_group,
                        )
                        for item in self.items.values()
                    ],
                )
            elif count != len(self.items):
                raise QueueError("Queue database item count differs from immutable manifest")

    @staticmethod
    def _event(
        connection: sqlite3.Connection,
        event: str,
        *,
        worker_id: str | None = None,
        method: str | None = None,
        payload: dict[str, Any] | None = None,
    ) -> None:
        connection.execute(
            "INSERT INTO events(timestamp,event,worker_id,method,payload_json) VALUES(?,?,?,?,?)",
            (
                time.time(),
                event,
                worker_id,
                method,
                json.dumps(payload or {}, sort_keys=True),
            ),
        )

    def set_worker_role(
        self,
        worker_id: str,
        method: str,
        *,
        previous_model_unloaded: bool,
        next_model_validated: bool,
    ) -> None:
        if method not in METHODS:
            raise QueueError(f"Unknown worker method {method}")
        with self._connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            active = int(
                connection.execute(
                    "SELECT COUNT(*) FROM items WHERE worker_id=? AND status='running'",
                    (worker_id,),
                ).fetchone()[0]
            )
            if active:
                raise QueueError(f"Worker {worker_id} still owns {active} running items")
            row = connection.execute(
                "SELECT method FROM worker_roles WHERE worker_id=?", (worker_id,)
            ).fetchone()
            previous = row["method"] if row else None
            if previous is not None and previous != method:
                if not previous_model_unloaded or not next_model_validated:
                    raise QueueError("Role changes require unload and validation evidence")
            if previous is None and not next_model_validated:
                raise QueueError("Initial worker role requires model validation")
            connection.execute(
                """INSERT INTO worker_roles(worker_id,method,changed_at) VALUES(?,?,?)
                   ON CONFLICT(worker_id) DO UPDATE SET method=excluded.method,
                   changed_at=excluded.changed_at""",
                (worker_id, method, time.time()),
            )
            self._event(
                connection,
                "worker_role",
                worker_id=worker_id,
                method=method,
                payload={
                    "previous_method": previous,
                    "previous_model_unloaded": previous_model_unloaded,
                    "next_model_validated": next_model_validated,
                },
            )

    def claim(
        self,
        method: str,
        worker_id: str,
        *,
        limit: int = 1,
        lease_seconds: int = 3600,
        max_attempts: int | None = None,
        batch_group: str | None = None,
    ) -> list[WorkItem]:
        if (
            method not in METHODS
            or limit < 1
            or lease_seconds < 1
            or (max_attempts is not None and max_attempts < 1)
        ):
            raise QueueError("Invalid claim request")
        now = time.time()
        with self._connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            role = connection.execute(
                "SELECT method FROM worker_roles WHERE worker_id=?", (worker_id,)
            ).fetchone()
            if role is None or role["method"] != method:
                raise QueueError(f"Worker {worker_id} is not validated for {method}")
            expired = [
                row["item_id"]
                for row in connection.execute(
                    "SELECT item_id FROM items WHERE status='running' AND lease_expires<?",
                    (now,),
                )
            ]
            if expired:
                connection.executemany(
                    """UPDATE items SET status='pending',worker_id=NULL,lease_expires=NULL
                       WHERE item_id=?""",
                    [(item_id,) for item_id in expired],
                )
                self._event(connection, "leases_expired", payload={"items": expired})
            rows = connection.execute(
                """SELECT item_id FROM items WHERE method=? AND status='pending'
                   AND (? IS NULL OR batch_group=?)
                   ORDER BY target_ordinal,attempt_start LIMIT ?""",
                (method, batch_group, batch_group, limit),
            ).fetchall()
            item_ids = []
            attempts = 0
            for row in rows:
                item = self.items[row["item_id"]]
                if (
                    item_ids
                    and max_attempts is not None
                    and attempts + item.n_attempts > max_attempts
                ):
                    break
                item_ids.append(item.item_id)
                attempts += item.n_attempts
            connection.executemany(
                """UPDATE items SET status='running',worker_id=?,lease_expires=?
                   WHERE item_id=? AND status='pending'""",
                [(worker_id, now + lease_seconds, item_id) for item_id in item_ids],
            )
            if item_ids:
                self._event(
                    connection,
                    "claim",
                    worker_id=worker_id,
                    method=method,
                    payload={
                        "items": item_ids,
                        "lease_seconds": lease_seconds,
                        "batch_group": batch_group,
                    },
                )
        return [self.items[item_id] for item_id in item_ids]

    def heartbeat(self, worker_id: str, *, lease_seconds: int = 3600) -> int:
        with self._connect() as connection:
            cursor = connection.execute(
                """UPDATE items SET lease_expires=?
                   WHERE worker_id=? AND status='running'""",
                (time.time() + lease_seconds, worker_id),
            )
            return int(cursor.rowcount)

    def complete(
        self,
        item_ids: list[str],
        worker_id: str,
        *,
        shard_path: str,
        shard_sha256: str,
    ) -> None:
        if not item_ids or len(shard_sha256) != 64:
            raise QueueError("Completion requires items and a SHA-256")
        with self._connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            placeholders = ",".join("?" for _ in item_ids)
            rows = connection.execute(
                f"SELECT item_id,status,worker_id FROM items WHERE item_id IN ({placeholders})",
                item_ids,
            ).fetchall()
            if len(rows) != len(item_ids) or any(
                row["status"] != "running" or row["worker_id"] != worker_id
                for row in rows
            ):
                raise QueueError("Worker cannot complete unowned or non-running items")
            connection.executemany(
                """UPDATE items SET status='complete',lease_expires=NULL,
                   shard_path=?,shard_sha256=?,completed_at=? WHERE item_id=?""",
                [
                    (shard_path, shard_sha256, time.time(), item_id)
                    for item_id in item_ids
                ],
            )
            self._event(
                connection,
                "complete",
                worker_id=worker_id,
                payload={"items": item_ids, "shard_path": shard_path},
            )

    def release(self, worker_id: str, item_ids: list[str], reason: str) -> None:
        with self._connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            for item_id in item_ids:
                row = connection.execute(
                    "SELECT status,worker_id FROM items WHERE item_id=?", (item_id,)
                ).fetchone()
                if row is None or row["status"] != "running" or row["worker_id"] != worker_id:
                    raise QueueError(f"Cannot release unowned item {item_id}")
                connection.execute(
                    """UPDATE items SET status='pending',worker_id=NULL,lease_expires=NULL
                       WHERE item_id=?""",
                    (item_id,),
                )
            self._event(
                connection,
                "release",
                worker_id=worker_id,
                payload={"items": item_ids, "reason": reason},
            )

    def release_worker(self, worker_id: str, reason: str) -> list[str]:
        """Return every item owned by one stopped worker to the pending queue."""
        reason = reason.strip()
        if not worker_id or not reason:
            raise QueueError("Worker release requires a worker ID and reason")
        with self._connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            item_ids = [
                row["item_id"]
                for row in connection.execute(
                    """SELECT item_id FROM items
                       WHERE worker_id=? AND status='running'
                       ORDER BY target_ordinal,attempt_start""",
                    (worker_id,),
                )
            ]
            connection.execute(
                """UPDATE items SET status='pending',worker_id=NULL,lease_expires=NULL
                   WHERE worker_id=? AND status='running'""",
                (worker_id,),
            )
            self._event(
                connection,
                "worker_release",
                worker_id=worker_id,
                payload={"items": item_ids, "reason": reason},
            )
        return item_ids

    def method_with_pending(self, preferred: str) -> str | None:
        order = [preferred] + [method for method in METHODS if method != preferred]
        with self._connect() as connection:
            for method in order:
                count = int(
                    connection.execute(
                        "SELECT COUNT(*) FROM items WHERE method=? AND status='pending'",
                        (method,),
                    ).fetchone()[0]
                )
                if count:
                    return method
        return None

    def method_complete(self, method: str, *, batch_group: str | None = None) -> bool:
        if method not in METHODS:
            raise QueueError(f"Unknown method {method}")
        with self._connect() as connection:
            unfinished = int(
                connection.execute(
                    """SELECT COUNT(*) FROM items WHERE method=?
                       AND (? IS NULL OR batch_group=?) AND status!='complete'""",
                    (method, batch_group, batch_group),
                ).fetchone()[0]
            )
        return unfinished == 0

    def summary(self) -> dict[str, Any]:
        with self._connect() as connection:
            counts = {
                method: {
                    status: int(
                        connection.execute(
                            "SELECT COUNT(*) FROM items WHERE method=? AND status=?",
                            (method, status),
                        ).fetchone()[0]
                    )
                    for status in ("pending", "running", "complete")
                }
                for method in METHODS
            }
            completed_attempts = {
                method: int(
                    connection.execute(
                        """SELECT COALESCE(SUM(attempt_stop-attempt_start),0)
                           FROM items WHERE method=? AND status='complete'""",
                        (method,),
                    ).fetchone()[0]
                )
                for method in METHODS
            }
            group_counts = {
                group: {
                    method: {
                        status: int(
                            connection.execute(
                                """SELECT COUNT(*) FROM items
                                   WHERE batch_group=? AND method=? AND status=?""",
                                (group, method, status),
                            ).fetchone()[0]
                        )
                        for status in ("pending", "running", "complete")
                    }
                    for method in METHODS
                }
                for group in sorted(
                    row[0]
                    for row in connection.execute(
                        "SELECT DISTINCT batch_group FROM items"
                    )
                )
            }
        complete = all(
            counts[method]["pending"] == 0 and counts[method]["running"] == 0
            for method in METHODS
        )
        return {
            "queue_manifest_sha256": file_sha256(
                str(self.queue_root / "queue_manifest.json")
            ),
            "counts": counts,
            "completed_attempts": completed_attempts,
            "group_counts": group_counts,
            "complete": complete,
        }


class _QueueCoordinatorServer(socketserver.ThreadingUnixStreamServer):
    daemon_threads = True

    def __init__(self, socket_path: str, state: QueueState):
        self.state = state
        self.write_lock = threading.Lock()
        super().__init__(socket_path, _QueueCoordinatorHandler)


class _QueueCoordinatorHandler(socketserver.StreamRequestHandler):
    def handle(self) -> None:
        line = self.rfile.readline()
        try:
            request = json.loads(line)
            operation = str(request["operation"])
            args = list(request.get("args", []))
            kwargs = dict(request.get("kwargs", {}))
            allowed = {
                "set_worker_role",
                "claim",
                "heartbeat",
                "complete",
                "release",
                "release_worker",
                "method_with_pending",
                "method_complete",
                "summary",
            }
            if operation not in allowed:
                raise QueueError(f"Unsupported coordinator operation {operation!r}")
            state = self.server.state  # type: ignore[attr-defined]
            lock = self.server.write_lock  # type: ignore[attr-defined]
            with lock:
                result = getattr(state, operation)(*args, **kwargs)
            if operation == "claim":
                result = [asdict(item) for item in result]
            response = {"ok": True, "result": result}
        except Exception as exc:
            response = {
                "ok": False,
                "error_type": type(exc).__name__,
                "error": str(exc),
            }
        self.wfile.write(_canonical_json(response))


def serve_queue_coordinator(queue_root: Path, socket_path: Path) -> None:
    """Serve the only mutable queue-state writer over a node-local Unix socket."""
    socket_path = Path(socket_path)
    socket_path.parent.mkdir(parents=True, exist_ok=True)
    if socket_path.exists():
        try:
            with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as probe:
                probe.settimeout(0.5)
                probe.connect(str(socket_path))
        except OSError:
            socket_path.unlink()
        else:
            raise QueueError(f"A queue coordinator already owns {socket_path}")
    state = QueueState(queue_root)
    server = _QueueCoordinatorServer(str(socket_path), state)
    try:
        server.serve_forever(poll_interval=0.2)
    finally:
        server.server_close()
        if socket_path.exists():
            socket_path.unlink()


class QueueClient:
    """Read immutable queue items locally and mutate state only via coordinator."""

    def __init__(self, queue_root: Path, socket_path: Path):
        self.queue_root = Path(queue_root)
        self.socket_path = Path(socket_path)
        self.manifest = validate_queue_manifest(self.queue_root)
        self.items = {item.item_id: item for item in load_work_items(self.queue_root)}

    def _call(self, operation: str, *args: Any, **kwargs: Any) -> Any:
        request = _canonical_json(
            {"operation": operation, "args": args, "kwargs": kwargs}
        )
        try:
            with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as connection:
                connection.settimeout(65.0)
                connection.connect(str(self.socket_path))
                connection.sendall(request)
                connection.shutdown(socket.SHUT_WR)
                chunks = []
                while True:
                    chunk = connection.recv(1024 * 1024)
                    if not chunk:
                        break
                    chunks.append(chunk)
        except OSError as exc:
            raise QueueError(
                f"Queue coordinator is unavailable at {self.socket_path}: {exc}"
            ) from exc
        try:
            response = json.loads(b"".join(chunks))
        except json.JSONDecodeError as exc:
            raise QueueError("Queue coordinator returned invalid JSON") from exc
        if not response.get("ok"):
            raise QueueError(
                f"Coordinator {response.get('error_type')}: {response.get('error')}"
            )
        return response.get("result")

    def set_worker_role(self, *args: Any, **kwargs: Any) -> None:
        self._call("set_worker_role", *args, **kwargs)

    def claim(self, *args: Any, **kwargs: Any) -> list[WorkItem]:
        return [WorkItem(**item) for item in self._call("claim", *args, **kwargs)]

    def heartbeat(self, *args: Any, **kwargs: Any) -> int:
        return int(self._call("heartbeat", *args, **kwargs))

    def complete(self, *args: Any, **kwargs: Any) -> None:
        self._call("complete", *args, **kwargs)

    def release(self, *args: Any, **kwargs: Any) -> None:
        self._call("release", *args, **kwargs)

    def release_worker(self, *args: Any, **kwargs: Any) -> list[str]:
        return list(self._call("release_worker", *args, **kwargs))

    def method_with_pending(self, *args: Any, **kwargs: Any) -> str | None:
        return self._call("method_with_pending", *args, **kwargs)

    def method_complete(self, *args: Any, **kwargs: Any) -> bool:
        return bool(self._call("method_complete", *args, **kwargs))

    def summary(self) -> dict[str, Any]:
        return dict(self._call("summary"))


def open_queue(queue_root: Path) -> QueueState | QueueClient:
    socket_value = os.environ.get("CASF_QUEUE_COORDINATOR_SOCKET")
    if socket_value:
        return QueueClient(queue_root, Path(socket_value))
    return QueueState(queue_root)
