"""SQLite（WAL）持久化层：记忆、版本、分区、多归属、会话注入状态与审计日志。

约定：
- 所有用户可见写操作都经过 manager.py 的校验/脱敏/向量化后调用本层；
- 查询接口必须带 scope 过滤（manager 强制解析 scope 白名单）；
- 日志只保存查询哈希、记录 ID、耗时等元数据，不保存原始 query 文本与记忆正文。
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
import struct
import threading
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from .partitions import build_partition_profile, default_partition_templates, mean_vector
from .security import ValidationError


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")


def parse_utc(value: str | None) -> datetime | None:
    if not value:
        return None
    try:
        text = str(value).strip()
        if text.endswith("Z"):
            text = text[:-1] + "+00:00"
        parsed = datetime.fromisoformat(text)
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=timezone.utc)
        return parsed.astimezone(timezone.utc)
    except Exception:
        return None


def pack_embedding(vector: Sequence[float] | None) -> bytes | None:
    if not vector:
        return None
    return struct.pack(f"<{len(vector)}f", *[float(x) for x in vector])


def unpack_embedding(blob: bytes | None) -> list[float] | None:
    if not blob:
        return None
    if len(blob) % 4 != 0:
        return None
    return list(struct.unpack(f"<{len(blob) // 4}f", blob))


def content_hash(title: str, content: str) -> str:
    """精确去重/整合用的内容哈希（标题 + 正文，规范化空白与大小写）。"""
    normalized = " ".join(f"{title or ''}\n{content or ''}".split()).lower()
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


def query_hash(query: str) -> str:
    return hashlib.sha256(str(query or "").encode("utf-8")).hexdigest()[:24]


def _json_load(value: Any, default: Any) -> Any:
    if value is None or value == "":
        return default
    if isinstance(value, (list, dict)):
        return value
    try:
        return json.loads(value)
    except Exception:
        return default


def _json_dump(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), sort_keys=True)


SCHEMA = """
CREATE TABLE IF NOT EXISTS meta (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS partitions (
    id TEXT PRIMARY KEY,
    scope TEXT NOT NULL DEFAULT '*',
    name TEXT NOT NULL,
    description TEXT NOT NULL DEFAULT '',
    parent_id TEXT REFERENCES partitions(id) ON DELETE SET NULL,
    keywords TEXT NOT NULL DEFAULT '[]',
    routable INTEGER NOT NULL DEFAULT 1,
    is_system INTEGER NOT NULL DEFAULT 0,
    version INTEGER NOT NULL DEFAULT 1,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS memories (
    id TEXT PRIMARY KEY,
    scope TEXT NOT NULL,
    project TEXT NOT NULL,
    kind TEXT NOT NULL,
    title TEXT NOT NULL,
    content TEXT NOT NULL,
    summary TEXT NOT NULL DEFAULT '',
    tags TEXT NOT NULL DEFAULT '[]',
    entities TEXT NOT NULL DEFAULT '[]',
    files TEXT NOT NULL DEFAULT '[]',
    version_range TEXT NOT NULL DEFAULT '',
    error_codes TEXT NOT NULL DEFAULT '[]',
    source TEXT NOT NULL DEFAULT '{}',
    confidence REAL NOT NULL DEFAULT 0.6,
    status TEXT NOT NULL DEFAULT 'active',
    validation TEXT NOT NULL DEFAULT 'observation',
    content_hash TEXT NOT NULL,
    embedding BLOB,
    embedding_model TEXT NOT NULL DEFAULT '',
    token_estimate INTEGER NOT NULL DEFAULT 0,
    version INTEGER NOT NULL DEFAULT 1,
    session_id TEXT NOT NULL DEFAULT '',
    task_id TEXT NOT NULL DEFAULT '',
    metadata TEXT NOT NULL DEFAULT '{}',
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    last_accessed_at TEXT,
    access_count INTEGER NOT NULL DEFAULT 0
);
CREATE INDEX IF NOT EXISTS idx_memories_scope ON memories(scope, project, status);
CREATE INDEX IF NOT EXISTS idx_memories_hash ON memories(scope, project, content_hash);
CREATE INDEX IF NOT EXISTS idx_memories_session ON memories(scope, session_id);

CREATE TABLE IF NOT EXISTS memory_versions (
    memory_id TEXT NOT NULL,
    version INTEGER NOT NULL,
    title TEXT NOT NULL,
    content TEXT NOT NULL,
    summary TEXT NOT NULL DEFAULT '',
    tags TEXT NOT NULL DEFAULT '[]',
    entities TEXT NOT NULL DEFAULT '[]',
    files TEXT NOT NULL DEFAULT '[]',
    version_range TEXT NOT NULL DEFAULT '',
    error_codes TEXT NOT NULL DEFAULT '[]',
    source TEXT NOT NULL DEFAULT '{}',
    confidence REAL NOT NULL DEFAULT 0.6,
    status TEXT NOT NULL DEFAULT 'active',
    validation TEXT NOT NULL DEFAULT 'observation',
    content_hash TEXT NOT NULL,
    change_reason TEXT NOT NULL DEFAULT '',
    valid_from TEXT NOT NULL,
    valid_to TEXT,
    created_at TEXT NOT NULL,
    session_id TEXT NOT NULL DEFAULT '',
    task_id TEXT NOT NULL DEFAULT '',
    embedding_model TEXT NOT NULL DEFAULT '',
    PRIMARY KEY (memory_id, version)
);

CREATE TABLE IF NOT EXISTS memory_sources (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    memory_id TEXT NOT NULL,
    source TEXT NOT NULL,
    added_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_memory_sources_memory ON memory_sources(memory_id);

CREATE TABLE IF NOT EXISTS record_partitions (
    record_id TEXT NOT NULL,
    partition_id TEXT NOT NULL REFERENCES partitions(id) ON DELETE CASCADE,
    role TEXT NOT NULL CHECK(role IN ('primary', 'spill')),
    similarity REAL NOT NULL DEFAULT 0.0,
    spill_score REAL,
    residual_orthogonality REAL,
    created_at TEXT NOT NULL,
    PRIMARY KEY (record_id, partition_id)
);
CREATE INDEX IF NOT EXISTS idx_record_partitions_partition ON record_partitions(partition_id);

CREATE TABLE IF NOT EXISTS partition_centers (
    scope TEXT NOT NULL,
    project TEXT NOT NULL,
    partition_id TEXT NOT NULL REFERENCES partitions(id) ON DELETE CASCADE,
    center BLOB,
    member_count INTEGER NOT NULL DEFAULT 0,
    updated_at TEXT NOT NULL,
    PRIMARY KEY (scope, project, partition_id)
);

CREATE TABLE IF NOT EXISTS session_state (
    scope TEXT NOT NULL,
    session_id TEXT NOT NULL,
    task_id TEXT NOT NULL,
    seen_ids TEXT NOT NULL DEFAULT '[]',
    updated_at TEXT NOT NULL,
    PRIMARY KEY (scope, session_id, task_id)
);

CREATE TABLE IF NOT EXISTS record_links (
    from_record_id TEXT NOT NULL,
    to_record_id TEXT NOT NULL,
    relation TEXT NOT NULL,
    created_at TEXT NOT NULL,
    PRIMARY KEY (from_record_id, to_record_id, relation)
);

CREATE TABLE IF NOT EXISTS prefetch_cache (
    scope TEXT NOT NULL,
    project TEXT NOT NULL,
    query_hash TEXT NOT NULL,
    record_ids TEXT NOT NULL DEFAULT '[]',
    created_at TEXT NOT NULL,
    expires_at TEXT NOT NULL,
    PRIMARY KEY (scope, project, query_hash)
);

CREATE TABLE IF NOT EXISTS access_log (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts TEXT NOT NULL,
    scope TEXT NOT NULL,
    project TEXT NOT NULL,
    session_id TEXT NOT NULL DEFAULT '',
    task_id TEXT NOT NULL DEFAULT '',
    action TEXT NOT NULL,
    query_hash TEXT NOT NULL DEFAULT '',
    partition_ids TEXT NOT NULL DEFAULT '[]',
    record_ids TEXT NOT NULL DEFAULT '[]',
    latency_ms REAL NOT NULL DEFAULT 0.0,
    timings_ms TEXT NOT NULL DEFAULT '{}',
    token_estimate INTEGER NOT NULL DEFAULT 0,
    extra TEXT NOT NULL DEFAULT '{}'
);
CREATE INDEX IF NOT EXISTS idx_access_log_ts ON access_log(ts);
CREATE INDEX IF NOT EXISTS idx_access_log_action ON access_log(action, scope);

CREATE TABLE IF NOT EXISTS audit_log (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts TEXT NOT NULL,
    scope TEXT NOT NULL DEFAULT '',
    project TEXT NOT NULL DEFAULT '',
    actor TEXT NOT NULL DEFAULT 'system',
    action TEXT NOT NULL,
    memory_id TEXT NOT NULL DEFAULT '',
    detail TEXT NOT NULL DEFAULT '{}'
);
CREATE INDEX IF NOT EXISTS idx_audit_log_memory ON audit_log(memory_id);

CREATE TABLE IF NOT EXISTS tombstones (
    record_id TEXT PRIMARY KEY,
    scope TEXT NOT NULL,
    project TEXT NOT NULL,
    content_hash TEXT NOT NULL DEFAULT '',
    version INTEGER NOT NULL DEFAULT 0,
    reason TEXT NOT NULL DEFAULT '',
    actor TEXT NOT NULL DEFAULT 'system',
    deleted_at TEXT NOT NULL,
    cleanup_status TEXT NOT NULL DEFAULT 'pending',
    cleanup_detail TEXT NOT NULL DEFAULT '{}'
);
CREATE INDEX IF NOT EXISTS idx_tombstones_scope ON tombstones(scope, deleted_at);

CREATE TABLE IF NOT EXISTS idempotency_keys (
    scope TEXT NOT NULL,
    idem_key TEXT NOT NULL,
    memory_id TEXT NOT NULL,
    content_hash TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL,
    PRIMARY KEY (scope, idem_key)
);

CREATE TABLE IF NOT EXISTS maintenance_queue (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts TEXT NOT NULL,
    scope TEXT NOT NULL,
    project TEXT NOT NULL,
    session_id TEXT NOT NULL DEFAULT '',
    task TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'pending',
    detail TEXT NOT NULL DEFAULT '{}',
    updated_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_maintenance_status ON maintenance_queue(status, ts);
"""

INDEX_VERSION = "v1"


class StoreError(RuntimeError):
    pass


class MemoryStore:
    """SQLite 存储封装。同一实例可跨线程复用（内部加锁串行化）。"""

    def __init__(
        self,
        db_path: str | Path,
        seed_default_partitions: bool = True,
        default_scope: str | None = None,
    ) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.default_scope = default_scope
        self._lock = threading.RLock()
        self.conn = sqlite3.connect(str(self.db_path), check_same_thread=False, timeout=10.0)
        self.conn.row_factory = sqlite3.Row
        with self._lock:
            self.conn.execute("PRAGMA journal_mode=WAL")
            self.conn.execute("PRAGMA synchronous=NORMAL")
            self.conn.execute("PRAGMA busy_timeout=5000")
            self.conn.execute("PRAGMA foreign_keys=ON")
            self.conn.executescript(SCHEMA)
            # 轻量迁移：为旧库补齐 partitions.version / partitions.scope 列（新建库由 SCHEMA 直接带列）。
            cols = {row["name"] for row in self.conn.execute("PRAGMA table_info(partitions)").fetchall()}
            if "version" not in cols:
                self.conn.execute("ALTER TABLE partitions ADD COLUMN version INTEGER NOT NULL DEFAULT 1")
            if "scope" not in cols:
                self.conn.execute("ALTER TABLE partitions ADD COLUMN scope TEXT NOT NULL DEFAULT '*'")
                # 旧库没有 scope 归属：内置系统模板（含 auto_clusters 父分区）视为全局 '*'；
                # 既有用户分区优先按 record_partitions JOIN memories 的多数/最早 scope 推断
                # （多次打开时结果与首个 opener 的默认 scope 无关），无成员时回退默认 scope。
                legacy_default = self.default_scope or "default"
                legacy_ids = [
                    row["id"]
                    for row in self.conn.execute(
                        "SELECT id FROM partitions WHERE is_system=0"
                    ).fetchall()
                ]
                for pid in legacy_ids:
                    inferred = self.conn.execute(
                        """SELECT m.scope AS scope, COUNT(*) AS c, MIN(rp.created_at) AS first_at
                           FROM record_partitions rp JOIN memories m ON m.id = rp.record_id
                           WHERE rp.partition_id=?
                           GROUP BY m.scope
                           ORDER BY c DESC, first_at ASC, m.scope ASC
                           LIMIT 1""",
                        (pid,),
                    ).fetchone()
                    owner = inferred["scope"] if inferred and inferred["scope"] else legacy_default
                    self.conn.execute("UPDATE partitions SET scope=? WHERE id=?", (owner, pid))
            self.conn.execute(
                "INSERT OR IGNORE INTO meta(key, value) VALUES('index_version', ?)", (INDEX_VERSION,)
            )
            self.conn.commit()
            if seed_default_partitions:
                self.ensure_default_partitions()

    def close(self) -> None:
        with self._lock:
            try:
                self.conn.close()
            except Exception:
                pass

    def __enter__(self) -> "MemoryStore":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    # ---------- 事务与元数据 ----------

    def _execute(self, sql: str, params: Sequence[Any] = ()) -> sqlite3.Cursor:
        with self._lock:
            cur = self.conn.execute(sql, tuple(params))
            self.conn.commit()
            return cur

    def _executemany_commit(self, statements: list[tuple[str, Sequence[Any]]]) -> None:
        with self._lock:
            try:
                for sql, params in statements:
                    self.conn.execute(sql, tuple(params))
                self.conn.commit()
            except Exception:
                self.conn.rollback()
                raise

    def get_meta(self, key: str, default: str | None = None) -> str | None:
        with self._lock:
            row = self.conn.execute("SELECT value FROM meta WHERE key=?", (key,)).fetchone()
        return row["value"] if row else default

    def set_meta(self, key: str, value: str) -> None:
        self._execute(
            "INSERT INTO meta(key, value) VALUES(?, ?) ON CONFLICT(key) DO UPDATE SET value=excluded.value",
            (key, value),
        )

    # ---------- 分区 ----------

    def ensure_default_partitions(self) -> None:
        with self._lock:
            count = self.conn.execute("SELECT COUNT(*) AS c FROM partitions").fetchone()["c"]
            if count:
                return
            now = utc_now()
            for item in default_partition_templates():
                # 默认 21 个模板为全局系统分区（scope='*'），所有 scope 共享只读定义。
                self.conn.execute(
                    """INSERT OR IGNORE INTO partitions(id, scope, name, description, parent_id, keywords, routable, is_system, created_at, updated_at)
                       VALUES(?, '*', ?, ?, ?, ?, ?, ?, ?, ?)""",
                    (
                        item["id"],
                        item["name"],
                        item["description"],
                        item["parent_id"],
                        _json_dump(item["keywords"]),
                        int(item["routable"]),
                        int(item["is_system"]),
                        now,
                        now,
                    ),
                )
            self.conn.commit()

    def _partition_row(self, row: sqlite3.Row) -> dict[str, Any]:
        keys = set(row.keys())
        return {
            "id": row["id"],
            "scope": row["scope"] if "scope" in keys and row["scope"] is not None else "*",
            "name": row["name"],
            "description": row["description"],
            "parent_id": row["parent_id"],
            "keywords": _json_load(row["keywords"], []),
            "routable": bool(row["routable"]),
            "is_system": bool(row["is_system"]),
            "version": int(row["version"] if "version" in row.keys() and row["version"] is not None else 1),
            "created_at": row["created_at"],
            "updated_at": row["updated_at"],
        }

    def list_partitions(self, scope: str | None = None, include_global: bool = True) -> list[dict[str, Any]]:
        """列出分区。未传 scope 返回全部（内部/运维）；传 scope 仅返回该 scope 拥有及全局（'*'）分区。"""
        with self._lock:
            if scope is None:
                rows = self.conn.execute("SELECT * FROM partitions ORDER BY id").fetchall()
            elif include_global:
                rows = self.conn.execute(
                    "SELECT * FROM partitions WHERE scope=? OR scope='*' ORDER BY id", (scope,)
                ).fetchall()
            else:
                rows = self.conn.execute(
                    "SELECT * FROM partitions WHERE scope=? ORDER BY id", (scope,)
                ).fetchall()
        return [self._partition_row(row) for row in rows]

    def list_partition_ids(self) -> list[str]:
        """列出全部分区 ID（仅全局唯一 ID 生成/冲突检测等内部用途，不做 scope 过滤）。"""
        with self._lock:
            rows = self.conn.execute("SELECT id FROM partitions ORDER BY id").fetchall()
        return [row["id"] for row in rows]

    def list_all_partitions(self) -> list[dict[str, Any]]:
        """列出所有 scope 的分区（仅跨 scope ID 冲突检测等内部用途，不做 scope 过滤）。"""
        with self._lock:
            rows = self.conn.execute("SELECT * FROM partitions ORDER BY id").fetchall()
        return [self._partition_row(row) for row in rows]

    def get_partition(self, partition_id: str, scope: str | None = None) -> dict[str, Any] | None:
        """按 ID 取分区；传 scope 时仅在该 scope 可见（自身或全局 '*'）范围内查找。"""
        with self._lock:
            if scope is None:
                row = self.conn.execute("SELECT * FROM partitions WHERE id=?", (partition_id,)).fetchone()
            else:
                row = self.conn.execute(
                    "SELECT * FROM partitions WHERE id=? AND (scope=? OR scope='*')",
                    (partition_id, scope),
                ).fetchone()
        return self._partition_row(row) if row else None

    def create_partition(
        self,
        partition_id: str,
        name: str,
        description: str = "",
        parent_id: str | None = None,
        keywords: Sequence[str] = (),
        routable: bool = True,
        is_system: bool = False,
        scope: str = "*",
    ) -> dict[str, Any]:
        now = utc_now()
        self._execute(
            """INSERT INTO partitions(id, scope, name, description, parent_id, keywords, routable, is_system, created_at, updated_at)
               VALUES(?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                partition_id,
                scope,
                name,
                description,
                parent_id,
                _json_dump(list(keywords)),
                1 if routable else 0,
                1 if is_system else 0,
                now,
                now,
            ),
        )
        part = self.get_partition(partition_id)
        assert part is not None
        return part

    def update_partition(
        self,
        partition_id: str,
        fields: Mapping[str, Any],
        scope: str | None = None,
    ) -> dict[str, Any] | None:
        allowed = {"name", "description", "parent_id", "keywords", "routable", "is_system"}
        sets: list[str] = []
        params: list[Any] = []
        for key, value in fields.items():
            if key not in allowed:
                continue
            if key == "keywords":
                value = _json_dump(list(value))
            elif key in ("routable", "is_system"):
                value = 1 if value else 0
            sets.append(f"{key}=?")
            params.append(value)
        if not sets:
            return self.get_partition(partition_id, scope)
        # 分区结构/语义变更时递增版本号，便于路由与缓存回滚定位。
        sets.append("version=version+1")
        sets.append("updated_at=?")
        params.append(utc_now())
        where = "id=?"
        params.append(partition_id)
        if scope is not None:
            where += " AND scope=?"
            params.append(scope)
        self._execute(f"UPDATE partitions SET {', '.join(sets)} WHERE {where}", params)
        return self.get_partition(partition_id, scope)

    def delete_partition(self, partition_id: str, scope: str | None = None) -> None:
        if scope is None:
            self._execute("DELETE FROM partitions WHERE id=?", (partition_id,))
            return
        self._execute("DELETE FROM partitions WHERE id=? AND scope=?", (partition_id, scope))

    def count_partition_links(self, partition_id: str) -> int:
        with self._lock:
            row = self.conn.execute(
                "SELECT COUNT(*) AS c FROM record_partitions WHERE partition_id=?", (partition_id,)
            ).fetchone()
        return int(row["c"]) if row else 0

    def get_partition_centers(self, scope: str, project: str) -> dict[str, list[float]]:
        with self._lock:
            rows = self.conn.execute(
                "SELECT partition_id, center FROM partition_centers WHERE scope=? AND project=?",
                (scope, project),
            ).fetchall()
        centers: dict[str, list[float]] = {}
        for row in rows:
            vec = unpack_embedding(row["center"])
            if vec:
                centers[row["partition_id"]] = vec
        return centers

    def rebuild_partition_centers(
        self,
        scope: str,
        project: str,
        partition_ids: Iterable[str] | None = None,
    ) -> dict[str, int]:
        """重算分区中心 = 分区全部 active 成员（主 + spill）向量均值（L2 归一化）。"""
        wanted = set(partition_ids) if partition_ids is not None else None
        with self._lock:
            rows = self.conn.execute(
                """SELECT rp.partition_id AS partition_id, m.embedding AS embedding
                   FROM record_partitions rp JOIN memories m ON m.id = rp.record_id
                   WHERE m.scope=? AND m.project=? AND m.status='active' AND m.embedding IS NOT NULL""",
                (scope, project),
            ).fetchall()
            grouped: dict[str, list[list[float]]] = {}
            for row in rows:
                pid = row["partition_id"]
                if wanted is not None and pid not in wanted:
                    continue
                vec = unpack_embedding(row["embedding"])
                if vec:
                    grouped.setdefault(pid, []).append(vec)
            now = utc_now()
            if wanted is None:
                self.conn.execute("DELETE FROM partition_centers WHERE scope=? AND project=?", (scope, project))
                targets = list(grouped.keys())
            else:
                for pid in wanted:
                    self.conn.execute(
                        "DELETE FROM partition_centers WHERE scope=? AND project=? AND partition_id=?",
                        (scope, project, pid),
                    )
                targets = list(grouped.keys())
            counts: dict[str, int] = {}
            for pid in targets:
                vectors = grouped[pid]
                center = mean_vector(vectors)
                if center:
                    self.conn.execute(
                        """INSERT INTO partition_centers(scope, project, partition_id, center, member_count, updated_at)
                           VALUES(?, ?, ?, ?, ?, ?)""",
                        (scope, project, pid, pack_embedding(center), len(vectors), now),
                    )
                    counts[pid] = len(vectors)
            # 分区被删/清空时确保没有陈旧中心
            self.conn.execute(
                "DELETE FROM partition_centers WHERE scope=? AND project=? AND partition_id NOT IN (SELECT id FROM partitions)",
                (scope, project),
            )
            self.conn.commit()
        return counts

    def get_scope_projects(self) -> list[tuple[str, str]]:
        with self._lock:
            rows = self.conn.execute("SELECT DISTINCT scope, project FROM memories").fetchall()
        return [(row["scope"], row["project"]) for row in rows]

    def get_partition_profiles(self, scope: str, project: str) -> dict[str, dict[str, Any]]:
        """按 scope/project 聚合各分区的成员元数据（标签、实体、文件、错误码）。"""
        partitions = self.list_partitions(scope)
        with self._lock:
            rows = self.conn.execute(
                """SELECT rp.partition_id AS partition_id, m.tags AS tags, m.entities AS entities,
                          m.files AS files, m.error_codes AS error_codes
                   FROM record_partitions rp JOIN memories m ON m.id = rp.record_id
                   WHERE m.scope=? AND m.project=? AND m.status='active'""",
                (scope, project),
            ).fetchall()
        members: dict[str, list[dict[str, Any]]] = {}
        for row in rows:
            members.setdefault(row["partition_id"], []).append(
                {
                    "tags": _json_load(row["tags"], []),
                    "entities": _json_load(row["entities"], []),
                    "files": _json_load(row["files"], []),
                    "error_codes": _json_load(row["error_codes"], []),
                }
            )
        return {part["id"]: build_partition_profile(part, members.get(part["id"], [])) for part in partitions}

    def partition_member_counts(self, scope: str, project: str) -> dict[str, dict[str, int]]:
        """每个分区在给定 scope/project 下 active 成员的主/副归属计数。"""
        with self._lock:
            rows = self.conn.execute(
                """SELECT rp.partition_id AS partition_id, rp.role AS role, COUNT(*) AS c
                   FROM record_partitions rp JOIN memories m ON m.id = rp.record_id
                   WHERE m.scope=? AND m.project=? AND m.status='active'
                   GROUP BY rp.partition_id, rp.role""",
                (scope, project),
            ).fetchall()
        result: dict[str, dict[str, int]] = {}
        for row in rows:
            item = result.setdefault(row["partition_id"], {"primary": 0, "spill": 0, "total": 0})
            item[row["role"]] = item.get(row["role"], 0) + int(row["c"])
            item["total"] += int(row["c"])
        return result

    # ---------- 记录读写 ----------

    def insert_record(self, record: Mapping[str, Any], embedding: Sequence[float] | None, reason: str = "store") -> dict[str, Any]:
        now = utc_now()
        rid = str(record["id"])
        version = int(record.get("version", 1))
        source = dict(record.get("source") or {})
        params = (
            rid,
            record["scope"],
            record["project"],
            record["kind"],
            record["title"],
            record["content"],
            record.get("summary", ""),
            _json_dump(record.get("tags", [])),
            _json_dump(record.get("entities", [])),
            _json_dump(record.get("files", [])),
            record.get("version_range", ""),
            _json_dump(record.get("error_codes", [])),
            _json_dump(source),
            float(record.get("confidence", 0.6)),
            record.get("status", "active"),
            record.get("validation", "observation"),
            record["content_hash"],
            pack_embedding(embedding),
            record.get("embedding_model", ""),
            int(record.get("token_estimate", 0)),
            version,
            record.get("session_id", ""),
            record.get("task_id", ""),
            _json_dump(record.get("metadata", {})),
            now,
            now,
        )
        with self._lock:
            try:
                self.conn.execute(
                    """INSERT INTO memories(id, scope, project, kind, title, content, summary, tags, entities, files,
                           version_range, error_codes, source, confidence, status, validation, content_hash, embedding,
                           embedding_model, token_estimate, version, session_id, task_id, metadata, created_at, updated_at)
                       VALUES(?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                    params,
                )
                self._insert_version_locked(record, version, valid_from=now, valid_to=None, change_reason=reason)
                self.conn.execute(
                    "INSERT INTO memory_sources(memory_id, source, added_at) VALUES(?, ?, ?)",
                    (rid, _json_dump(source), now),
                )
                self.conn.commit()
            except Exception:
                self.conn.rollback()
                raise
        result = self.get_record(rid)
        assert result is not None
        return result

    def _insert_version_locked(
        self,
        record: Mapping[str, Any],
        version: int,
        valid_from: str,
        valid_to: str | None,
        change_reason: str,
        created_at: str | None = None,
    ) -> None:
        self.conn.execute(
            """INSERT OR REPLACE INTO memory_versions(memory_id, version, title, content, summary, tags, entities, files,
                   version_range, error_codes, source, confidence, status, validation, content_hash, change_reason,
                   valid_from, valid_to, created_at, session_id, task_id, embedding_model)
               VALUES(?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                record["id"],
                int(version),
                record["title"],
                record["content"],
                record.get("summary", ""),
                _json_dump(record.get("tags", [])),
                _json_dump(record.get("entities", [])),
                _json_dump(record.get("files", [])),
                record.get("version_range", ""),
                _json_dump(record.get("error_codes", [])),
                _json_dump(record.get("source") or {}),
                float(record.get("confidence", 0.6)),
                record.get("status", "active"),
                record.get("validation", "observation"),
                record["content_hash"],
                change_reason,
                valid_from,
                valid_to,
                created_at or valid_from,
                record.get("session_id", ""),
                record.get("task_id", ""),
                record.get("embedding_model", ""),
            ),
        )

    def _raw_record(self, row: sqlite3.Row) -> dict[str, Any]:
        return {
            "id": row["id"],
            "scope": row["scope"],
            "project": row["project"],
            "kind": row["kind"],
            "title": row["title"],
            "content": row["content"],
            "summary": row["summary"],
            "tags": _json_load(row["tags"], []),
            "entities": _json_load(row["entities"], []),
            "files": _json_load(row["files"], []),
            "version_range": row["version_range"],
            "error_codes": _json_load(row["error_codes"], []),
            "source": _json_load(row["source"], {}),
            "confidence": float(row["confidence"]),
            "status": row["status"],
            "validation": row["validation"],
            "content_hash": row["content_hash"],
            "embedding_model": row["embedding_model"],
            "token_estimate": int(row["token_estimate"]),
            "version": int(row["version"]),
            "session_id": row["session_id"],
            "task_id": row["task_id"],
            "metadata": _json_load(row["metadata"], {}),
            "created_at": row["created_at"],
            "updated_at": row["updated_at"],
            "last_accessed_at": row["last_accessed_at"],
            "access_count": int(row["access_count"]),
            "has_embedding": row["embedding"] is not None,
        }

    def _attach_relations(self, record: dict[str, Any]) -> dict[str, Any]:
        rid = record["id"]
        with self._lock:
            src_rows = self.conn.execute(
                "SELECT source, added_at FROM memory_sources WHERE memory_id=? ORDER BY id", (rid,)
            ).fetchall()
            part_rows = self.conn.execute(
                """SELECT rp.partition_id AS partition_id, p.name AS name, rp.role AS role, rp.similarity AS similarity,
                          rp.spill_score AS spill_score, rp.residual_orthogonality AS residual_orthogonality
                   FROM record_partitions rp JOIN partitions p ON p.id = rp.partition_id
                   WHERE rp.record_id=? ORDER BY CASE rp.role WHEN 'primary' THEN 0 ELSE 1 END, rp.partition_id""",
                (rid,),
            ).fetchall()
            link_rows = self.conn.execute(
                """SELECT from_record_id, to_record_id, relation, created_at FROM record_links
                   WHERE from_record_id=? OR to_record_id=? ORDER BY created_at, relation""",
                (rid, rid),
            ).fetchall()
        sources: list[dict[str, Any]] = []
        seen_src: set[str] = set()
        for row in src_rows:
            src = _json_load(row["source"], {})
            key = _json_dump(src)
            if key not in seen_src:
                seen_src.add(key)
                item = dict(src)
                item["added_at"] = row["added_at"]
                sources.append(item)
        if not sources and record.get("source"):
            sources.append(dict(record["source"]))
        record["sources"] = sources
        record["partitions"] = [dict(row) for row in part_rows]
        primary = next((p for p in record["partitions"] if p["role"] == "primary"), None)
        record["primary_partition"] = primary["partition_id"] if primary else None
        record["primary_partition_name"] = primary["name"] if primary else None
        record["links"] = [
            {
                "from_record_id": row["from_record_id"],
                "to_record_id": row["to_record_id"],
                "relation": row["relation"],
                "created_at": row["created_at"],
            }
            for row in link_rows
        ]
        return record

    def get_record(
        self,
        record_id: str,
        scope: str | None = None,
        include_versions: bool = False,
    ) -> dict[str, Any] | None:
        sql = "SELECT * FROM memories WHERE id=? AND NOT EXISTS (SELECT 1 FROM tombstones t WHERE t.record_id=memories.id)"
        params: list[Any] = [record_id]
        if scope is not None:
            sql += " AND scope=?"
            params.append(scope)
        with self._lock:
            row = self.conn.execute(sql, params).fetchone()
        if not row:
            return None
        record = self._attach_relations(self._raw_record(row))
        if include_versions:
            record["versions"] = self.get_versions(record_id)
        return record

    def get_embedding(self, record_id: str, scope: str | None = None) -> list[float] | None:
        sql = "SELECT embedding FROM memories WHERE id=?"
        params: list[Any] = [record_id]
        if scope is not None:
            sql += " AND scope=?"
            params.append(scope)
        with self._lock:
            row = self.conn.execute(sql, params).fetchone()
        return unpack_embedding(row["embedding"]) if row else None

    def get_embeddings(self, record_ids: Iterable[str]) -> dict[str, list[float]]:
        ids = list(dict.fromkeys(record_ids))
        if not ids:
            return {}
        result: dict[str, list[float]] = {}
        with self._lock:
            for start in range(0, len(ids), 500):
                chunk = ids[start:start + 500]
                marks = ",".join("?" for _ in chunk)
                rows = self.conn.execute(
                    f"SELECT id, embedding FROM memories WHERE id IN ({marks})", chunk
                ).fetchall()
                for row in rows:
                    vec = unpack_embedding(row["embedding"])
                    if vec:
                        result[row["id"]] = vec
        return result

    def get_rowids(self, record_ids: Iterable[str]) -> dict[str, int]:
        """返回记录插入顺序（SQLite 隐式 rowid），用于确定性 tiebreak。"""
        ids = list(dict.fromkeys(record_ids))
        if not ids:
            return {}
        result: dict[str, int] = {}
        with self._lock:
            for start in range(0, len(ids), 500):
                chunk = ids[start:start + 500]
                marks = ",".join("?" for _ in chunk)
                rows = self.conn.execute(
                    f"SELECT id, rowid AS seq FROM memories WHERE id IN ({marks})", chunk
                ).fetchall()
                for row in rows:
                    result[row["id"]] = int(row["seq"])
        return result

    def get_versions(self, record_id: str) -> list[dict[str, Any]]:
        with self._lock:
            rows = self.conn.execute(
                "SELECT * FROM memory_versions WHERE memory_id=? ORDER BY version", (record_id,)
            ).fetchall()
        versions: list[dict[str, Any]] = []
        for row in rows:
            versions.append(
                {
                    "memory_id": row["memory_id"],
                    "version": int(row["version"]),
                    "title": row["title"],
                    "content": row["content"],
                    "summary": row["summary"],
                    "tags": _json_load(row["tags"], []),
                    "entities": _json_load(row["entities"], []),
                    "files": _json_load(row["files"], []),
                    "version_range": row["version_range"],
                    "error_codes": _json_load(row["error_codes"], []),
                    "source": _json_load(row["source"], {}),
                    "confidence": float(row["confidence"]),
                    "status": row["status"],
                    "validation": row["validation"],
                    "content_hash": row["content_hash"],
                    "change_reason": row["change_reason"],
                    "valid_from": row["valid_from"],
                    "valid_to": row["valid_to"],
                    "created_at": row["created_at"],
                    "session_id": row["session_id"],
                    "task_id": row["task_id"],
                }
            )
        return versions

    def update_record(
        self,
        record_id: str,
        fields: Mapping[str, Any],
        embedding: Sequence[float] | None = None,
        reason: str = "",
        new_source: Mapping[str, Any] | None = None,
        scope: str | None = None,
    ) -> dict[str, Any] | None:
        """原地更新并产生新版本；旧版本快照保留且标记 superseded。"""
        now = utc_now()
        with self._lock:
            sql = "SELECT * FROM memories WHERE id=?"
            params: list[Any] = [record_id]
            if scope is not None:
                sql += " AND scope=?"
                params.append(scope)
            row = self.conn.execute(sql, params).fetchone()
            if not row:
                return None
            current = self._raw_record(row)
            old_version = current["version"]
            merged = dict(current)
            merged.update(dict(fields))
            merged["version"] = old_version + 1
            merged["updated_at"] = now
            merged["source"] = dict(fields.get("source") or current.get("source") or {})
            merged["metadata"] = dict(fields.get("metadata") or current.get("metadata") or {})
            if new_source is not None:
                merged["source"] = dict(new_source)

            column_map = {
                "kind": merged["kind"],
                "title": merged["title"],
                "content": merged["content"],
                "summary": merged.get("summary", ""),
                "tags": _json_dump(merged.get("tags", [])),
                "entities": _json_dump(merged.get("entities", [])),
                "files": _json_dump(merged.get("files", [])),
                "version_range": merged.get("version_range", ""),
                "error_codes": _json_dump(merged.get("error_codes", [])),
                "source": _json_dump(merged.get("source", {})),
                "confidence": float(merged.get("confidence", 0.6)),
                "status": merged.get("status", "active"),
                "validation": merged.get("validation", "observation"),
                "content_hash": merged["content_hash"],
                "embedding_model": merged.get("embedding_model", ""),
                "token_estimate": int(merged.get("token_estimate", 0)),
                "version": merged["version"],
                "session_id": merged.get("session_id", ""),
                "task_id": merged.get("task_id", ""),
                "metadata": _json_dump(merged.get("metadata", {})),
                "updated_at": now,
            }
            if embedding is not None:
                column_map["embedding"] = pack_embedding(embedding)
            try:
                self.conn.execute(
                    "UPDATE memory_versions SET valid_to=?, status=CASE WHEN status='active' THEN 'superseded' ELSE status END "
                    "WHERE memory_id=? AND valid_to IS NULL",
                    (now, record_id),
                )
                sets = ", ".join(f"{key}=?" for key in column_map)
                self.conn.execute(
                    f"UPDATE memories SET {sets} WHERE id=?",
                    [*column_map.values(), record_id],
                )
                self._insert_version_locked(merged, merged["version"], valid_from=now, valid_to=None, change_reason=reason)
                if new_source is not None:
                    self.conn.execute(
                        "INSERT INTO memory_sources(memory_id, source, added_at) VALUES(?, ?, ?)",
                        (record_id, _json_dump(new_source), now),
                    )
                self.conn.commit()
            except Exception:
                self.conn.rollback()
                raise
        return self.get_record(record_id)

    def forget_record(self, record_id: str, scope: str | None = None) -> dict[str, Any] | None:
        """硬删除记录及其版本、来源、分区索引、关联；审计日志由 manager 写入并保留。"""
        with self._lock:
            sql = "SELECT id, scope, project, title, content_hash, version FROM memories WHERE id=?"
            params: list[Any] = [record_id]
            if scope is not None:
                sql += " AND scope=?"
                params.append(scope)
            row = self.conn.execute(sql, params).fetchone()
            if not row:
                # 未在本 scope 找到记录：不得清理其它 scope 仍存在记录的幂等键。
                # 仅当记录在所有 scope 都已不存在（如续删已完成记录硬删）时清理本 scope 的键。
                other = None
                if scope is not None:
                    other = self.conn.execute(
                        "SELECT 1 FROM memories WHERE id=? LIMIT 1", (record_id,)
                    ).fetchone()
                if scope is None:
                    self.conn.execute("DELETE FROM idempotency_keys WHERE memory_id=?", (record_id,))
                elif other is None:
                    self.conn.execute(
                        "DELETE FROM idempotency_keys WHERE memory_id=? AND scope=?", (record_id, scope)
                    )
                self.conn.commit()
                return None
            info = dict(row)
            try:
                version_count_row = self.conn.execute(
                    "SELECT COUNT(*) AS c FROM memory_versions WHERE memory_id=?", (record_id,)
                ).fetchone()
                version_count = int(version_count_row["c"]) if version_count_row else 0
                info["versions_deleted"] = version_count
                info["deleted_versions"] = version_count
                self.conn.execute("DELETE FROM record_partitions WHERE record_id=?", (record_id,))
                self.conn.execute(
                    "DELETE FROM record_links WHERE from_record_id=? OR to_record_id=?", (record_id, record_id)
                )
                self.conn.execute("DELETE FROM memory_versions WHERE memory_id=?", (record_id,))
                self.conn.execute("DELETE FROM memory_sources WHERE memory_id=?", (record_id,))
                self.conn.execute("DELETE FROM idempotency_keys WHERE memory_id=?", (record_id,))
                self.conn.execute("DELETE FROM memories WHERE id=?", (record_id,))
                self.conn.commit()
            except Exception:
                self.conn.rollback()
                raise
        return info

    def find_by_hash(
        self,
        scope: str,
        project: str,
        content_hash_value: str,
        statuses: Sequence[str] = ("active",),
        kind: str | None = None,
        validation: str | None = None,
    ) -> list[dict[str, Any]]:
        marks = ",".join("?" for _ in statuses)
        sql = f"""SELECT * FROM memories WHERE scope=? AND project=? AND content_hash=? AND status IN ({marks})
                  AND NOT EXISTS (SELECT 1 FROM tombstones t WHERE t.record_id=memories.id)"""
        params: list[Any] = [scope, project, content_hash_value, *statuses]
        if kind:
            sql += " AND kind=?"
            params.append(kind)
        if validation:
            sql += " AND validation=?"
            params.append(validation)
        sql += " ORDER BY updated_at DESC, id"
        with self._lock:
            rows = self.conn.execute(sql, params).fetchall()
        return [self._raw_record(row) for row in rows]

    def list_records(
        self,
        scope: str,
        project: str | None = None,
        statuses: Sequence[str] | None = ("active",),
        kinds: Sequence[str] | None = None,
        validations: Sequence[str] | None = None,
        tags: Sequence[str] | None = None,
        ids: Sequence[str] | None = None,
        session_id: str | None = None,
    ) -> list[dict[str, Any]]:
        sql = "SELECT * FROM memories WHERE scope=? AND NOT EXISTS (SELECT 1 FROM tombstones t WHERE t.record_id=memories.id)"
        params: list[Any] = [scope]
        if project is not None and project != "*":
            sql += " AND project=?"
            params.append(project)
        if statuses:
            marks = ",".join("?" for _ in statuses)
            sql += f" AND status IN ({marks})"
            params.extend(statuses)
        if kinds:
            marks = ",".join("?" for _ in kinds)
            sql += f" AND kind IN ({marks})"
            params.extend(kinds)
        if validations:
            marks = ",".join("?" for _ in validations)
            sql += f" AND validation IN ({marks})"
            params.extend(validations)
        if ids is not None:
            id_list = list(ids)
            if not id_list:
                return []
            marks = ",".join("?" for _ in id_list)
            sql += f" AND id IN ({marks})"
            params.extend(id_list)
        if session_id is not None:
            sql += " AND session_id=?"
            params.append(session_id)
        sql += " ORDER BY id"
        with self._lock:
            rows = self.conn.execute(sql, params).fetchall()
        records = [self._raw_record(row) for row in rows]
        if tags:
            wanted = set(tags)
            records = [r for r in records if wanted.issubset(set(r["tags"]))]
        return records

    def set_metadata(self, record_id: str, metadata: Mapping[str, Any]) -> None:
        self._execute(
            "UPDATE memories SET metadata=?, updated_at=? WHERE id=?",
            (_json_dump(dict(metadata)), utc_now(), record_id),
        )

    def touch_access(self, record_ids: Iterable[str]) -> None:
        ids = list(dict.fromkeys(record_ids))
        if not ids:
            return
        now = utc_now()
        with self._lock:
            for rid in ids:
                self.conn.execute(
                    "UPDATE memories SET access_count=access_count+1, last_accessed_at=? WHERE id=?",
                    (now, rid),
                )
            self.conn.commit()

    # ---------- 记录-分区多归属 ----------

    def replace_record_partitions(self, record_id: str, assignments: Sequence[Mapping[str, Any]]) -> None:
        now = utc_now()
        with self._lock:
            try:
                rec = self.conn.execute("SELECT scope FROM memories WHERE id=?", (record_id,)).fetchone()
                rec_scope = rec["scope"] if rec else None
                if rec_scope is not None:
                    for item in assignments:
                        part = self.conn.execute(
                            "SELECT scope FROM partitions WHERE id=?", (item["partition_id"],)
                        ).fetchone()
                        if not part:
                            raise ValidationError(f"分区不存在：{item['partition_id']}", "partition_id")
                        if part["scope"] not in ("*", rec_scope):
                            raise ValidationError(
                                f"分区不属于记录 scope：{item['partition_id']}", "partition_id"
                            )
                self.conn.execute("DELETE FROM record_partitions WHERE record_id=?", (record_id,))
                for item in assignments:
                    self.conn.execute(
                        """INSERT OR REPLACE INTO record_partitions(record_id, partition_id, role, similarity, spill_score,
                               residual_orthogonality, created_at)
                           VALUES(?, ?, ?, ?, ?, ?, ?)""",
                        (
                            record_id,
                            item["partition_id"],
                            item.get("role", "spill"),
                            float(item.get("similarity", 0.0)),
                            item.get("spill_score"),
                            item.get("residual_orthogonality"),
                            now,
                        ),
                    )
                self.conn.commit()
            except Exception:
                self.conn.rollback()
                raise

    def get_record_partitions(self, record_id: str, scope: str | None = None) -> list[dict[str, Any]]:
        sql = """SELECT rp.partition_id, p.name, rp.role, rp.similarity, rp.spill_score, rp.residual_orthogonality
                 FROM record_partitions rp JOIN partitions p ON p.id=rp.partition_id
                 JOIN memories m ON m.id=rp.record_id WHERE rp.record_id=?"""
        params: list[Any] = [record_id]
        if scope is not None:
            sql += " AND m.scope=?"
            params.append(scope)
        sql += " ORDER BY CASE rp.role WHEN 'primary' THEN 0 ELSE 1 END, rp.partition_id"
        with self._lock:
            rows = self.conn.execute(sql, params).fetchall()
        return [dict(row) for row in rows]

    def get_partition_candidates(
        self,
        partition_id: str,
        scope: str,
        project: str | None,
        statuses: Sequence[str] = ("active",),
    ) -> list[dict[str, Any]]:
        """分区内候选：返回记录行与多归属信息；按 scope/project/status 强制过滤。"""
        status_marks = ",".join("?" for _ in statuses)
        sql = f"""SELECT m.*, rp.role AS _rp_role, rp.similarity AS _rp_similarity,
                         rp.spill_score AS _rp_spill_score, rp.partition_id AS _rp_partition_id
                  FROM record_partitions rp JOIN memories m ON m.id = rp.record_id
                  WHERE rp.partition_id=? AND m.scope=? AND m.status IN ({status_marks})
                    AND NOT EXISTS (SELECT 1 FROM tombstones t WHERE t.record_id=m.id)"""
        params: list[Any] = [partition_id, scope, *statuses]
        if project is not None and project != "*":
            sql += " AND m.project=?"
            params.append(project)
        with self._lock:
            rows = self.conn.execute(sql, params).fetchall()
        return [dict(row) for row in rows]

    def get_primary_partition_map(self, record_ids: Iterable[str]) -> dict[str, list[dict[str, Any]]]:
        ids = list(dict.fromkeys(record_ids))
        if not ids:
            return {}
        marks = ",".join("?" for _ in ids)
        with self._lock:
            rows = self.conn.execute(
                f"""SELECT rp.record_id, rp.partition_id, p.name, rp.role, rp.similarity, rp.spill_score,
                           rp.residual_orthogonality
                    FROM record_partitions rp JOIN partitions p ON p.id=rp.partition_id
                    WHERE rp.record_id IN ({marks})
                    ORDER BY CASE rp.role WHEN 'primary' THEN 0 ELSE 1 END, rp.partition_id""",
                ids,
            ).fetchall()
        result: dict[str, list[dict[str, Any]]] = {}
        for row in rows:
            result.setdefault(row["record_id"], []).append(
                {
                    "partition_id": row["partition_id"],
                    "name": row["name"],
                    "role": row["role"],
                    "similarity": row["similarity"],
                    "spill_score": row["spill_score"],
                    "residual_orthogonality": row["residual_orthogonality"],
                }
            )
        return result

    def get_sources_map(self, record_ids: Iterable[str]) -> dict[str, list[dict[str, Any]]]:
        ids = list(dict.fromkeys(record_ids))
        if not ids:
            return {}
        marks = ",".join("?" for _ in ids)
        with self._lock:
            rows = self.conn.execute(
                f"SELECT memory_id, source, added_at FROM memory_sources WHERE memory_id IN ({marks}) ORDER BY id",
                ids,
            ).fetchall()
        result: dict[str, list[dict[str, Any]]] = {}
        seen: dict[str, set[str]] = {}
        for row in rows:
            src = _json_load(row["source"], {})
            key = _json_dump(src)
            if key in seen.setdefault(row["memory_id"], set()):
                continue
            seen[row["memory_id"]].add(key)
            item = dict(src)
            item["added_at"] = row["added_at"]
            result.setdefault(row["memory_id"], []).append(item)
        return result

    # ---------- 关联 ----------

    def add_link(self, from_record_id: str, to_record_id: str, relation: str = "evidence") -> bool:
        if from_record_id == to_record_id or not from_record_id or not to_record_id:
            return False
        now = utc_now()
        with self._lock:
            self.conn.execute(
                "INSERT OR IGNORE INTO record_links(from_record_id, to_record_id, relation, created_at) VALUES(?, ?, ?, ?)",
                (from_record_id, to_record_id, relation, now),
            )
            self.conn.commit()
        return True

    def add_source(self, memory_id: str, source: Mapping[str, Any]) -> bool:
        """给已有记录追加一条来源（按 JSON 精确去重，不产生新版本）。"""
        payload = _json_dump(dict(source))
        with self._lock:
            rows = self.conn.execute("SELECT source FROM memory_sources WHERE memory_id=?", (memory_id,)).fetchall()
            if any(_json_dump(_json_load(row["source"], {})) == payload for row in rows):
                return False
            self.conn.execute(
                "INSERT INTO memory_sources(memory_id, source, added_at) VALUES(?, ?, ?)",
                (memory_id, payload, utc_now()),
            )
            self.conn.commit()
        return True

    def reassign_partition_links(self, partition_id: str, target_id: str, scope: str | None = None) -> int:
        """删除分区前，把该分区承载的归属迁移到 target_id（保留主/副角色）；可按 scope 限定记录。"""
        with self._lock:
            sql = """SELECT rp.record_id AS record_id, rp.role AS role, rp.similarity AS similarity,
                            rp.spill_score AS spill_score, rp.residual_orthogonality AS residual_orthogonality
                     FROM record_partitions rp JOIN memories m ON m.id=rp.record_id
                     WHERE rp.partition_id=?"""
            params: list[Any] = [partition_id]
            if scope is not None:
                sql += " AND m.scope=?"
                params.append(scope)
            rows = self.conn.execute(sql, params).fetchall()
            try:
                for row in rows:
                    self.conn.execute(
                        "DELETE FROM record_partitions WHERE record_id=? AND partition_id=?",
                        (row["record_id"], partition_id),
                    )
                    existing = self.conn.execute(
                        "SELECT role FROM record_partitions WHERE record_id=? AND partition_id=?",
                        (row["record_id"], target_id),
                    ).fetchone()
                    if existing is None:
                        self.conn.execute(
                            """INSERT INTO record_partitions(record_id, partition_id, role, similarity, spill_score,
                                   residual_orthogonality, created_at)
                               VALUES(?, ?, ?, ?, ?, ?, ?)""",
                            (
                                row["record_id"],
                                target_id,
                                row["role"],
                                row["similarity"],
                                row["spill_score"],
                                row["residual_orthogonality"],
                                utc_now(),
                            ),
                        )
                    elif row["role"] == "primary" and existing["role"] != "primary":
                        # 目标分区已有该记录的 spill 链接时，升级为 primary 并清理 spill 打分字段，
                        # 避免迁移后记录失去主分区归属。
                        self.conn.execute(
                            """UPDATE record_partitions
                                  SET role='primary', similarity=?, spill_score=NULL,
                                      residual_orthogonality=NULL, created_at=?
                                WHERE record_id=? AND partition_id=?""",
                            (
                                row["similarity"],
                                utc_now(),
                                row["record_id"],
                                target_id,
                            ),
                        )
                self.conn.commit()
            except Exception:
                self.conn.rollback()
                raise
        return len(rows)

    # ---------- 会话注入状态 ----------

    def get_seen_ids(self, scope: str, session_id: str, task_id: str) -> list[str]:
        with self._lock:
            row = self.conn.execute(
                "SELECT seen_ids FROM session_state WHERE scope=? AND session_id=? AND task_id=?",
                (scope, session_id, task_id),
            ).fetchone()
        return list(_json_load(row["seen_ids"], [])) if row else []

    def add_seen_ids(self, scope: str, session_id: str, task_id: str, record_ids: Iterable[str]) -> list[str]:
        existing = self.get_seen_ids(scope, session_id, task_id)
        merged = list(existing)
        for rid in record_ids:
            if rid and rid not in merged:
                merged.append(str(rid))
        # 保留最近 1000 条，避免状态无限增长。
        merged = merged[-1000:]
        now = utc_now()
        self._execute(
            """INSERT INTO session_state(scope, session_id, task_id, seen_ids, updated_at) VALUES(?, ?, ?, ?, ?)
               ON CONFLICT(scope, session_id, task_id) DO UPDATE SET seen_ids=excluded.seen_ids, updated_at=excluded.updated_at""",
            (scope, session_id, task_id, _json_dump(merged), now),
        )
        return merged

    def clear_seen_ids(self, scope: str, session_id: str, task_id: str | None = None) -> None:
        if task_id is None:
            self._execute("DELETE FROM session_state WHERE scope=? AND session_id=?", (scope, session_id))
        else:
            self._execute(
                "DELETE FROM session_state WHERE scope=? AND session_id=? AND task_id=?",
                (scope, session_id, task_id),
            )

    # ---------- 预取缓存 ----------

    def put_prefetch(self, scope: str, project: str, query_hash_value: str, record_ids: Sequence[str], ttl_seconds: int) -> dict[str, Any]:
        now_dt = datetime.now(timezone.utc)
        now = now_dt.isoformat(timespec="milliseconds").replace("+00:00", "Z")
        expires = (now_dt + timedelta(seconds=int(ttl_seconds))).isoformat(timespec="milliseconds").replace("+00:00", "Z")
        self._execute(
            """INSERT INTO prefetch_cache(scope, project, query_hash, record_ids, created_at, expires_at)
               VALUES(?, ?, ?, ?, ?, ?)
               ON CONFLICT(scope, project, query_hash) DO UPDATE SET record_ids=excluded.record_ids,
                   created_at=excluded.created_at, expires_at=excluded.expires_at""",
            (scope, project, query_hash_value, _json_dump(list(record_ids)), now, expires),
        )
        return {"created_at": now, "expires_at": expires}

    def get_prefetch(self, scope: str, project: str, query_hash_value: str) -> list[str] | None:
        with self._lock:
            row = self.conn.execute(
                "SELECT record_ids, expires_at FROM prefetch_cache WHERE scope=? AND project=? AND query_hash=?",
                (scope, project, query_hash_value),
            ).fetchone()
        if not row:
            return None
        expires = parse_utc(row["expires_at"])
        if expires is None or expires < datetime.now(timezone.utc):
            self._execute(
                "DELETE FROM prefetch_cache WHERE scope=? AND project=? AND query_hash=?",
                (scope, project, query_hash_value),
            )
            return None
        return list(_json_load(row["record_ids"], []))

    # ---------- 删除墓碑 / 幂等键 / 维护队列 ----------

    def add_tombstone(
        self,
        record_id: str,
        scope: str,
        project: str,
        content_hash_value: str = "",
        version: int = 0,
        reason: str = "",
        actor: str = "system",
        cleanup_status: str = "pending",
    ) -> dict[str, Any]:
        now = utc_now()
        self._execute(
            """INSERT INTO tombstones(record_id, scope, project, content_hash, version, reason, actor, deleted_at,
                   cleanup_status, cleanup_detail)
               VALUES(?, ?, ?, ?, ?, ?, ?, ?, ?, '{}')
               ON CONFLICT(record_id) DO UPDATE SET scope=excluded.scope, project=excluded.project,
                   content_hash=excluded.content_hash, version=excluded.version, reason=excluded.reason,
                   actor=excluded.actor, deleted_at=excluded.deleted_at, cleanup_status=excluded.cleanup_status""",
            (record_id, scope, project, content_hash_value, int(version), reason[:300], actor, now, cleanup_status),
        )
        tomb = self.get_tombstone(record_id)
        assert tomb is not None
        return tomb

    def update_tombstone_cleanup(self, record_id: str, cleanup_status: str, detail: Mapping[str, Any] | None = None) -> None:
        self._execute(
            "UPDATE tombstones SET cleanup_status=?, cleanup_detail=? WHERE record_id=?",
            (cleanup_status, _json_dump(dict(detail or {})), record_id),
        )

    def get_tombstone(self, record_id: str) -> dict[str, Any] | None:
        with self._lock:
            row = self.conn.execute("SELECT * FROM tombstones WHERE record_id=?", (record_id,)).fetchone()
        if not row:
            return None
        return {
            "record_id": row["record_id"],
            "scope": row["scope"],
            "project": row["project"],
            "content_hash": row["content_hash"],
            "version": int(row["version"]),
            "reason": row["reason"],
            "actor": row["actor"],
            "deleted_at": row["deleted_at"],
            "cleanup_status": row["cleanup_status"],
            "cleanup_detail": _json_load(row["cleanup_detail"], {}),
        }

    def list_tombstones(self, scope: str | None = None, limit: int = 50) -> list[dict[str, Any]]:
        sql = "SELECT record_id FROM tombstones"
        params: list[Any] = []
        if scope is not None:
            sql += " WHERE scope=?"
            params.append(scope)
        sql += " ORDER BY deleted_at DESC LIMIT ?"
        params.append(max(1, int(limit)))
        with self._lock:
            rows = self.conn.execute(sql, params).fetchall()
        out: list[dict[str, Any]] = []
        for row in rows:
            tomb = self.get_tombstone(row["record_id"])
            if tomb:
                out.append(tomb)
        return out

    def purge_prefetch_for_record(self, record_id: str, scope: str | None = None) -> int:
        """从预取缓存中移除包含指定 record_id 的条目（删除传播）。"""
        sql = "SELECT scope, project, query_hash, record_ids FROM prefetch_cache"
        params: list[Any] = []
        if scope is not None:
            sql += " WHERE scope=?"
            params.append(scope)
        with self._lock:
            rows = self.conn.execute(sql, params).fetchall()
        removed = 0
        for row in rows:
            ids = _json_load(row["record_ids"], [])
            if record_id in ids:
                self._execute(
                    "DELETE FROM prefetch_cache WHERE scope=? AND project=? AND query_hash=?",
                    (row["scope"], row["project"], row["query_hash"]),
                )
                removed += 1
        return removed

    def get_idempotency(self, scope: str, idem_key: str) -> dict[str, Any] | None:
        with self._lock:
            row = self.conn.execute(
                "SELECT * FROM idempotency_keys WHERE scope=? AND idem_key=?", (scope, idem_key)
            ).fetchone()
        if not row:
            return None
        return {
            "scope": row["scope"],
            "idempotency_key": row["idem_key"],
            "memory_id": row["memory_id"],
            "content_hash": row["content_hash"],
            "created_at": row["created_at"],
        }

    def set_idempotency(self, scope: str, idem_key: str, memory_id: str, content_hash_value: str) -> None:
        self._execute(
            """INSERT INTO idempotency_keys(scope, idem_key, memory_id, content_hash, created_at)
               VALUES(?, ?, ?, ?, ?)
               ON CONFLICT(scope, idem_key) DO UPDATE SET memory_id=excluded.memory_id,
                   content_hash=excluded.content_hash, created_at=excluded.created_at""",
            (scope, idem_key, memory_id, content_hash_value, utc_now()),
        )

    def enqueue_maintenance(
        self,
        scope: str,
        project: str,
        task: str,
        *,
        session_id: str = "",
        detail: Mapping[str, Any] | None = None,
    ) -> int:
        now = utc_now()
        cur = self._execute(
            """INSERT INTO maintenance_queue(ts, scope, project, session_id, task, status, detail, updated_at)
               VALUES(?, ?, ?, ?, ?, 'pending', ?, ?)""",
            (now, scope, project, session_id, task, _json_dump(dict(detail or {})), now),
        )
        return int(cur.lastrowid or 0)

    def complete_maintenance(self, task_id: int, status: str = "done", detail: Mapping[str, Any] | None = None) -> None:
        self._execute(
            "UPDATE maintenance_queue SET status=?, detail=?, updated_at=? WHERE id=?",
            (status, _json_dump(dict(detail or {})), utc_now(), int(task_id)),
        )

    def list_maintenance(self, status: str | None = None, limit: int = 50) -> list[dict[str, Any]]:
        sql = "SELECT * FROM maintenance_queue"
        params: list[Any] = []
        if status is not None:
            sql += " WHERE status=?"
            params.append(status)
        sql += " ORDER BY id DESC LIMIT ?"
        params.append(max(1, int(limit)))
        with self._lock:
            rows = self.conn.execute(sql, params).fetchall()
        return [
            {
                "id": row["id"],
                "ts": row["ts"],
                "scope": row["scope"],
                "project": row["project"],
                "session_id": row["session_id"],
                "task": row["task"],
                "status": row["status"],
                "detail": _json_load(row["detail"], {}),
                "updated_at": row["updated_at"],
            }
            for row in rows
        ]

    # ---------- 日志与指标 ----------

    def log_access(
        self,
        *,
        scope: str,
        project: str,
        action: str,
        session_id: str = "",
        task_id: str = "",
        query_hash_value: str = "",
        partition_ids: Sequence[str] = (),
        record_ids: Sequence[str] = (),
        latency_ms: float = 0.0,
        timings_ms: Mapping[str, Any] | None = None,
        token_estimate: int = 0,
        extra: Mapping[str, Any] | None = None,
    ) -> None:
        """写入访问日志。只保存结构化的 ID/耗时/哈希，不保存查询原文或正文。"""
        self._execute(
            """INSERT INTO access_log(ts, scope, project, session_id, task_id, action, query_hash,
                   partition_ids, record_ids, latency_ms, timings_ms, token_estimate, extra)
               VALUES(?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                utc_now(),
                scope,
                project or "",
                session_id or "",
                task_id or "",
                action,
                query_hash_value or "",
                _json_dump(list(partition_ids)),
                _json_dump(list(record_ids)),
                float(latency_ms),
                _json_dump(dict(timings_ms or {})),
                int(token_estimate),
                _json_dump(dict(extra or {})),
            ),
        )

    def log_audit(
        self,
        action: str,
        *,
        scope: str = "",
        project: str = "",
        actor: str = "system",
        memory_id: str = "",
        detail: Mapping[str, Any] | None = None,
    ) -> int:
        cur = self._execute(
            "INSERT INTO audit_log(ts, scope, project, actor, action, memory_id, detail) VALUES(?, ?, ?, ?, ?, ?, ?)",
            (utc_now(), scope, project, actor, action, memory_id, _json_dump(dict(detail or {}))),
        )
        return int(cur.lastrowid or 0)

    def list_audit(
        self,
        memory_id: str | None = None,
        limit: int = 50,
        scope: str | None = None,
        project: str | None = None,
    ) -> list[dict[str, Any]]:
        sql = "SELECT * FROM audit_log"
        clauses: list[str] = []
        params: list[Any] = []
        if memory_id:
            clauses.append("memory_id=?")
            params.append(memory_id)
        if scope is not None:
            clauses.append("scope=?")
            params.append(scope)
        if project is not None:
            clauses.append("project=?")
            params.append(project)
        if clauses:
            sql += " WHERE " + " AND ".join(clauses)
        sql += " ORDER BY id DESC LIMIT ?"
        params.append(max(1, int(limit)))
        with self._lock:
            rows = self.conn.execute(sql, params).fetchall()
        return [
            {
                "id": row["id"],
                "ts": row["ts"],
                "scope": row["scope"],
                "project": row["project"],
                "actor": row["actor"],
                "action": row["action"],
                "memory_id": row["memory_id"],
                "detail": _json_load(row["detail"], {}),
            }
            for row in rows
        ]

    def get_access_metrics(self, scope: str | None = None, action: str | None = None) -> dict[str, Any]:
        sql = "SELECT action, latency_ms, timings_ms, token_estimate, partition_ids, record_ids, extra FROM access_log WHERE 1=1"
        params: list[Any] = []
        if scope is not None:
            sql += " AND scope=?"
            params.append(scope)
        if action is not None:
            sql += " AND action=?"
            params.append(action)
        with self._lock:
            rows = self.conn.execute(sql, params).fetchall()
        from .metrics import latency_stats

        latencies = [float(row["latency_ms"]) for row in rows]
        stage_values: dict[str, list[float]] = {}
        actions: dict[str, int] = {}
        tokens = 0
        for row in rows:
            actions[row["action"]] = actions.get(row["action"], 0) + 1
            tokens += int(row["token_estimate"] or 0)
            for key, val in _json_load(row["timings_ms"], {}).items():
                if isinstance(val, (int, float)):
                    stage_values.setdefault(key, []).append(float(val))
        return {
            "total_calls": len(rows),
            "actions": actions,
            "latency_ms": latency_stats(latencies),
            "stages_ms": {key: latency_stats(vals) for key, vals in sorted(stage_values.items())},
            "token_estimate_total": tokens,
        }

    def get_access_log(self, limit: int = 20, scope: str | None = None) -> list[dict[str, Any]]:
        sql = "SELECT * FROM access_log"
        params: list[Any] = []
        if scope is not None:
            sql += " WHERE scope=?"
            params.append(scope)
        sql += " ORDER BY id DESC LIMIT ?"
        params.append(max(1, int(limit)))
        with self._lock:
            rows = self.conn.execute(sql, params).fetchall()
        out: list[dict[str, Any]] = []
        for row in rows:
            out.append(
                {
                    "id": row["id"],
                    "ts": row["ts"],
                    "scope": row["scope"],
                    "project": row["project"],
                    "session_id": row["session_id"],
                    "task_id": row["task_id"],
                    "action": row["action"],
                    "query_hash": row["query_hash"],
                    "partition_ids": _json_load(row["partition_ids"], []),
                    "record_ids": _json_load(row["record_ids"], []),
                    "latency_ms": row["latency_ms"],
                    "timings_ms": _json_load(row["timings_ms"], {}),
                    "token_estimate": row["token_estimate"],
                    "extra": _json_load(row["extra"], {}),
                }
            )
        return out
