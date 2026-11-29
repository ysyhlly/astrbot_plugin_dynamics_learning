from __future__ import annotations

import json
import math
import shutil
import sqlite3
import threading
import time
import uuid
from contextlib import contextmanager
from decimal import Decimal
from pathlib import Path

from .affection import (
    AUTO_AFFECTION_DAILY_ABS_LIMIT,
    AUTO_AFFECTION_DAILY_MAX_COUNT,
    AUTO_AFFECTION_REVIEW_THRESHOLD,
)
from .contract import (
    MEMBER_PROFILES,
    PERSONA_ID_DECOUPLED_CATEGORIES,
    clean_persona_id,
    digest,
    encode,
    entry_key,
    is_free_text_typing_habit,
    llm_approved,
    policy_allowed,
)
from .review_evidence import DEFER_FINGERPRINT, pending_evidence_update


class Conflict(ValueError):
    pass


DEFAULT_AUDIT_RETENTION_DAYS = 90
DEFAULT_EVENTS_RETENTION_DAYS = 7
DEFAULT_NATIVE_RECEIPTS_RETENTION_DAYS = 7
JOURNAL_SIZE_LIMIT_BYTES = 16 * 1024 * 1024
INCREMENTAL_VACUUM_PAGES = 4096
PRUNE_BATCH_SIZE = 500
RELATION_RECEIPT_RETENTION_DAYS = 30
WAL_TRUNCATE_INTERVAL_SECONDS = 1800.0
_EVENT_KIND_RANK = {"observed": 1, "decision": 2, "outcome": 3}


def _load_series_panels():
    try:
        from .. import series_panels as _sp

        return _sp
    except Exception:
        try:
            import series_panels as _sp

            return _sp
        except Exception:
            return None


def _slim_event_for_storage(event):
    """Strip per-row duplicated persona_summary and unread policy.context without mutating input."""
    if not isinstance(event, dict):
        return event, None
    slim = dict(event)
    summary = None
    ctx = slim.get("context")
    if isinstance(ctx, dict) and "persona_summary" in ctx:
        raw_summary = ctx.get("persona_summary")
        if isinstance(raw_summary, str) and raw_summary.strip():
            summary = raw_summary.strip()
        new_ctx = {k: v for k, v in ctx.items() if k != "persona_summary"}
        slim["context"] = new_ctx
    policy = slim.get("policy")
    if isinstance(policy, dict) and "context" in policy:
        new_policy = {k: v for k, v in policy.items() if k != "context"}
        slim["policy"] = new_policy
    return slim, summary


def _merge_turn_event(earlier, later):
    """Merge an earlier phase row into a later phase row for the same (scope, persona, turn_id)."""
    merged = dict(later)
    if not isinstance(merged.get("decision"), dict) and isinstance(earlier.get("decision"), dict):
        merged["decision"] = earlier["decision"]
    if not isinstance(merged.get("outcome"), dict) and isinstance(earlier.get("outcome"), dict):
        merged["outcome"] = earlier["outcome"]
    if not isinstance(merged.get("reply"), dict) and isinstance(earlier.get("reply"), dict):
        merged["reply"] = earlier["reply"]

    old_policy = earlier.get("policy") if isinstance(earlier.get("policy"), dict) else {}
    new_policy = merged.get("policy") if isinstance(merged.get("policy"), dict) else {}
    if old_policy or new_policy:
        pol = {k: v for k, v in old_policy.items() if k != "context"}
        pol.update({k: v for k, v in new_policy.items() if k != "context"})
        versions = []
        for src in (old_policy.get("versions"), new_policy.get("versions")):
            if isinstance(src, list):
                for item in src:
                    if item not in versions:
                        versions.append(item)
        if versions:
            pol["versions"] = versions
        merged["policy"] = pol

    old_ctx = earlier.get("context") if isinstance(earlier.get("context"), dict) else {}
    new_ctx = merged.get("context") if isinstance(merged.get("context"), dict) else {}
    if old_ctx or new_ctx:
        ctx = {k: v for k, v in old_ctx.items() if k != "persona_summary"}
        for k, v in new_ctx.items():
            if k == "persona_summary":
                continue
            if v not in (None, "", [], {}) or k not in ctx:
                ctx[k] = v
        merged["context"] = ctx
    return merged


def _compact_evidence_list(evidence):
    if not isinstance(evidence, list):
        return evidence, False
    compacted = []
    changed = False
    for item in evidence:
        if isinstance(item, dict):
            if set(item) <= {"id", "message_id", "member", "scope", "trimmed"} and item.get("trimmed") is True:
                compacted.append(item)
            else:
                compacted.append(
                    {
                        "id": item.get("id", ""),
                        "message_id": item.get("message_id", ""),
                        "member": item.get("member", ""),
                        "scope": item.get("scope", ""),
                        "trimmed": True,
                    }
                )
                changed = True
        else:
            compacted.append(item)
    return compacted, changed


class Store:
    """All state transitions are SQLite transactions with compare-and-swap revisions."""

    def __init__(self, path, *, context=None):
        self.path = Path(path)
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self._context = context
        self._last_wal_truncate_at = 0.0
        self.lock = threading.RLock()
        self.db = sqlite3.connect(path, check_same_thread=False)
        self.db.row_factory = sqlite3.Row
        current_version = self.db.execute("PRAGMA user_version").fetchone()[0]
        self.db.executescript(f"""
        PRAGMA auto_vacuum=INCREMENTAL;
        PRAGMA journal_mode=WAL;
        PRAGMA synchronous=NORMAL;
        PRAGMA busy_timeout=5000;
        PRAGMA journal_size_limit={JOURNAL_SIZE_LIMIT_BYTES};
        CREATE TABLE IF NOT EXISTS events(id TEXT PRIMARY KEY, scope TEXT, persona TEXT, created REAL, body TEXT);
        CREATE INDEX IF NOT EXISTS events_scope ON events(scope, persona, created);
        CREATE INDEX IF NOT EXISTS events_created ON events(created);
        CREATE INDEX IF NOT EXISTS events_persona_created ON events(persona, created);
        CREATE INDEX IF NOT EXISTS events_scope_kind_created ON events(scope, json_extract(body,'$.kind'), created);
        CREATE INDEX IF NOT EXISTS events_turn ON events(scope, persona, json_extract(body,'$.turn_id'));
        CREATE TABLE IF NOT EXISTS persona_contexts(scope TEXT NOT NULL, persona TEXT NOT NULL,
          summary_hash TEXT NOT NULL, summary TEXT NOT NULL, updated REAL NOT NULL, PRIMARY KEY(scope, persona));
        CREATE INDEX IF NOT EXISTS persona_contexts_persona ON persona_contexts(persona, updated);
        CREATE TABLE IF NOT EXISTS observed_personas(scope TEXT NOT NULL, persona TEXT NOT NULL,
          last_observed REAL NOT NULL, PRIMARY KEY(scope, persona));
        CREATE INDEX IF NOT EXISTS observed_personas_scope ON observed_personas(scope, last_observed);
        CREATE TABLE IF NOT EXISTS proposals(id TEXT PRIMARY KEY, scope TEXT, persona TEXT, state TEXT,
          created REAL, updated REAL, body TEXT);
        CREATE TABLE IF NOT EXISTS entries(id TEXT PRIMARY KEY, body TEXT);
        CREATE INDEX IF NOT EXISTS entries_scope_persona ON entries(json_extract(body,'$.scope'), json_extract(body,'$.persona'), json_extract(body,'$.category'), json_extract(body,'$.active'));
        CREATE INDEX IF NOT EXISTS entries_proposal_id ON entries(json_extract(body,'$.proposal_id'));
        CREATE INDEX IF NOT EXISTS proposals_entry ON proposals(json_extract(body,'$.entry_id'),created);
        CREATE INDEX IF NOT EXISTS proposals_queue ON proposals(state,scope,created,id);
        CREATE INDEX IF NOT EXISTS proposals_state_updated ON proposals(state,updated);
        CREATE INDEX IF NOT EXISTS proposals_cat_key ON proposals(scope,persona,json_extract(body,'$.category'),created);
        CREATE TABLE IF NOT EXISTS proposal_evidence_sources(proposal TEXT,message_id TEXT,event_id TEXT,
          PRIMARY KEY(proposal,message_id));
        CREATE TABLE IF NOT EXISTS review_claims(proposal TEXT PRIMARY KEY,scope TEXT,job TEXT);
        CREATE INDEX IF NOT EXISTS review_claims_scope ON review_claims(scope);
        CREATE TABLE IF NOT EXISTS audit(id INTEGER PRIMARY KEY, proposal TEXT, action TEXT, actor TEXT, created REAL, body TEXT);
        CREATE INDEX IF NOT EXISTS audit_created ON audit(created);
        CREATE INDEX IF NOT EXISTS audit_proposal ON audit(proposal);
        CREATE INDEX IF NOT EXISTS audit_action_created ON audit(action,created);
        CREATE TABLE IF NOT EXISTS checkpoints(scope TEXT, persona TEXT, cursor REAL, PRIMARY KEY(scope, persona));
        CREATE TABLE IF NOT EXISTS social_bindings(scope TEXT,persona TEXT,legacy_key TEXT,PRIMARY KEY(scope,persona));
        CREATE TABLE IF NOT EXISTS legacy_group_owners(scope TEXT PRIMARY KEY,legacy_key TEXT);
        CREATE TABLE IF NOT EXISTS legacy_social(scope TEXT,source_key TEXT,category TEXT,member TEXT,item_key TEXT,body TEXT,
          PRIMARY KEY(scope,source_key,category,member,item_key));
        CREATE TABLE IF NOT EXISTS social_imports(import_key TEXT PRIMARY KEY,created REAL,body TEXT);
        CREATE TABLE IF NOT EXISTS affection_source_claims(scope TEXT,persona TEXT,member TEXT,message_id TEXT,proposal TEXT,
          PRIMARY KEY(scope,persona,member,message_id));
        CREATE INDEX IF NOT EXISTS affection_source_claims_proposal ON affection_source_claims(proposal);
        CREATE TABLE IF NOT EXISTS horizons_reflections(id TEXT PRIMARY KEY,scope TEXT NOT NULL,persona TEXT NOT NULL,
          member TEXT NOT NULL,topic TEXT NOT NULL,summary TEXT NOT NULL,sentiment TEXT NOT NULL,created REAL NOT NULL);
        CREATE INDEX IF NOT EXISTS horizons_reflections_scope ON horizons_reflections(scope,persona,created);
        CREATE TABLE IF NOT EXISTS member_privacy_mutes(scope TEXT NOT NULL,member TEXT NOT NULL,muted INTEGER NOT NULL,
          updated REAL NOT NULL,actor TEXT NOT NULL,PRIMARY KEY(scope,member));
        """)
        if current_version < 10:
            self.db.execute("PRAGMA user_version=10")
        self._apply_sqlite_pragmas(self.db, readonly=False)
        self.auto_vacuum_mode = int(self.db.execute("PRAGMA auto_vacuum").fetchone()[0])
        self.needs_auto_vacuum_migration = self.auto_vacuum_mode != 2
        self._local_privacy_mutes: set[tuple[str, str]] = {
            (str(r[0]), str(r[1]))
            for r in self.db.execute("SELECT scope, member FROM member_privacy_mutes WHERE muted=1").fetchall()
        }
        from .profiles import Profiles

        self.profiles = Profiles(self)
        from .native import NativeStore

        self.native = NativeStore(self)
        from .scheduling import Scheduling

        self.scheduling = Scheduling(self)
        from .source_withdrawals import SourceWithdrawals

        self.source_withdrawals = SourceWithdrawals(self)
        from .console import Console

        self.console = Console(self)
        from .automatic_review_store import AutomaticReviewStore

        self.automatic_reviews = AutomaticReviewStore(self)
        from .scene_store import SceneStore

        self.scenes = SceneStore(self)
        from .expression_store import ExpressionStore

        self.expressions = ExpressionStore(self)

    @contextmanager
    def transaction(self):
        with self.lock:
            nested = self.db.in_transaction
            if not nested:
                self.db.execute("BEGIN IMMEDIATE")
            try:
                yield
                if not nested:
                    self.db.commit()
            except BaseException:
                if not nested:
                    self.db.rollback()
                raise

    def auto_vacuum_status(self):
        with self.lock:
            mode = int(self.db.execute("PRAGMA auto_vacuum").fetchone()[0])
            freelist = int(self.db.execute("PRAGMA freelist_count").fetchone()[0])
            pages = int(self.db.execute("PRAGMA page_count").fetchone()[0])
            self.auto_vacuum_mode = mode
            self.needs_auto_vacuum_migration = mode != 2
            return {
                "mode": mode,
                "incremental": mode == 2,
                "needs_migration": mode != 2,
                "freelist_count": freelist,
                "page_count": pages,
            }

    def enable_incremental_vacuum(self, *, vacuum: bool = True):
        """Safely migrate legacy auto_vacuum=NONE DBs to INCREMENTAL (requires VACUUM)."""
        with self.lock:
            if self.db.in_transaction:
                self.db.commit()
            before = int(self.db.execute("PRAGMA auto_vacuum").fetchone()[0])
            if before == 2:
                self.auto_vacuum_mode = 2
                self.needs_auto_vacuum_migration = False
                return {"migrated": False, "before": before, "mode": 2}
            self.db.execute("PRAGMA auto_vacuum=INCREMENTAL")
            if vacuum:
                self.db.execute("VACUUM")
            after = int(self.db.execute("PRAGMA auto_vacuum").fetchone()[0])
            self.auto_vacuum_mode = after
            self.needs_auto_vacuum_migration = after != 2
            return {"migrated": after == 2, "before": before, "mode": after}

    def _resource_limits(self):
        sp = _load_series_panels()
        if sp is not None:
            try:
                return sp.get_series_resource_limits(self._context)
            except Exception:
                pass
        return {}

    def _apply_sqlite_pragmas(self, conn, *, readonly: bool = False):
        sp = _load_series_panels()
        if sp is not None:
            try:
                return sp.apply_series_sqlite_pragmas(conn, self._context, readonly=readonly)
            except Exception:
                pass
        return {}

    def can_run_auto_vacuum_migration(self, *, min_freelist_pages: int = 4096) -> bool:
        """Return True when legacy DB uses auto_vacuum!=2 with large freelist and >=2x free disk."""
        try:
            db_size = self.path.stat().st_size if self.path.exists() else 0
            free_bytes = shutil.disk_usage(self.path.parent).free
        except OSError:
            return False
        if free_bytes < max(db_size * 2, 1):
            return False
        st = self.auto_vacuum_status()
        return bool(st["needs_migration"]) and int(st["freelist_count"]) > int(min_freelist_pages)

    @contextmanager
    def readonly_connection(self):
        """Independent read-only WAL connection for event-loop hooks; never contends on self.lock."""
        if self.path.exists():
            db = sqlite3.connect(self.path.resolve().as_uri() + "?mode=ro", uri=True)
            db.row_factory = sqlite3.Row
            try:
                db.execute("PRAGMA busy_timeout=200")
                db.execute("PRAGMA query_only=ON")
                self._apply_sqlite_pragmas(db, readonly=True)
                yield db
            finally:
                db.close()
        else:
            with self.lock:
                yield self.db

    def close(self):
        with self.lock:
            self.db.close()

    def enforce_personality_policy(self):
        """Retain historical evidence but revoke incompatible learning atomically."""
        changed = dict(entries=0, proposals=0)
        with self.lock, self.db:
            for entry in self.entries():
                if entry["active"] and not policy_allowed(entry):
                    entry.update(active=False, revision=entry["revision"] + 1, disabled_reason="fixed_personality")
                    self.db.execute("UPDATE entries SET body=? WHERE id=?", (encode(entry), entry["id"]))
                    self._audit(entry, "policy_disabled", "system:fixed_personality")
                    changed["entries"] += 1
            for row in self.db.execute(
                "SELECT body FROM proposals WHERE state IN ('pending','reviewed','applied')"
            ).fetchall():
                p = json.loads(row[0])
                if not policy_allowed(p):
                    p["state"] = "rejected"
                    p["reviews"].append(
                        dict(
                            actor="system:fixed_personality",
                            verdict="reject",
                            reason="自身性格固定；旧人格增量或未按成员观察规范审查的表达资料停用。",
                            risks=[],
                            created=time.time(),
                        )
                    )
                    self._save(p)
                    self._audit(p, "policy_disabled", "system:fixed_personality")
                    changed["proposals"] += 1
        return changed

    def _upsert_persona_context(self, scope, persona, summary, stamp):
        if not scope or not persona or not summary:
            return
        summary_hash = digest(summary)
        self.db.execute(
            """INSERT INTO persona_contexts(scope,persona,summary_hash,summary,updated) VALUES(?,?,?,?,?)
            ON CONFLICT(scope,persona) DO UPDATE SET
              summary_hash=excluded.summary_hash,
              summary=excluded.summary,
              updated=CASE WHEN excluded.updated > persona_contexts.updated THEN excluded.updated ELSE persona_contexts.updated END""",
            (scope, persona, summary_hash, summary, float(stamp)),
        )

    def _record_observed_persona(self, scope, persona, stamp):
        if not scope or not persona:
            return
        self.db.execute(
            """INSERT INTO observed_personas(scope,persona,last_observed) VALUES(?,?,?)
            ON CONFLICT(scope,persona) DO UPDATE SET
              last_observed=CASE WHEN excluded.last_observed > observed_personas.last_observed THEN excluded.last_observed ELSE observed_personas.last_observed END""",
            (scope, persona, float(stamp)),
        )

    def _ingest_one(self, event):
        slim, summary = _slim_event_for_storage(event)
        stamp = float(event["received_at"])
        if summary:
            self._upsert_persona_context(event["scope"], event["persona"], summary, stamp)
        if event.get("kind") == "observed":
            self._record_observed_persona(event["scope"], event["persona"], stamp)

        turn_id = event.get("turn_id")
        if turn_id:
            existing_rows = self.db.execute(
                "SELECT id, created, body FROM events WHERE scope=? AND persona=? AND json_extract(body,'$.turn_id')=? ORDER BY created DESC, rowid DESC",
                (event["scope"], event["persona"], turn_id),
            ).fetchall()
        else:
            existing_rows = []

        if any(row[0] == event["id"] for row in existing_rows):
            pass  # Exact idempotent event already persisted.
        elif existing_rows:
            latest_id, latest_created, latest_body = existing_rows[0]
            try:
                old_event = json.loads(latest_body)
            except (TypeError, ValueError):
                old_event = {}
            old_rank = _EVENT_KIND_RANK.get(old_event.get("kind", ""), 0)
            new_rank = _EVENT_KIND_RANK.get(slim.get("kind", ""), 0)
            if new_rank >= old_rank:
                merged = _merge_turn_event(old_event, slim)
                for row in existing_rows:
                    self.db.execute("DELETE FROM events WHERE id=?", (row[0],))
                self.db.execute(
                    "INSERT OR REPLACE INTO events VALUES(?,?,?,?,?)",
                    (merged["id"], merged["scope"], merged["persona"], max(float(latest_created), stamp), encode(merged)),
                )
            else:
                merged = _merge_turn_event(slim, old_event)
                self.db.execute("UPDATE events SET body=? WHERE id=?", (encode(merged), latest_id))
                for row in existing_rows[1:]:
                    self.db.execute("DELETE FROM events WHERE id=?", (row[0],))
        else:
            self.db.execute(
                "INSERT OR IGNORE INTO events VALUES(?,?,?,?,?)",
                (slim["id"], slim["scope"], slim["persona"], stamp, encode(slim)),
            )
        if self.source_withdrawals.has_withdrawn(event["scope"], [event]):
            return
        self.profiles.bind(event)
        self.native.register_scope(event)
        self.scheduling.ingest(event)

    def ingest(self, event):
        with self.transaction():
            self._ingest_one(event)

    def ingest_batch(self, events):
        if not events:
            return
        with self.transaction():
            for event in events:
                self._ingest_one(event)

    def events(self, scope, persona, limit=80):
        with self.lock:
            rows = self.db.execute(
                "SELECT body FROM events WHERE scope=? AND persona=? ORDER BY created DESC LIMIT ?",
                (scope, persona, limit),
            ).fetchall()
            return [json.loads(r[0]) for r in reversed(rows)]

    def batches(self, minimum):
        return self.scheduling.batches(minimum)

    def checkpoint(self, scope, persona, cursor):
        with self.lock, self.db:
            self.db.execute("INSERT OR REPLACE INTO checkpoints VALUES(?,?,?)", (scope, persona, cursor))
            self.db.execute(
                "UPDATE analysis_inbox SET processed=1 WHERE scope=? AND persona=? AND created<=?",
                (scope, persona, cursor),
            )

    def entries(self):
        with self.lock:
            result = []
            for row in self.db.execute(
                """SELECT e.body,
                CASE WHEN json_extract(e.body,'$.source_uids') IS NULL THEN p.body ELSE NULL END AS proposal
                FROM entries e LEFT JOIN proposals p ON p.id=json_extract(e.body,'$.proposal_id')"""
            ):
                entry = json.loads(row[0])
                if "source_uids" not in entry and row[1]:
                    entry.update(self.provenance(json.loads(row[1])))
                result.append(entry)
            return result

    def entries_for_scope(self, scope):
        with self.lock:
            result = []
            for row in self.db.execute(
                """SELECT e.body,
                CASE WHEN json_extract(e.body,'$.source_uids') IS NULL THEN p.body ELSE NULL END AS proposal
                FROM entries e
                LEFT JOIN proposals p ON p.id=json_extract(e.body,'$.proposal_id')
                WHERE json_extract(e.body,'$.scope')=?""",
                (scope,),
            ):
                entry = json.loads(row[0])
                if "source_uids" not in entry and row[1]:
                    entry.update(self.provenance(json.loads(row[1])))
                result.append(entry)
            return result

    def pending_proposals_by_categories(self, scope, persona, categories, limit=64, personas=None):
        cats = sorted(str(c) for c in categories if c)
        if not cats:
            return []
        p_list = list(dict.fromkeys(str(p) for p in (personas or (persona,)) if p))
        if not p_list:
            return []
        p_placeholders = ",".join("?" for _ in p_list)
        placeholders = ",".join("?" for _ in cats)
        with self.lock:
            rows = self.db.execute(
                f"""SELECT p.body FROM proposals p
                WHERE p.scope=? AND p.persona IN ({p_placeholders}) AND p.state IN ('pending','reviewed')
                  AND json_extract(p.body,'$.category') IN ({placeholders})
                  AND NOT EXISTS (SELECT 1 FROM review_claims c WHERE c.proposal=p.id)
                ORDER BY p.created DESC LIMIT ?""",
                (scope, *p_list, *cats, max(1, int(limit))),
            ).fetchall()
        return [json.loads(r[0]) for r in rows]

    @staticmethod
    def provenance(proposal):
        evidence = proposal.get("evidence", [])
        authors = sorted({e["member"] for e in evidence if e.get("member") and e.get("scope") == proposal["scope"]})
        return {
            "source_uids": authors,
            "provenance_complete": bool(evidence)
            and all(e.get("member") and e.get("scope") == proposal["scope"] for e in evidence),
        }

    def review_claim(self, pid):
        with self.lock:
            row = self.db.execute("SELECT job FROM review_claims WHERE proposal=?", (pid,)).fetchone()
            return row[0] if row else None

    def review_material(self, proposal, target_category):
        with self.lock:
            base = self.db.execute(
                "SELECT body FROM entries WHERE id=?", (proposal["entry_id"],)
            ).fetchone()
            target = None
            if target_category:
                target = self.db.execute(
                    """SELECT body FROM entries WHERE json_extract(body,'$.proposal_id')=?
                    AND json_extract(body,'$.scope')=? AND json_extract(body,'$.persona')=?
                    AND json_extract(body,'$.category')=?""",
                    (proposal["value"]["target_id"], proposal["scope"], proposal["persona"], target_category),
                ).fetchone()
                if target is None and target_category in PERSONA_ID_DECOUPLED_CATEGORIES:
                    target = self.db.execute(
                        """SELECT body FROM entries WHERE json_extract(body,'$.proposal_id')=?
                        AND json_extract(body,'$.scope')=? AND json_extract(body,'$.category')=?""",
                        (proposal["value"]["target_id"], proposal["scope"], target_category),
                    ).fetchone()
            return (json.loads(base[0]) if base else None, json.loads(target[0]) if target else None)

    def latest_personas(self):
        with self.lock:
            combined = {}
            for scope, persona, stamp in self.db.execute(
                """SELECT o.scope, o.persona, o.last_observed FROM observed_personas o JOIN
                (SELECT scope, max(last_observed) AS stamp FROM observed_personas GROUP BY scope) q
                ON o.scope=q.scope AND o.last_observed=q.stamp"""
            ).fetchall():
                combined[scope] = (float(stamp), persona)
            seeded = False
            try:
                seeded = bool(
                    self.db.execute(
                        "SELECT 1 FROM analysis_meta WHERE key='observed_personas_backfilled_v1'"
                    ).fetchone()
                )
            except sqlite3.OperationalError:
                seeded = False
            if seeded and combined:
                return {scope: persona for scope, (_stamp, persona) in combined.items()}
            legacy_rows = self.db.execute(
                """SELECT e.scope, e.persona, e.created FROM events e JOIN
                (SELECT scope, max(created) AS stamp FROM events WHERE json_extract(body,'$.kind')='observed' GROUP BY scope) q
                ON e.scope=q.scope AND e.created=q.stamp WHERE json_extract(e.body,'$.kind')='observed'"""
            ).fetchall()
            for scope, persona, stamp in legacy_rows:
                prev = combined.get(scope)
                if prev is None or float(stamp) > prev[0]:
                    combined[scope] = (float(stamp), persona)
            if combined and not seeded:
                try:
                    with self.transaction():
                        for scope, (stamp, persona) in combined.items():
                            self._record_observed_persona(scope, persona, stamp)
                        self.db.execute(
                            "INSERT OR REPLACE INTO analysis_meta VALUES('observed_personas_backfilled_v1',?)",
                            (str(time.time()),),
                        )
                except sqlite3.OperationalError:
                    pass
            return {scope: persona for scope, (_stamp, persona) in combined.items()}

    def latest_character_context(self, scope, persona):
        with self.lock:
            ctx_row = self.db.execute(
                "SELECT scope, persona, summary FROM persona_contexts WHERE scope=? AND persona=?",
                (scope, persona),
            ).fetchone()
            if ctx_row is None and persona:
                ctx_row = self.db.execute(
                    "SELECT scope, persona, summary FROM persona_contexts WHERE persona=? ORDER BY updated DESC LIMIT 1",
                    (persona,),
                ).fetchone()
            if ctx_row is not None and isinstance(ctx_row[2], str) and ctx_row[2].strip():
                return {
                    "scope": ctx_row[0],
                    "persona": ctx_row[1],
                    "context": {"persona_summary": ctx_row[2].strip()},
                }
            row = self.db.execute(
                """SELECT body FROM events
                WHERE scope=? AND persona=?
                AND json_extract(body,'$.context.persona_summary') IS NOT NULL
                AND length(trim(json_extract(body,'$.context.persona_summary')))>0
                ORDER BY created DESC LIMIT 1""",
                (scope, persona),
            ).fetchone()
            if row is None and persona:
                row = self.db.execute(
                    """SELECT body FROM events
                    WHERE persona=?
                    AND json_extract(body,'$.context.persona_summary') IS NOT NULL
                    AND length(trim(json_extract(body,'$.context.persona_summary')))>0
                    ORDER BY created DESC LIMIT 1""",
                    (persona,),
                ).fetchone()
            return json.loads(row[0]) if row else None

    def get(self, proposal_id):
        with self.lock:
            row = self.db.execute("SELECT body FROM proposals WHERE id=?", (proposal_id,)).fetchone()
            if not row:
                raise ValueError("proposal not found")
            return json.loads(row[0])

    def proposals(self, scope="", limit=100):
        with self.lock:
            rows = self.db.execute(
                "SELECT body FROM proposals WHERE (?='' OR scope=?) ORDER BY created DESC LIMIT ?",
                (scope, scope, limit),
            )
            return [json.loads(r[0]) for r in rows]

    def review_groups(self):
        with self.lock:
            return [
                dict(r)
                for r in self.db.execute("""SELECT scope,persona,json_extract(body,'$.member') AS member,
                count(*) AS count,sum(state='reviewed') AS reviewed,min(created) AS oldest,
                group_concat(DISTINCT json_extract(body,'$.category')) AS categories
                FROM proposals WHERE state IN ('pending','reviewed') GROUP BY scope,persona,member ORDER BY oldest""")
            ]

    def proposal_counts(self, *, readonly=False):
        if readonly:
            with self.readonly_connection() as db:
                return dict(db.execute("SELECT state,count(*) FROM proposals GROUP BY state").fetchall())
        with self.lock:
            return dict(self.db.execute("SELECT state,count(*) FROM proposals GROUP BY state").fetchall())

    def review_group(self, scope, persona, member, page=1):
        page = max(1, min(10000, int(page)))
        with self.lock:
            args = (scope, persona, member)
            condition = "scope=? AND persona=? AND json_extract(body,'$.member')=? AND state IN ('pending','reviewed')"
            total = self.db.execute("SELECT count(*) FROM proposals WHERE " + condition, args).fetchone()[0]
            rows = self.db.execute(
                "SELECT body FROM proposals WHERE " + condition + " ORDER BY created LIMIT 30 OFFSET ?",
                (*args, (page - 1) * 30),
            ).fetchall()
            return {"total": total, "page": page, "page_size": 30, "proposals": [json.loads(r[0]) for r in rows]}

    def apply_batch(self, prepared, actor):
        with self.transaction():
            return [self.apply(pid, actor, stamp, automatic_affection=automatic) for pid, stamp, automatic in prepared]

    def reject_batch(self, prepared, actor, reason):
        with self.transaction():
            return [
                self.review(pid, {"verdict": "reject", "reason": reason, "risks": []}, actor, stamp)
                for pid, stamp in prepared
            ]

    def _audit(self, p, action, actor, body=None):
        self.db.execute(
            "INSERT INTO audit(proposal,action,actor,created,body) VALUES(?,?,?,?,?)",
            (p["id"], action, actor, time.time(), encode(body or {})),
        )

    def _save(self, p):
        if p["state"] != "pending":
            p.pop(DEFER_FINGERPRINT, None)
        p["updated"] = max(time.time(), math.nextafter(p["updated"], math.inf))
        self.db.execute(
            "UPDATE proposals SET state=?,updated=?,body=? WHERE id=?", (p["state"], p["updated"], encode(p), p["id"])
        )

    def _refresh_pending_evidence(self, old, data, before, source):
        previous_sources = dict(self.db.execute(
            """SELECT message_id,event_id FROM proposal_evidence_sources
            WHERE proposal=? AND message_id IN (SELECT value FROM json_each(?))""",
            (old["id"], encode([row["message_id"] for row in data["evidence"]])),
        ))
        updated = pending_evidence_update(old, data, before, source, previous_sources)
        if updated is None:
            return

        previous = old["evidence"]
        previous_reason = old["reason"]
        retained = {row["message_id"] for row in updated["evidence"]}
        self.db.executemany(
            "INSERT OR REPLACE INTO proposal_evidence_sources VALUES(?,?,?)",
            [(old["id"], row["message_id"], row["id"]) for row in previous if row["message_id"] not in retained],
        )
        old.update(updated)
        old.pop(DEFER_FINGERPRINT, None)
        self._save(old)
        current = {row["id"]: row for row in old["evidence"]}
        self._audit(old, "evidence_updated", source, {
            "previous": [row["id"] for row in previous],
            "current": list(current),
            "previous_reason": previous_reason,
            "superseded": [row["id"] for row in previous if current.get(row["id"]) != row],
        })

    def propose(self, data, mode, source):
        if data.get("category") in {
            "scene_pattern",
            "scene_adjustment",
            "expression_style",
            "expression_adjustment",
        } and mode not in {"llm", "llm_then_human"}:
            raise ValueError("scene learning requires independent LLM review")
        if mode == "auto" and data.get("category") != "affection":
            raise ValueError("automatic mode is only supported for affection")
        if not policy_allowed(data):
            raise ValueError("fixed personality policy rejects proposal")
        with self.transaction():
            if self.source_withdrawals.has_withdrawn(data["scope"], data["evidence"]):
                raise Conflict("proposal cites a withdrawn source; regenerate from remaining evidence")
            key = entry_key(*(data[k] for k in ("scope", "persona", "member", "category", "key")))
            row = self.db.execute("SELECT body FROM entries WHERE id=?", (key,)).fetchone()
            before = json.loads(row[0]) if row else None
            if data["category"] == "affection":
                identity = data["value"].get("character_key") or data["persona"]
                if any(
                    self.db.execute(
                        "SELECT 1 FROM affection_source_claims WHERE scope=? AND persona=? AND member=? AND message_id=?",
                        (data["scope"], identity, data["member"], e["message_id"]),
                    ).fetchone()
                    for e in data["evidence"]
                ):
                    raise Conflict("affection evidence was already used; collect fresh sources")
            # Repeated batches cannot create identical pending or active proposals.
            for record in self.db.execute(
                "SELECT body FROM proposals WHERE json_extract(body,'$.entry_id')=? ORDER BY created DESC", (key,)
            ):
                old = json.loads(record[0])
                if (
                    (mode == "auto" or bool(data.get("auto_guard_reason")))
                    and data["category"] == "affection"
                    and old["entry_id"] == key
                    and old["state"] in {"rejected", "rolled_back", "archived"}
                    and {e["message_id"] for e in old["evidence"]} & {e["message_id"] for e in data["evidence"]}
                ):
                    raise Conflict("automatic affection requires fresh evidence after rejection or rollback")
                same_base = data["category"] != "participation" or (old["baseline"], old["host_version"]) == (
                    data["baseline"],
                    data["host_version"],
                )
                still_pending = old["state"] in {"pending", "reviewed"} and old["base_revision"] == (
                    before["revision"] if before else 0
                )
                still_active = (
                    old["state"] == "applied"
                    and before
                    and before["active"]
                    and before["proposal_id"] == old["id"]
                    and (before.get("category") == "affection" or before["expires"] > time.time())
                )
                if (
                    old["entry_id"] == key
                    and old["value"] == data["value"]
                    and same_base
                    and (still_pending or still_active)
                ):
                    if old["state"] == "pending" and still_pending and not llm_approved(old) and mode != "auto":
                        self._refresh_pending_evidence(old, data, before, source)
                    return old
            now = time.time()
            p = {
                **data,
                "id": uuid.uuid4().hex,
                "entry_id": key,
                "before": before,
                "base_revision": before["revision"] if before else 0,
                "state": "pending",
                "mode": mode,
                "source": source,
                "created": now,
                "updated": now,
                "reviews": [],
                "evaluation": {"status": "not_validated", "note": "审查意见不是效果验证；应用后需观察真实互动。"},
            }
            self.db.execute(
                "INSERT INTO proposals VALUES(?,?,?,?,?,?,?)",
                (p["id"], p["scope"], p["persona"], p["state"], now, now, encode(p)),
            )
            self._audit(p, "proposed", source)
            return p

    def review(self, proposal_id, result, actor, expected_updated, *, evidence_fingerprint=None, owner=None):
        with self.transaction():
            p = self.get(proposal_id)
            if p["state"] not in {"pending", "reviewed"} or p["updated"] != expected_updated:
                raise Conflict("proposal changed while review was running")
            is_llm = actor.startswith("llm:")
            if is_llm and self.review_claim(proposal_id) not in (None, owner):
                raise Conflict("proposal is reserved by a review batch")
            p["reviews"].append({**result, "actor": actor, "created": time.time()})
            p["state"] = (
                "rejected"
                if result["verdict"] == "reject"
                else "reviewed"
                if result["verdict"] == "approve"
                else "pending"
            )
            if p["state"] == "rejected":
                self.db.execute("DELETE FROM review_claims WHERE proposal=?", (p["id"],))
            p.pop(DEFER_FINGERPRINT, None)
            if is_llm and result["verdict"] == "defer" and evidence_fingerprint:
                p[DEFER_FINGERPRINT] = evidence_fingerprint
            self._save(p)
            audit = {**result, "evidence_fingerprint": evidence_fingerprint} if p.get(DEFER_FINGERPRINT) else result
            self._audit(p, "review", actor, audit)
            return p

    def invalidate_review_defer(self, proposal_id, fingerprint):
        if not fingerprint:
            return
        with self.transaction():
            self.db.execute(
                """UPDATE proposals SET body=json_remove(body,'$.review_defer_fingerprint')
                WHERE id=? AND state='pending' AND json_extract(body,'$.review_defer_fingerprint')=?""",
                (proposal_id, fingerprint),
            )

    def pending_affection(self):
        with self.lock:
            return [
                json.loads(r[0])
                for r in self.db.execute("""SELECT p.body FROM proposals p
                WHERE p.state IN ('pending','reviewed') AND json_extract(p.body,'$.category')='affection'
                AND NOT EXISTS (SELECT 1 FROM review_claims WHERE proposal=p.id)
                ORDER BY p.created LIMIT 500""")
            ]

    def pending_profiles(self):
        with self.lock:
            return [
                json.loads(r[0])
                for r in self.db.execute("""SELECT body FROM proposals WHERE state IN ('pending','reviewed')
                AND json_extract(body,'$.category') IN ('style','typing_habit','preference','expression_example') ORDER BY created DESC,rowid DESC""")
            ]

    def pending_catchup_proposals(self, limit=200, *, after=None):
        cursor = ""
        args = ()
        if after is not None:
            cursor = "AND (p.created,p.rowid)>(?,coalesce((SELECT rowid FROM proposals WHERE id=?),0))"
            args = after
        with self.lock:
            return [
                json.loads(r[0])
                for r in self.db.execute(
                    f"""SELECT p.body FROM proposals p
                    WHERE (p.state='pending' OR (p.state='reviewed' AND json_extract(p.body,'$.mode')='llm'))
                    AND NOT EXISTS (SELECT 1 FROM review_claims WHERE proposal=p.id)
                    {cursor}
                    ORDER BY p.created ASC, p.rowid ASC LIMIT ?""",
                    (*args, int(limit)),
                )
            ]

    def affection_daily_usage(self, scope, identity, member, *, window_seconds=86400, now=None):
        cutoff = (time.time() if now is None else float(now)) - max(1.0, float(window_seconds))
        total_abs = Decimal(0)
        count = 0
        with self.lock:
            rows = self.db.execute(
                """SELECT json_extract(body,'$.value.experience_delta'),
                          json_extract(body,'$.value.character_key'),
                          persona
                   FROM proposals
                   WHERE scope=? AND state='applied'
                     AND json_extract(body,'$.category')='affection'
                     AND json_extract(body,'$.member')=?
                     AND coalesce(json_extract(body,'$.applied_at'), updated) >= ?""",
                (scope, member, cutoff),
            ).fetchall()
        for raw_delta, char_key, persona in rows:
            row_identity = char_key or persona
            if row_identity != identity:
                continue
            if raw_delta is None:
                continue
            try:
                total_abs += abs(Decimal(str(raw_delta)))
            except Exception:
                continue
            count += 1
        return total_abs, count

    def escalate_affection_review(self, proposal_id, expected_updated, reason):
        with self.transaction():
            p = self.get(proposal_id)
            if p["category"] != "affection" or p["state"] not in {"pending", "reviewed"} or p["updated"] != expected_updated:
                raise Conflict("affection proposal changed")
            changed = False
            if p.get("auto_guard_reason") != reason:
                p["auto_guard_reason"] = reason
                changed = True
            if p["mode"] == "auto":
                p["previous_mode"] = p["mode"]
                p["mode"] = "llm_then_human"
                changed = True
            if changed:
                self._save(p)
                self._audit(p, "auto_guard_escalated", "system:affection-guard", {"reason": reason, "mode": p["mode"]})
            return p

    def adopt_profile_llm_mode(self, proposal_id, expected_updated):
        with self.transaction():
            p = self.get(proposal_id)
            if (
                p["category"] not in MEMBER_PROFILES
                or p["state"] not in {"pending", "reviewed"}
                or p["updated"] != expected_updated
            ):
                raise Conflict("member proposal changed")
            if is_free_text_typing_habit(p["category"], p.get("value")):
                if p["mode"] == "llm":
                    previous = p["mode"]
                    p["mode"] = "llm_then_human"
                    self._save(p)
                    self._audit(
                        p,
                        "review_mode_changed",
                        "system:member-review-policy",
                        {"before": previous, "after": "llm_then_human"},
                    )
                return p
            if p["mode"] != "llm":
                previous = p["mode"]
                p["mode"] = "llm"
                self._save(p)
                self._audit(
                    p, "review_mode_changed", "system:member-review-policy", {"before": previous, "after": "llm"}
                )
            return p

    def apply(
        self,
        proposal_id,
        actor,
        expected_updated,
        *,
        automatic_affection=False,
        owner=None,
        auto_review_threshold=AUTO_AFFECTION_REVIEW_THRESHOLD,
        auto_daily_limit=AUTO_AFFECTION_DAILY_ABS_LIMIT,
        auto_daily_max_count=AUTO_AFFECTION_DAILY_MAX_COUNT,
    ):
        with self.transaction():
            p = self.get(proposal_id)
            claim = self.review_claim(proposal_id)
            if claim is not None and claim != owner:
                raise Conflict("proposal is reserved by a review batch")
            if automatic_affection and p["category"] != "affection":
                raise Conflict("automatic mode is only supported for affection")
            if p["mode"] == "auto" and not automatic_affection:
                raise Conflict("automatic affection requires current configuration authorization")
            if not policy_allowed(p):
                raise Conflict("fixed personality policy rejects proposal")
            if p["updated"] != expected_updated or p["state"] not in {"pending", "reviewed"}:
                raise Conflict("proposal is no longer applicable")
            if self.source_withdrawals.has_withdrawn(p["scope"], p["evidence"]):
                raise Conflict("proposal cites a withdrawn source")
            approved = llm_approved(p)
            if is_free_text_typing_habit(p["category"], p.get("value")) and not actor.startswith("human:"):
                raise Conflict("human approval required")
            if not automatic_affection and p["mode"] in {"llm", "llm_then_human"} and not approved:
                raise Conflict("LLM approval required")
            if not automatic_affection and p["mode"] != "llm" and not actor.startswith("human:"):
                raise Conflict("human approval required")
            old_row = self.db.execute("SELECT body FROM entries WHERE id=?", (p["entry_id"],)).fetchone()
            old = json.loads(old_row[0]) if old_row else None
            if (old["revision"] if old else 0) != p["base_revision"]:
                raise Conflict("learned value changed; regenerate proposal")
            if p["category"] == "affection":
                sources = sorted({e["message_id"] for e in p["evidence"]})
                affection_identity = p["value"].get("character_key") or p["persona"]
                if automatic_affection:
                    if p.get("auto_guard_reason"):
                        raise Conflict("affection proposal requires review")
                    try:
                        delta_abs = abs(Decimal(str(p["value"].get("experience_delta", 0))))
                    except Exception:
                        raise Conflict("invalid affection delta") from None
                    if delta_abs >= Decimal(str(auto_review_threshold)):
                        raise Conflict("large affection delta requires review")
                    used_abs, used_count = self.affection_daily_usage(p["scope"], affection_identity, p["member"])
                    if used_abs + delta_abs > Decimal(str(auto_daily_limit)) or used_count >= int(auto_daily_max_count):
                        raise Conflict("daily automatic affection limit reached")
                for message_id in sources:
                    if self.db.execute(
                        "SELECT 1 FROM affection_source_claims WHERE scope=? AND persona=? AND member=? AND message_id=?",
                        (p["scope"], affection_identity, p["member"], message_id),
                    ).fetchone():
                        raise Conflict("affection evidence was already used; regenerate proposal with fresh sources")
                for message_id in sources:
                    self.db.execute(
                        "INSERT INTO affection_source_claims VALUES(?,?,?,?,?)",
                        (p["scope"], affection_identity, p["member"], message_id, p["id"]),
                    )
            entry = {
                k: p[k] for k in ("scope", "persona", "member", "category", "key", "value", "baseline", "host_version")
            }
            if p.get("persona_id"):
                entry["persona_id"] = p["persona_id"]
            if "profile_policy" in p:
                entry["profile_policy"] = p["profile_policy"]
            if "scene_policy" in p:
                entry["scene_policy"] = p["scene_policy"]
            if "expression_policy" in p:
                entry["expression_policy"] = p["expression_policy"]
            entry.update(self.provenance(p))
            entry.update(
                id=p["entry_id"],
                revision=p["base_revision"] + 1,
                proposal_id=p["id"],
                expires=time.time() + p["days"] * 86400,
                active=True,
                state_updated_at=time.time(),
            )
            if p["category"] == "affection":
                entry["tone_updated_at"] = time.time()
            self.db.execute("INSERT OR REPLACE INTO entries VALUES(?,?)", (entry["id"], encode(entry)))
            p["state"], p["applied_revision"], p["applied_at"] = "applied", entry["revision"], time.time()
            if automatic_affection:
                p["previous_mode"] = p["mode"]
                p["mode"] = "auto"
            p["applied_by"] = actor
            self.db.execute("DELETE FROM review_claims WHERE proposal=?", (p["id"],))
            self._save(p)
            self._audit(p, "applied", actor)
            return p

    def rollback(self, proposal_id, actor, expected_updated=None):
        with self.transaction():
            p = self.get(proposal_id)
            if expected_updated is not None and p["updated"] != expected_updated:
                raise Conflict("proposal changed; refresh before rollback")
            row = self.db.execute("SELECT body FROM entries WHERE id=?", (p["entry_id"],)).fetchone()
            current = json.loads(row[0]) if row else {}
            if (
                p["state"] != "applied"
                or current.get("revision") != p["applied_revision"]
                or current.get("proposal_id") != p["id"]
            ):
                raise Conflict("a later change exists; rollback that change first")
            restored = dict(p["before"] or current)
            restored.update(revision=current["revision"] + 1, active=bool(p["before"] and p["before"].get("active")))
            if p["category"] == "affection" and (p["before"] is None or not restored["active"]):
                from .affection import state as affection_state

                prev_val = restored.get("value")
                char_key = prev_val.get("character_key") if isinstance(prev_val, dict) else None
                restored["value"] = affection_state({"character_key": char_key} if char_key else None)
            if not policy_allowed(restored):
                restored["active"] = False
            self.db.execute("UPDATE entries SET body=? WHERE id=?", (encode(restored), p["entry_id"]))
            # Re-link the prior active applied version so stacked rollbacks remain possible;
            # never mutate terminal/rolled-back predecessors or abort rollback if pruned (>32 hops).
            if (
                isinstance(p.get("before"), dict)
                and restored.get("active")
                and isinstance(p["before"].get("proposal_id"), str)
                and p["before"]["proposal_id"]
                and not p["before"]["proposal_id"].startswith("legacy:")
            ):
                prev_row = self.db.execute(
                    "SELECT body FROM proposals WHERE id=?", (p["before"]["proposal_id"],)
                ).fetchone()
                if prev_row is not None:
                    previous = json.loads(prev_row[0])
                    if previous.get("state") == "applied":
                        previous["applied_revision"] = restored["revision"]
                        self._save(previous)
            p["state"] = "rolled_back"
            self.db.execute("DELETE FROM affection_source_claims WHERE proposal=?", (p["id"],))
            p["rolled_back_by"], p["rolled_back_at"] = actor, time.time()
            self._save(p)
            self._audit(p, "rolled_back", actor)
            return p

    def purge(self, scope):
        with self.transaction():
            self.automatic_reviews.purge(scope)
            self.scenes.purge(scope)
            self.expressions.purge(scope)
            entry_ids = [
                r[0]
                for r in self.db.execute(
                    "SELECT id FROM entries WHERE json_extract(body,'$.scope')=?", (scope,)
                ).fetchall()
            ]
            proposal_ids = [
                r[0]
                for r in self.db.execute("SELECT id FROM proposals WHERE scope=?", (scope,)).fetchall()
            ]
            for pid in proposal_ids:
                self.db.execute("DELETE FROM audit WHERE proposal=?", (pid,))
                self.db.execute("DELETE FROM proposal_evidence_sources WHERE proposal=?", (pid,))
            for eid in entry_ids:
                self.db.execute("DELETE FROM audit WHERE proposal=?", (eid,))
            self.db.execute("DELETE FROM entries WHERE json_extract(body,'$.scope')=?", (scope,))
            self.db.execute("DELETE FROM affection_source_claims WHERE scope=?", (scope,))
            self.db.execute("DELETE FROM persona_contexts WHERE scope=?", (scope,))
            self.db.execute("DELETE FROM observed_personas WHERE scope=?", (scope,))
            for table in (
                "events",
                "proposals",
                "withdrawn_review_sources",
                "checkpoints",
                "profile_raw",
                "profile_targets",
                "profile_messages",
                "native_scope_registry",
                "native_receipts",
                "legacy_archive",
                "analysis_inbox",
                "analysis_runs",
            ):
                self.db.execute(f"DELETE FROM {table} WHERE scope=?", (scope,))
            self.db.execute("DELETE FROM analysis_sources WHERE scope=?", (scope,))
            self.db.execute("DELETE FROM reply_usage WHERE scope=?", (scope,))
            self.db.execute("DELETE FROM reply_usage_refs WHERE receipt NOT IN (SELECT id FROM reply_usage)")
            self.db.execute("DELETE FROM console_tasks WHERE scope=?", (scope,))
            self.db.execute("DELETE FROM review_batches WHERE scope=?", (scope,))
            self.db.execute("DELETE FROM review_claims WHERE scope=?", (scope,))
            self.db.execute("DELETE FROM horizons_reflections WHERE scope=?", (scope,))
            self.db.execute("DELETE FROM member_privacy_mutes WHERE scope=?", (scope,))
            self._local_privacy_mutes = {pair for pair in self._local_privacy_mutes if pair[0] != str(scope)}
            self.db.execute("DELETE FROM llm_usage_stats WHERE scope=?", (scope,))

    def set_local_privacy_mute(self, scope: str, member: str, muted: bool, *, actor: str = "") -> dict:
        now = time.time()
        pair = (str(scope), str(member))
        with self.transaction():
            self.db.execute(
                "INSERT OR REPLACE INTO member_privacy_mutes(scope,member,muted,updated,actor) VALUES(?,?,?,?,?)",
                (pair[0], pair[1], 1 if muted else 0, now, str(actor or "")),
            )
            if muted:
                self._local_privacy_mutes.add(pair)
            else:
                self._local_privacy_mutes.discard(pair)
        return {"scope": pair[0], "member": pair[1], "muted": bool(muted), "updated": now}

    def is_local_privacy_muted(self, scope: str, member: str) -> bool:
        if not scope or not member:
            return False
        return (str(scope), str(member)) in self._local_privacy_mutes

    def count_member_corrections_today(self, scope: str, actor: str) -> int:
        cutoff = time.time() - 86400
        with self.lock:
            row = self.db.execute(
                "SELECT count(*) FROM proposals WHERE scope=? AND created>=? "
                "AND json_extract(body,'$.submitted_by')=?",
                (str(scope), cutoff, str(actor)),
            ).fetchone()
            return int(row[0]) if row else 0

    def count_event_bus_proposals_today(self, scope: str) -> int:
        cutoff = time.time() - 86400
        with self.lock:
            row = self.db.execute(
                "SELECT count(*) FROM proposals WHERE scope=? AND created>=? "
                "AND json_extract(body,'$.source_kind') LIKE 'event_bus:%'",
                (str(scope), cutoff),
            ).fetchone()
            return int(row[0]) if row else 0

    def jargon_heat_metrics(self, scope: str, entries: list[dict], *, window_days: int = 14) -> dict[str, dict]:
        """Compute read-only heat score, recent usage count, and first-seen timestamp per jargon entry."""
        if not entries:
            return {}
        now = time.time()
        cutoff = now - max(1, int(window_days)) * 86400
        entry_ids = [str(e.get("id") or "") for e in entries if e.get("id")]
        metrics: dict[str, dict] = {}
        try:
            with self.readonly_connection() as db:
                # 1. Earliest proposal created timestamp & proposal ids per entry_id
                first_seen_map: dict[str, float] = {}
                proposal_ids_by_entry: dict[str, list[str]] = {}
                if entry_ids:
                    placeholders = ",".join("?" for _ in entry_ids)
                    for row in db.execute(
                        f"SELECT id, json_extract(body,'$.entry_id') AS eid, created FROM proposals "
                        f"WHERE json_extract(body,'$.entry_id') IN ({placeholders})",
                        entry_ids,
                    ).fetchall():
                        eid = str(row["eid"] or "")
                        ts = float(row["created"] or 0.0)
                        if eid:
                            proposal_ids_by_entry.setdefault(eid, []).append(str(row["id"] or ""))
                            if ts > 0 and (eid not in first_seen_map or ts < first_seen_map[eid]):
                                first_seen_map[eid] = ts

                # 2. Recent reply_usage hits per proposal_id
                all_pids = [pid for pids in proposal_ids_by_entry.values() for pid in pids if pid]
                usage_hits_by_pid: dict[str, int] = {}
                for offset in range(0, len(all_pids), 300):
                    batch = all_pids[offset : offset + 300]
                    ph = ",".join("?" for _ in batch)
                    for row in db.execute(
                        f"SELECT r.source_id, count(*) AS cnt FROM reply_usage_refs r "
                        f"JOIN reply_usage u ON u.id=r.receipt "
                        f"WHERE u.scope=? AND u.created>=? AND r.source_id IN ({ph}) GROUP BY r.source_id",
                        (scope, cutoff, *batch),
                    ).fetchall():
                        usage_hits_by_pid[str(row["source_id"])] = int(row["cnt"] or 0)

                # 3. Recent observed messages & profile_messages mentioning each jargon term
                recent_texts: list[str] = []
                for row in db.execute(
                    "SELECT json_extract(body,'$.text') AS txt FROM events "
                    "WHERE scope=? AND created>=? ORDER BY created DESC LIMIT 400",
                    (scope, cutoff),
                ).fetchall():
                    if row["txt"]:
                        recent_texts.append(str(row["txt"]))
                for row in db.execute(
                    "SELECT json_extract(body,'$.text') AS txt FROM profile_messages "
                    "WHERE scope=? AND created>=? ORDER BY created DESC LIMIT 400",
                    (scope, cutoff),
                ).fetchall():
                    if row["txt"]:
                        recent_texts.append(str(row["txt"]))

                from .contract import jargon_matches

                for e in entries:
                    eid = str(e.get("id") or "")
                    term = str(e.get("key") or "")
                    pids = proposal_ids_by_entry.get(eid, [])
                    reply_hits = sum(usage_hits_by_pid.get(pid, 0) for pid in pids)
                    msg_hits = sum(1 for txt in recent_texts if jargon_matches(term, txt))
                    recent_use = reply_hits + msg_hits
                    first_seen = first_seen_map.get(eid) or float(e.get("state_updated_at") or now)
                    updated_at = float(e.get("state_updated_at") or first_seen)
                    age_days = max(0.0, (now - updated_at) / 86400.0)
                    freshness = max(0.0, 15.0 * (1.0 - min(age_days, 30.0) / 30.0))
                    rev_bonus = min(15.0, max(0, int(e.get("revision") or 1) - 1) * 5.0)
                    use_score = min(70.0, recent_use * 7.0)
                    heat = round(min(100.0, use_score + rev_bonus + freshness), 1)
                    metrics[eid] = {
                        "heat_score": heat,
                        "recent_use_count": int(recent_use),
                        "first_seen_at": float(first_seen),
                    }
        except Exception:
            for e in entries:
                eid = str(e.get("id") or "")
                first_seen = float(e.get("state_updated_at") or now)
                metrics[eid] = {
                    "heat_score": 0.0,
                    "recent_use_count": 0,
                    "first_seen_at": first_seen,
                }
        return metrics

    def recent_applied_proposals(self, allowed_scopes, limit: int = 10) -> list[dict]:
        scopes = list(allowed_scopes or ())
        if not scopes:
            return []
        max_rows = max(1, min(30, int(limit or 10)))
        with self.lock:
            rows = self.db.execute(
                "SELECT body FROM proposals WHERE state='applied' "
                "AND scope IN (SELECT value FROM json_each(?)) "
                "ORDER BY coalesce(json_extract(body,'$.applied_at'), updated) DESC LIMIT ?",
                (encode(scopes), max_rows),
            ).fetchall()
            out = []
            for r in rows:
                p = json.loads(r[0])
                out.append(self.console.summary(p))
            return out

    def restore_version(self, proposal_id: str, actor: str, expected_updated=None, *, reason: str = "") -> dict:
        """Restore an entry to any previously applied historical proposal revision."""
        with self.transaction():
            target = self.get(proposal_id)
            if expected_updated is not None and target["updated"] != expected_updated:
                raise Conflict("proposal changed; refresh before restore")
            if target["state"] not in {"applied", "rolled_back"} or not target.get("applied_revision"):
                raise Conflict("仅支持恢复曾经已生效的历史修订版本")
            if not policy_allowed(target):
                raise Conflict("该历史版本不符合当前固定人格红线，禁止恢复")
            row = self.db.execute("SELECT body FROM entries WHERE id=?", (target["entry_id"],)).fetchone()
            current = json.loads(row[0]) if row else None
            if (
                current is not None
                and current.get("active")
                and current.get("proposal_id") == target["id"]
                and current.get("revision") == target.get("applied_revision")
            ):
                raise Conflict("当前生效版本已是该历史修订，无需重复恢复")

            now = time.time()
            from_rev = int(current["revision"]) if current else 0
            next_rev = from_rev + 1

            # Demote the previously active proposal (if distinct) to rolled_back so history stays consistent
            prev_pid = str(current.get("proposal_id") or "") if current else ""
            if prev_pid and prev_pid != target["id"] and not prev_pid.startswith("legacy:"):
                prev_row = self.db.execute("SELECT body FROM proposals WHERE id=?", (prev_pid,)).fetchone()
                if prev_row is not None:
                    prev_prop = json.loads(prev_row[0])
                    if prev_prop.get("state") == "applied":
                        prev_prop["state"] = "rolled_back"
                        prev_prop["rolled_back_by"] = actor
                        prev_prop["rolled_back_at"] = now
                        self._save(prev_prop)

            restored = {
                k: target[k]
                for k in ("scope", "persona", "member", "category", "key", "value", "baseline", "host_version")
            }
            for policy_key in ("profile_policy", "scene_policy", "expression_policy"):
                if policy_key in target:
                    restored[policy_key] = target[policy_key]
            restored.update(self.provenance(target))
            restored.update(
                id=target["entry_id"],
                revision=next_rev,
                proposal_id=target["id"],
                expires=now + target["days"] * 86400,
                active=True,
                state_updated_at=now,
                restored_from_proposal_id=target["id"],
            )
            if target["category"] == "affection":
                restored["tone_updated_at"] = now
            self.db.execute("INSERT OR REPLACE INTO entries VALUES(?,?)", (restored["id"], encode(restored)))

            target["state"] = "applied"
            target["applied_revision"] = next_rev
            target["applied_at"] = now
            target["applied_by"] = actor
            target["restored_at"] = now
            target["restored_by"] = actor
            self._save(target)
            self._audit(
                target,
                "restored_version",
                actor,
                {
                    "from_revision": from_rev,
                    "to_revision": next_rev,
                    "replaced_proposal": prev_pid,
                    "reason": str(reason or "人工恢复历史版本")[:500],
                },
            )
            return target

    def record_horizons_reflection(
        self,
        *,
        scope: str,
        persona: str,
        member: str,
        topic: str,
        summary: str,
        sentiment: str = "positive",
    ) -> dict:
        rec_id = "href:" + uuid.uuid4().hex
        created = time.time()
        with self.transaction():
            self.db.execute(
                "INSERT INTO horizons_reflections(id,scope,persona,member,topic,summary,sentiment,created) "
                "VALUES(?,?,?,?,?,?,?,?)",
                (rec_id, scope, persona, member, topic, summary, sentiment, created),
            )
        return {
            "id": rec_id,
            "scope": scope,
            "persona": persona,
            "member": member,
            "topic": topic,
            "summary": summary,
            "sentiment": sentiment,
            "created": created,
        }

    def recent_horizons_reflections(
        self,
        scope: str,
        persona: str = "",
        *,
        member: str = "",
        limit: int = 40,
        days: int = 90,
        readonly: bool = False,
    ) -> list[dict]:
        cutoff = time.time() - max(1, int(days)) * 86400
        max_rows = max(1, min(200, int(limit or 40)))
        sql = (
            "SELECT id,scope,persona,member,topic,summary,sentiment,created FROM horizons_reflections "
            "WHERE scope=? AND (?='' OR persona=?) AND (?='' OR member=?) AND created>=? "
            "ORDER BY created DESC LIMIT ?"
        )
        params = (scope, persona, persona, member, member, cutoff, max_rows)
        if readonly:
            with self.readonly_connection() as db:
                rows = db.execute(sql, params).fetchall()
        else:
            with self.lock:
                rows = self.db.execute(sql, params).fetchall()
        return [dict(r) for r in rows]

    def latest_baselines(self):
        with self.lock:
            rows = self.db.execute("""SELECT e.scope,e.persona,
                json_extract(e.body,'$.baseline') AS baseline,
                json_extract(e.body,'$.host_version') AS host_version
                FROM events e JOIN
                (SELECT scope,persona,max(created) AS stamp FROM events GROUP BY scope,persona) q
                ON e.scope=q.scope AND e.persona=q.persona AND e.created=q.stamp""").fetchall()
            return {
                (r[0], r[1]): (r[2], r[3])
                for r in rows
                if r[2] is not None and r[3] is not None
            }

    def archive_stale_proposals(
        self,
        *,
        current_personas=None,
        latest_baselines=None,
        now=None,
        actor="system:auto-archive",
        scope="",
        include_policy_invalid=False,
        include_revision_changed=False,
        require_known_baseline=True,
    ):
        """Transition stale pending/reviewed proposals to archived with audit trail."""
        stamp = time.time() if now is None else float(now)
        archived = []
        reasons: dict[str, int] = {}
        with self.transaction():
            personas = (
                dict(self.latest_personas())
                if current_personas is None
                else {**self.latest_personas(), **current_personas}
            )
            baselines = (
                dict(self.latest_baselines())
                if latest_baselines is None
                else {**self.latest_baselines(), **latest_baselines}
            )
            active_claims = {
                r[0]
                for r in self.db.execute(
                    """SELECT c.proposal FROM review_claims c
                    JOIN review_batches j ON j.id=c.job
                    WHERE j.status IN ('queued','running','pausing','cancelling')"""
                ).fetchall()
            }
            if scope:
                rows = self.db.execute(
                    "SELECT body FROM proposals WHERE scope=? AND state IN ('pending','reviewed')",
                    (scope,),
                ).fetchall()
            else:
                rows = self.db.execute(
                    "SELECT body FROM proposals WHERE state IN ('pending','reviewed')"
                ).fetchall()
            native_scopes = self.native.scopes()
            def _logical_pid(sc, per, explicit=""):
                pid = clean_persona_id(explicit)
                if pid:
                    return pid
                info = native_scopes.get((sc, per))
                if isinstance(info, dict):
                    return clean_persona_id(info.get("persona_id"))
                return ""
            for row in rows:
                p = json.loads(row[0])
                if p["id"] in active_claims:
                    continue
                reason = ""
                if include_policy_invalid and not policy_allowed(p):
                    reason = "policy_invalid"
                elif personas.get(p["scope"]) is not None and personas.get(p["scope"]) != p["persona"]:
                    same_logical = False
                    if p.get("category") in PERSONA_ID_DECOUPLED_CATEGORIES:
                        cur_pid = _logical_pid(p["scope"], personas.get(p["scope"]))
                        prop_pid = _logical_pid(p["scope"], p["persona"], p.get("persona_id", ""))
                        same_logical = bool(cur_pid and (prop_pid == cur_pid or p["persona"] == cur_pid))
                    if not same_logical:
                        reason = "persona_changed"
                elif p["created"] + p["days"] * 86400 <= stamp:
                    reason = "expired"
                elif include_revision_changed:
                    entry_row = self.db.execute(
                        "SELECT json_extract(body,'$.revision') FROM entries WHERE id=?",
                        (p["entry_id"],),
                    ).fetchone()
                    if (entry_row[0] if entry_row else 0) != p["base_revision"]:
                        reason = "revision_changed"
                if not reason and p["category"] == "participation":
                    pair = (p["scope"], p["persona"])
                    if pair in baselines:
                        if baselines[pair] != (p["baseline"], p["host_version"]):
                            reason = "baseline_changed"
                    elif not require_known_baseline:
                        reason = "baseline_changed"
                if not reason:
                    continue
                p.update(
                    previous_state=p["state"],
                    state="archived",
                    archive_reason=reason,
                    archived_at=stamp,
                    archived_by=actor,
                )
                self.db.execute("DELETE FROM review_claims WHERE proposal=?", (p["id"],))
                self._save(p)
                self._audit(p, "archive", actor, {"reason": reason})
                archived.append(p["id"])
                reasons[reason] = reasons.get(reason, 0) + 1
        return {"count": len(archived), "archived": archived, "reasons": reasons}

    def _protected_applied_proposal_ids(self):
        protected = set()
        frontier = set()
        for row in self.db.execute("SELECT body FROM entries").fetchall():
            try:
                entry = json.loads(row[0])
            except (TypeError, ValueError):
                continue
            pid = entry.get("proposal_id")
            if isinstance(pid, str) and pid and not pid.startswith("legacy:"):
                protected.add(pid)
                frontier.add(pid)
        for _ in range(32):
            if not frontier:
                break
            next_frontier = set()
            placeholders = ",".join("?" for _ in frontier)
            for row in self.db.execute(
                f"SELECT body FROM proposals WHERE id IN ({placeholders})", tuple(frontier)
            ).fetchall():
                try:
                    p = json.loads(row[0])
                except (TypeError, ValueError):
                    continue
                before = p.get("before")
                if isinstance(before, dict):
                    prev_pid = before.get("proposal_id")
                    if (
                        isinstance(prev_pid, str)
                        and prev_pid
                        and not prev_pid.startswith("legacy:")
                        and prev_pid not in protected
                    ):
                        protected.add(prev_pid)
                        next_frontier.add(prev_pid)
            frontier = next_frontier
        return protected

    def _prune_batched(self, table, where_sql, params, *, batch_size=PRUNE_BATCH_SIZE):
        """Delete matching rows in small transactions so store.lock is released between chunks."""
        total = 0
        limit = max(1, int(batch_size))
        while True:
            with self.transaction():
                cur = self.db.execute(
                    f"DELETE FROM {table} WHERE rowid IN (SELECT rowid FROM {table} WHERE {where_sql} LIMIT ?)",
                    (*params, limit),
                )
                deleted = int(cur.rowcount or 0)
            total += deleted
            if deleted < limit:
                break
        return total

    def prune(
        self,
        days,
        *,
        current_personas=None,
        latest_baselines=None,
        audit_retention_days=None,
        allowed_scopes=None,
        inbox_expire_days=None,
        event_retention_days=None,
        native_receipt_retention_days=None,
        batch_size=PRUNE_BATCH_SIZE,
    ):
        archived = self.archive_stale_proposals(
            current_personas=current_personas,
            latest_baselines=latest_baselines,
            actor="system:auto-archive",
            include_policy_invalid=False,
            include_revision_changed=False,
            require_known_baseline=True,
        )
        limits = self._resource_limits()
        profile = str(limits.get("profile") or "standard")
        profile_event_days = max(
            1, int(limits.get("learning_events_retention_days", DEFAULT_EVENTS_RETENTION_DAYS))
        )
        profile_profile_days = max(1, int(limits.get("learning_profile_retention_days", 30)))
        profile_audit_days = max(
            1, int(limits.get("learning_audit_retention_days", DEFAULT_AUDIT_RETENTION_DAYS))
        )
        base_days = max(1, int(days))
        profile_days = min(base_days, profile_profile_days)
        self.automatic_reviews.prune(profile_days)
        self.console.prune(profile_days)
        self.scenes.prune(profile_days)
        self.expressions.prune(profile_days)
        if audit_retention_days is not None:
            raw_audit = max(1, int(audit_retention_days))
            audit_days = min(raw_audit, profile_audit_days) if profile != "standard" else raw_audit
        else:
            audit_days = profile_audit_days if profile != "standard" else max(profile_audit_days, base_days)
        event_days = min(
            base_days,
            min(max(1, int(event_retention_days)), profile_event_days)
            if event_retention_days is not None
            else profile_event_days,
        )
        receipt_days = min(
            base_days,
            max(1, int(native_receipt_retention_days))
            if native_receipt_retention_days is not None
            else min(DEFAULT_NATIVE_RECEIPTS_RETENTION_DAYS, profile_event_days),
        )
        chunk = max(1, int(batch_size))
        now = time.time()
        cutoff = now - profile_days * 86400
        compact_days = min(profile_days, 3) if profile != "standard" else profile_days
        compact_cutoff = now - compact_days * 86400
        event_cutoff = now - event_days * 86400
        native_receipt_cutoff = now - receipt_days * 86400
        audit_cutoff = now - audit_days * 86400

        proposals_compacted = 0
        proposals_pruned = 0
        inbox_expired = 0
        receipts_pruned = 0

        # 1) Unpin stale analysis_inbox rows in short transaction
        with self.transaction():
            if allowed_scopes is not None:
                inbox_expired += self.db.execute(
                    "UPDATE analysis_inbox SET processed=1 WHERE processed=0 AND scope NOT IN (SELECT value FROM json_each(?))",
                    (encode(list(allowed_scopes)),),
                ).rowcount
            if current_personas is not None:
                for sc, active_persona in current_personas.items():
                    inbox_expired += self.db.execute(
                        "UPDATE analysis_inbox SET processed=1 WHERE processed=0 AND scope=? AND persona!=? AND created<?",
                        (sc, active_persona, cutoff),
                    ).rowcount
            if inbox_expire_days is not None:
                inbox_cutoff = now - max(1, int(inbox_expire_days)) * 86400
                inbox_expired += self.db.execute(
                    "UPDATE analysis_inbox SET processed=1 WHERE processed=0 AND created<?",
                    (inbox_cutoff,),
                ).rowcount
            self.db.execute("DELETE FROM horizons_reflections WHERE created<?", (audit_cutoff,))

        # 2) Indexed batched pruning of high-volume tables (releases self.lock between chunks)
        self._prune_batched(
            "events",
            "created<? AND NOT EXISTS (SELECT 1 FROM analysis_inbox q WHERE q.event_id=events.id AND q.processed=0)",
            (event_cutoff,),
            batch_size=chunk,
        )
        self._prune_batched("analysis_inbox", "processed=1 AND created<?", (event_cutoff,), batch_size=chunk)
        self._prune_batched("analysis_runs", "created<?", (cutoff,), batch_size=chunk)
        self._prune_batched(
            "analysis_sources",
            "NOT EXISTS (SELECT 1 FROM analysis_inbox q WHERE q.event_id=analysis_sources.event_id AND q.processed=0)",
            (),
            batch_size=chunk,
        )
        for table in ("profile_raw", "profile_targets", "profile_messages"):
            self._prune_batched(
                table,
                f"created<? AND NOT EXISTS (SELECT 1 FROM analysis_sources s WHERE s.scope={table}.scope AND s.source_id={table}.source_id)",
                (cutoff,),
                batch_size=chunk,
            )
        self._prune_batched("native_receipts", "created<?", (native_receipt_cutoff,), batch_size=chunk)
        # Strip any legacy non-empty native_receipts.body payloads in small batches
        while True:
            with self.transaction():
                cleared = self.db.execute(
                    "UPDATE native_receipts SET body='' WHERE rowid IN (SELECT rowid FROM native_receipts WHERE body!='' LIMIT ?)",
                    (chunk,),
                ).rowcount
            if cleared < chunk:
                break

        # 3) Proposal compaction & ancient terminal proposal pruning in bounded chunks
        with self.lock:
            protected_applied = self._protected_applied_proposal_ids()
            candidate_rows = self.db.execute(
                "SELECT id, state, updated FROM proposals WHERE state IN ('rejected','archived','rolled_back','applied') AND updated<?",
                (compact_cutoff,),
            ).fetchall()
        prop_chunk = max(1, min(200, chunk))
        for offset in range(0, len(candidate_rows), prop_chunk):
            batch_rows = candidate_rows[offset : offset + prop_chunk]
            with self.transaction():
                for pid, state, updated in batch_rows:
                    if pid in protected_applied:
                        continue
                    if state in {"rejected", "archived", "rolled_back"} and updated < audit_cutoff:
                        self.db.execute("DELETE FROM proposals WHERE id=?", (pid,))
                        proposals_pruned += 1
                        continue
                    body_row = self.db.execute("SELECT body FROM proposals WHERE id=?", (pid,)).fetchone()
                    if not body_row:
                        continue
                    try:
                        p = json.loads(body_row[0])
                    except (TypeError, ValueError):
                        continue
                    changed = False
                    compacted_ev, ev_changed = _compact_evidence_list(p.get("evidence"))
                    if ev_changed:
                        p["evidence"] = compacted_ev
                        changed = True
                    if state in {"rejected", "archived", "rolled_back"} and isinstance(p.get("before"), dict):
                        slim_before = {
                            k: p["before"][k]
                            for k in ("id", "revision", "active", "proposal_id")
                            if k in p["before"]
                        }
                        if slim_before != p["before"]:
                            p["before"] = slim_before
                            changed = True
                    if changed:
                        self.db.execute("UPDATE proposals SET body=? WHERE id=?", (encode(p), pid))
                        proposals_compacted += 1

        # 4) Legacy audit compaction (indexed by audit_action_created) & orphan cleanup
        with self.transaction():
            for row in self.db.execute(
                "SELECT id, body FROM audit WHERE action='evidence_updated' AND instr(body,'\"superseded\":[{')>0"
            ).fetchall():
                try:
                    abody = json.loads(row[1])
                except (TypeError, ValueError):
                    continue
                sup = abody.get("superseded")
                if isinstance(sup, list) and any(isinstance(item, dict) for item in sup):
                    abody["superseded"] = [item.get("id", "") if isinstance(item, dict) else item for item in sup]
                    self.db.execute("UPDATE audit SET body=? WHERE id=?", (encode(abody), row[0]))

        self._prune_batched(
            "proposal_evidence_sources",
            "proposal NOT IN (SELECT id FROM proposals WHERE state IN ('pending','reviewed'))",
            (),
            batch_size=chunk,
        )
        self._prune_batched(
            "affection_source_claims",
            "proposal NOT IN (SELECT id FROM proposals WHERE state='applied')",
            (),
            batch_size=chunk,
        )
        has_rel_receipts = False
        with self.lock:
            if self.db.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name='relation_source_receipts'"
            ).fetchone():
                cols = {r[1] for r in self.db.execute("PRAGMA table_info(relation_source_receipts)").fetchall()}
                has_rel_receipts = "created" in cols
        if has_rel_receipts:
            receipt_cutoff = int(now - RELATION_RECEIPT_RETENTION_DAYS * 86400)
            receipts_pruned = self._prune_batched(
                "relation_source_receipts", "created<?", (receipt_cutoff,), batch_size=chunk
            )

        audit_pruned = self._prune_batched("audit", "created<?", (audit_cutoff,), batch_size=chunk)

        with self.lock:
            applied_limits = self._apply_sqlite_pragmas(self.db, readonly=False)
            journal_limit = int(
                applied_limits.get("sqlite_journal_limit_bytes", JOURNAL_SIZE_LIMIT_BYTES)
            )
            self.db.execute(f"PRAGMA journal_size_limit={journal_limit}")
            self.auto_vacuum_mode = int(self.db.execute("PRAGMA auto_vacuum").fetchone()[0])
            self.needs_auto_vacuum_migration = self.auto_vacuum_mode != 2
            if self.auto_vacuum_mode == 2:
                self.db.execute(f"PRAGMA incremental_vacuum({INCREMENTAL_VACUUM_PAGES})")
            self.db.execute("PRAGMA wal_checkpoint(PASSIVE)")
            now_mono = time.monotonic()
            wal_path = Path(str(self.path) + "-wal")
            try:
                wal_bytes = wal_path.stat().st_size
            except OSError:
                wal_bytes = 0
            if (
                self._last_wal_truncate_at <= 0.0
                or (now_mono - self._last_wal_truncate_at) >= WAL_TRUNCATE_INTERVAL_SECONDS
                or wal_bytes >= max(1, journal_limit // 2)
            ):
                try:
                    self.db.execute("PRAGMA wal_checkpoint(TRUNCATE)")
                    self._last_wal_truncate_at = now_mono
                except sqlite3.DatabaseError:
                    pass
        return {
            "archived": archived["count"],
            "archived_ids": archived["archived"],
            "audit_pruned": audit_pruned,
            "proposals_compacted": proposals_compacted,
            "proposals_pruned": proposals_pruned,
            "inbox_expired": inbox_expired,
            "receipts_pruned": receipts_pruned,
            "auto_vacuum_needs_migration": self.needs_auto_vacuum_migration,
        }

    def observations(self, proposal):
        """Operational observations, never inferred quality labels or counterfactual scores."""
        rows = self.events(proposal["scope"], proposal["persona"], 500)
        groups = {"before": {}, "after": {}}
        for row in rows:
            versions = row.get("policy", {}).get("versions", [])
            if proposal["id"] in versions:
                side = "after"
            elif row["received_at"] < proposal.get("applied_at", proposal["created"]):
                side = "before"
            else:
                continue
            turn = groups[side].setdefault(row["turn_id"], {"decision": None, "delivered": False, "failure": False})
            if isinstance(row.get("decision"), dict):
                turn["decision"] = row["decision"].get("action")
            outcome = row.get("outcome", {})
            turn["delivered"] |= outcome.get("delivered") is True or row.get("reply", {}).get("delivered") is True
            turn["failure"] |= outcome.get("final_outcome") in {"delivery_failed", "generation_failed"}

        def summary(turns):
            values = list(turns.values())
            return {
                "turns": len(values),
                "admitted": sum(v["decision"] not in (None, "ignore") for v in values),
                "silent": sum(v["decision"] == "ignore" for v in values),
                "delivered": sum(v["delivered"] for v in values),
                "failed_without_delivery": sum(v["failure"] and not v["delivered"] for v in values),
            }

        return {k: summary(v) for k, v in groups.items()}

    def bind_legacy_social(self, scope, persona, legacy_key):
        from .affection import state

        with self.lock, self.db:
            if not isinstance(legacy_key, str) or not legacy_key.startswith("narrative:v1:"):
                raise ValueError("verified character scope required")
            native_keys = {
                r[0]
                for r in self.db.execute(
                    "SELECT DISTINCT source_key FROM legacy_social WHERE scope=? AND category='affection' AND source_key LIKE 'narrative:v1:%'",
                    (scope,),
                )
            }
            owner = self.db.execute("SELECT legacy_key FROM legacy_group_owners WHERE scope=?", (scope,)).fetchone()
            allow_bare = (owner is not None and owner[0] == legacy_key) or (
                owner is None and (not native_keys or legacy_key in native_keys)
            )
            if owner is None and allow_bare:
                self.db.execute("INSERT INTO legacy_group_owners VALUES(?,?)", (scope, legacy_key))
            bare = scope.rsplit(":", 1)[-1] if allow_bare else ""
            rows = self.db.execute(
                """SELECT source_key,category,member,item_key,body FROM legacy_social
                WHERE scope=? AND (category='jargon' OR source_key IN (?,?))
                ORDER BY (source_key=?) DESC,(source_key=?) DESC,source_key DESC""",
                (scope, legacy_key, bare, legacy_key, scope.rsplit(":", 1)[-1]),
            ).fetchall()
            seen = set()
            aliases = {
                r[0]
                for r in self.db.execute(
                    "SELECT persona FROM social_bindings WHERE scope=? AND legacy_key=?", (scope, legacy_key)
                )
            }
            previous_affection = {}
            for old in self.entries():
                if (
                    old["scope"] == scope
                    and old["persona"] in aliases
                    and old["category"] == "affection"
                    and old["active"]
                ):
                    current = previous_affection.get(old["member"])
                    if current is None or old.get("state_updated_at", 0) > current.get("state_updated_at", 0):
                        previous_affection[old["member"]] = old
            for row in rows:
                source_key, category, member, key, body = row
                identity = (category, member, key)
                if identity in seen:
                    continue
                seen.add(identity)
                eid = entry_key(scope, persona, member, category, key)
                if self.db.execute("SELECT 1 FROM entries WHERE id=?", (eid,)).fetchone():
                    continue
                source = json.loads(body)
                value = state(source["value"]) if category == "affection" else source["value"]
                if category == "affection":
                    if member in previous_affection:
                        value = dict(previous_affection[member]["value"])
                    value["character_key"] = legacy_key
                entry = dict(
                    id=eid,
                    scope=scope,
                    persona=persona,
                    member=member,
                    category=category,
                    key=key,
                    value=value,
                    revision=1,
                    proposal_id="legacy:" + digest([scope, legacy_key, source_key, identity, source]),
                    expires=time.time() + 10 * 365 * 86400,
                    active=True,
                    baseline="",
                    host_version="",
                    provenance=source.get("provenance", {}),
                    imported=True,
                )
                if category == "affection" and member in previous_affection:
                    entry["state_updated_at"] = previous_affection[member].get("state_updated_at", 0)
                self.db.execute("INSERT INTO entries VALUES(?,?)", (eid, encode(entry)))
            for member, previous in previous_affection.items():
                eid = entry_key(scope, persona, member, "affection", "bot_affection")
                if self.db.execute("SELECT 1 FROM entries WHERE id=?", (eid,)).fetchone():
                    continue
                entry = {
                    **previous,
                    "id": eid,
                    "persona": persona,
                    "revision": 1,
                    "proposal_id": "legacy:" + digest([previous["id"], previous["revision"], persona]),
                    "provenance": {"previous_entry": previous["id"], "previous_proposal": previous["proposal_id"]},
                    "imported": True,
                }
                self.db.execute("INSERT INTO entries VALUES(?,?)", (eid, encode(entry)))
            self.db.execute("INSERT OR REPLACE INTO social_bindings VALUES(?,?,?)", (scope, persona, legacy_key))
