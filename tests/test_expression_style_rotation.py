"""Unit & live-snapshot verification tests for logical persona_id decoupling and per-turn sample rotation."""
from __future__ import annotations

import asyncio
import json
import shutil
import sqlite3
import sys
import time
import types
from pathlib import Path

import pytest

PLUGIN_DIR = Path(__file__).resolve().parents[1]
SNAPSHOT_DB = PLUGIN_DIR.parent / "_tmp_learning_snapshot" / "learning.sqlite3"
PKG_NAME = "astrbot_plugin_dynamics_learning"


def _ensure_plugin_package():
    if PKG_NAME in sys.modules:
        return
    pkg = types.ModuleType(PKG_NAME)
    pkg.__path__ = [str(PLUGIN_DIR)]
    pkg.__package__ = PKG_NAME
    sys.modules[PKG_NAME] = pkg
    core_pkg = types.ModuleType(f"{PKG_NAME}.core")
    core_pkg.__path__ = [str(PLUGIN_DIR / "core")]
    core_pkg.__package__ = f"{PKG_NAME}.core"
    sys.modules[f"{PKG_NAME}.core"] = core_pkg


_ensure_plugin_package()

from astrbot_plugin_dynamics_learning.core.contract import (  # noqa: E402
    candidate,
    digest,
    encode,
)
from astrbot_plugin_dynamics_learning.core.engine import Engine  # noqa: E402
from astrbot_plugin_dynamics_learning.core.expression_learning import (  # noqa: E402
    _auto_select_style_examples,
)
from astrbot_plugin_dynamics_learning.core.expressions import (  # noqa: E402
    ANALYZE_STYLE,
    KINDS,
    REVIEW_STYLE,
    usage_mode,
)
from astrbot_plugin_dynamics_learning.core.scenes import ANALYZE_SCENES  # noqa: E402
from astrbot_plugin_dynamics_learning.core.store import Store  # noqa: E402
from astrbot_plugin_dynamics_learning.core.workbench import stale_reason  # noqa: E402


def _make_verified_source(
    scope: str,
    persona: str,
    member: str,
    msg_id: str,
    text_val: str,
    ts: float,
    *,
    persona_id: str = "wb_natsuume_anan",
    reply_to: str = "",
    previous_id: str = "",
) -> dict:
    return {
        "id": f"source:{digest([scope, persona, msg_id])}",
        "kind": "observed",
        "scope": scope,
        "persona": persona,
        "member": member,
        "turn_id": f"source:{msg_id}",
        "message_id": msg_id,
        "text": text_val,
        "baseline": "b1",
        "host_version": "v1.18.3-reply-context.1",
        "baseline_threshold": 50.0,
        "mandatory": False,
        "timestamp": ts,
        "received_at": ts,
        "context": {
            "source_verified": True,
            "reply_to": reply_to,
            "previous_id": previous_id,
            "mentions": [],
            "identity_tokens": [],
            "character_scope": {
                "platform": scope.rsplit(":", 2)[0],
                "umo": scope,
                "persona_id": persona_id,
                "instance_id": persona_id,
            },
        },
    }


def _make_engine(tmp_path: Path, scopes: list[str], *, db_copy: Path | None = None) -> tuple[Store, Engine]:
    db_path = tmp_path / "learning.sqlite3"
    if db_copy is not None:
        shutil.copy2(db_copy, db_path)
    store = Store(db_path)
    config = {
        "enabled": True,
        "sessions": list(scopes),
        "expression_style_enabled": True,
        "scene_learning_enabled": True,
        "expression_style_review": "llm",
        "scene_pattern_review": "llm",
    }

    async def _noop_model(*_a, **_kw):
        return {}

    engine = Engine(store, config, _noop_model)
    asyncio.run(engine.refresh())
    return store, engine


def _seed_entry(store: Store, entry: dict) -> None:
    with store.transaction():
        store.db.execute("INSERT OR REPLACE INTO entries VALUES(?,?)", (entry["id"], encode(entry)))


def _seed_native_scope(store: Store, scope: str, persona_hash: str, persona_id: str) -> None:
    cs = {
        "platform": scope.rsplit(":", 2)[0],
        "umo": scope,
        "persona_id": persona_id,
        "instance_id": persona_id,
    }
    with store.transaction():
        store.db.execute(
            "INSERT OR REPLACE INTO native_scope_registry VALUES(?,?,?)",
            (scope, persona_hash, encode(cs)),
        )


def _seed_group_with_pool(tmp_path: Path, *, num_examples: int = 12, num_scenes: int = 4):
    scope = "夏目安安:GroupMessage:999001"
    legacy_hash = "8398674666f6951e983cdcd2d501e9fbdddba7ca5ed01298ef7d64828b2b0000"
    new_hash = "dabcfb00904fe53b111122223333444455556666777788889999aaaabbbbcccc"
    other_hash = "ffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffff"
    now = time.time()

    store, engine = _make_engine(tmp_path, [scope])
    _seed_native_scope(store, scope, legacy_hash, "wb_natsuume_anan")
    _seed_native_scope(store, scope, new_hash, "wb_natsuume_anan")
    _seed_native_scope(store, scope, other_hash, "other_persona")

    style_entry = {
        "id": digest([scope, legacy_hash, "", "expression_style", "group_expression_style"]),
        "proposal_id": "prop_style_legacy_1",
        "scope": scope,
        "persona": legacy_hash,
        "member": "",
        "category": "expression_style",
        "key": "group_expression_style",
        "revision": 3,
        "active": True,
        "expires": now + 86400 * 20,
        "state_updated_at": now - 100,
        "expression_policy": 1,
        "source_uids": ["u1", "u2", "u3"],
        "provenance_complete": True,
        "value": {
            "sample_ids": ["s1", "s2", "s3"],
            "traits": [
                {
                    "id": "t_len",
                    "kind": "length",
                    "observation": "短句居多",
                    "guidance": "仅在轻松闲聊且意思已说清楚时，可参考：用短句直接接话",
                    "source_ids": ["s1", "s2", "s3"],
                    "marker": "",
                },
                {
                    "id": "t_punc",
                    "kind": "punctuation",
                    "observation": "句尾常省略句号",
                    "guidance": "仅在轻松闲聊且意思已说清楚时，可参考：句尾自然省略句号",
                    "source_ids": ["s1", "s2", "s3"],
                    "marker": "",
                },
                {
                    "id": "t_humor",
                    "kind": "humor",
                    "observation": "熟人接梗吐槽",
                    "guidance": "仅在轻松闲聊且意思已说清楚时，可参考：顺杆补一句轻吐槽",
                    "source_ids": ["s1", "s2", "s3"],
                    "marker": "草",
                },
            ],
            "example_ids": ["es_ex_1", "es_ex_2"],
            "examples": [
                {"id": "es_ex_1", "derived": True, "text": "居然还有这种操作"},
                {"id": "es_ex_2", "derived": True, "text": "好家伙直接笑出声"},
            ],
            "statistics": {},
            "applicability": {"group_chat": True},
        },
    }
    _seed_entry(store, style_entry)

    banter_texts = [
        "这波纯属自己挖坑",
        "你小子算盘打得我在火星都听见了",
        "别急马上反转",
        "有一说一太真实了",
        "笑死根本停不下来",
        "怎么突然开始画大饼",
        "盲猜下一秒就翻车",
        "离谱但又挺合理",
        "坏了这下真成小丑了",
        "差不多得了哈哈哈",
        "救命这剧情走向不对劲",
        "神金害我笑了一下",
        "行吧算你嘴硬赢了",
        "哪有自己先拆台的",
    ]
    for idx in range(num_examples):
        expr = banter_texts[idx % len(banter_texts)]
        if idx == 0:
            expr = "@小明(123456789) " + expr  # verify @mention / QQ sanitization
        ee = {
            "id": digest([scope, legacy_hash, f"u{(idx % 3) + 1}", "expression_example", f"ee_{idx}"]),
            "proposal_id": f"prop_ee_{idx:04d}_abcdef123456",
            "scope": scope,
            "persona": legacy_hash,
            "member": f"u{(idx % 3) + 1}",
            "category": "expression_example",
            "key": f"ee_{idx}",
            "revision": 1,
            "active": True,
            "expires": now + 86400 * 20,
            "state_updated_at": now - idx * 60,
            "profile_policy": 1,
            "source_uids": [f"u{(idx % 3) + 1}"],
            "provenance_complete": True,
            "value": {
                "kind": "expression_example",
                "situation": f"刚才聊到话题{idx}的时候",
                "expression": expr,
                "context_member": "u9",
                "link": "reply",
            },
        }
        _seed_entry(store, ee)

    scene_configs = [
        ("banter", "joke", "continues_joke", "直接顺着梗补一刀", "这不比原作还离谱"),
        ("banter", "meme", "continues_joke", "玩梗翻倍", "懂了这就去买站票"),
        ("sharing", "literal", "adds_detail", "接住分享补一句感受", "听着还挺带感的"),
        ("task", "literal", "answers_question", "认真回答问题", "先检查配置文件路径再重启"),
    ]
    for idx in range(num_scenes):
        intent, emode, upd, method, resp = scene_configs[idx % len(scene_configs)]
        sp = {
            "id": digest([scope, legacy_hash, "", "scene_pattern", f"sp_{idx}"]),
            "proposal_id": f"prop_sp_{idx:04d}_9876543210ab",
            "scope": scope,
            "persona": legacy_hash,
            "member": "",
            "category": "scene_pattern",
            "key": f"sp_{idx}",
            "revision": 1,
            "active": True,
            "expires": now + 86400 * 20,
            "state_updated_at": now - idx * 30,
            "scene_policy": 1,
            "source_uids": ["u1", "u2"],
            "provenance_complete": True,
            "value": {
                "scene": {
                    "communication_intent": intent,
                    "expression_mode": emode,
                    "turn_update": upd,
                },
                "method": method,
                "conditions": f"聊到{intent}话题",
                "avoid": "认真求助时不用",
                "examples": [
                    {
                        "derived": True,
                        "episode_id": f"ep_{idx}_a",
                        "context": f"群友抛了个{intent}梗{idx}",
                        "response": f"{resp}{idx}",
                    },
                    {
                        "derived": True,
                        "episode_id": f"ep_{idx}_b",
                        "context": f"另一段{intent}对话{idx}",
                        "response": f"哇竟然还能这样接{idx}",
                    },
                ],
                "support": {"episodes": 4, "authors": 2, "days": 2},
            },
        }
        _seed_entry(store, sp)

    engine.current_personas[scope] = new_hash
    asyncio.run(engine.refresh())
    return store, engine, scope, legacy_hash, new_hash, other_hash


def test_logical_persona_id_decoupling_and_isolation(tmp_path):
    store, engine, scope, legacy_hash, new_hash, other_hash = _seed_group_with_pool(tmp_path)
    try:
        # Query under NEW persona hash + logical persona_id recovers legacy entries!
        pkt = engine.expressions.context(
            scope=scope,
            persona=new_hash,
            persona_id="wb_natsuume_anan",
            member="u1",
            scene={"communication_intent": "banter", "expression_mode": "joke", "turn_update": "continues_joke"},
            action="reply",
            query="又翻车了哈哈",
        )
        assert pkt["schema_version"] == 1
        assert pkt["persona"] == new_hash
        assert pkt["persona_id"] == "wb_natsuume_anan"
        assert len(pkt["items"]) == 1
        item = pkt["items"][0]
        assert item["source_id"] == "prop_style_legacy_1"
        assert item["provenance_complete"] is True
        assert 2 <= len(item["value"]["examples"]) <= 3
        assert item["selection"]["sample_ids"] == item["selection"]["example_ids"]
        assert item["value"]["rotated_sample_ids"] == item["selection"]["sample_ids"]
        assert len(json.dumps(pkt, ensure_ascii=False, allow_nan=False)) <= 4000

        # Scene learning also recovers legacy scene_pattern under new persona hash!
        scene_pkt = engine.scenes.context(
            scope=scope,
            persona=new_hash,
            persona_id="wb_natsuume_anan",
            member="u1",
            scene={"communication_intent": "banter", "expression_mode": "joke", "turn_update": "continues_joke"},
            query="翻车梗",
        )
        assert len(scene_pkt["items"]) == 1
        assert scene_pkt["persona_id"] == "wb_natsuume_anan"

        # Different logical persona_id MUST NOT match!
        wrong = engine.expressions.context(
            scope=scope,
            persona=other_hash,
            persona_id="other_persona",
            member="u1",
            scene={"communication_intent": "banter", "expression_mode": "joke"},
            action="reply",
            query="test",
        )
        assert wrong["items"] == []

        # Delivery marker tracking works under new persona hash!
        ev = {
            "scope": scope,
            "persona": new_hash,
            "received_at": time.time(),
            "reply": {"delivered": True, "message_id": "bot_m1", "text": "草这也行"},
            "context": {"character_scope": {"persona_id": "wb_natsuume_anan"}},
        }
        store.expressions.delivered(
            ev,
            engine.cache,
            persona_matches=lambda e: engine.persona_matches(
                scope, e["persona"], new_hash, entry_persona_id=e.get("persona_id", ""), target_persona_id="wb_natsuume_anan"
            ),
        )
        row = store.db.execute(
            "SELECT markers FROM expression_deliveries WHERE scope=? AND message_id=?", (scope, "bot_m1")
        ).fetchone()
        assert json.loads(row[0]) == ["草"]
    finally:
        store.close()


def test_dynamic_sample_rotation_excludes_last_3_turns_and_frozen_stability(tmp_path):
    store, engine, scope, _legacy_hash, new_hash, _other = _seed_group_with_pool(tmp_path, num_examples=12, num_scenes=4)
    try:
        drawn_per_turn: list[set[str]] = []
        packets = []
        for turn_i in range(4):
            pkt = engine.expressions.context(
                scope=scope,
                persona=new_hash,
                persona_id="wb_natsuume_anan",
                member="u1",
                scene={"communication_intent": "banter", "expression_mode": "joke", "turn_update": "continues_joke"},
                action="reply",
                query=f"群聊接梗第{turn_i}轮",
            )
            assert len(pkt["items"]) == 1
            item = pkt["items"][0]
            sids = item["selection"]["sample_ids"]
            assert 2 <= len(sids) <= 3
            assert len(sids) == len(set(sids))
            # Check no task scene bled into playful banter!
            for ex in item["value"]["examples"]:
                assert not str(ex.get("scene", "")).startswith("task/")
                assert "@小明" not in ex["text"]
                assert "123456789" not in ex["text"]
            # Must not overlap with any of the previous 3 turns!
            recent_union = set().union(*drawn_per_turn[-3:]) if drawn_per_turn else set()
            assert not (set(sids) & recent_union), f"Turn {turn_i} repeated sample from last 3 turns: {set(sids) & recent_union}"
            drawn_per_turn.append(set(sids))
            packets.append(pkt)

        # Frozen re-validation MUST return byte-identical items without mutating rotation history!
        last_pkt = packets[-1]
        row = last_pkt["items"][0]
        frozen = {k: row[k] for k in ("source_id", "revision", "selection")}
        hist_before = [set(s) for s in engine.expressions._turn_history[(scope, "wb_natsuume_anan")]]
        revalidated = engine.expressions.context(
            scope=scope,
            persona=new_hash,
            persona_id="wb_natsuume_anan",
            member="u1",
            frozen=frozen,  # Note: chat_dynamics current() omits scene/query!
        )
        assert revalidated["items"] == last_pkt["items"]
        hist_after = [set(s) for s in engine.expressions._turn_history[(scope, "wb_natsuume_anan")]]
        assert hist_after == hist_before

        # Revoking an underlying style entry invalidates frozen check!
        with store.transaction():
            cur_row = json.loads(
                store.db.execute("SELECT body FROM entries WHERE json_extract(body,'$.proposal_id')=?", (row["source_id"],)).fetchone()[0]
            )
            cur_row["active"] = False
            store.db.execute("UPDATE entries SET body=? WHERE id=?", (encode(cur_row), cur_row["id"]))
        asyncio.run(engine.refresh(scope=scope))
        revoked = engine.expressions.context(
            scope=scope,
            persona=new_hash,
            persona_id="wb_natsuume_anan",
            member="u1",
            frozen=frozen,
        )
        assert revoked["items"] == []
    finally:
        store.close()


def test_careful_and_wording_modes_gate_examples(tmp_path):
    store, engine, scope, _legacy_hash, new_hash, _other = _seed_group_with_pool(tmp_path)
    try:
        # Careful mode (task / venting / support / clarify) returns empty!
        for scene in (
            {"communication_intent": "task", "expression_mode": "literal"},
            {"communication_intent": "venting", "expression_mode": "literal"},
            {"communication_intent": "support", "expression_mode": "literal"},
        ):
            pkt = engine.expressions.context(
                scope=scope, persona=new_hash, persona_id="wb_natsuume_anan", member="u1", scene=scene, action="reply"
            )
            assert pkt["items"] == []

        # Wording mode (unclear / sarcasm / mixed) keeps punctuation only, zero examples!
        wording_pkt = engine.expressions.context(
            scope=scope,
            persona=new_hash,
            persona_id="wb_natsuume_anan",
            member="u1",
            scene={"communication_intent": "banter", "expression_mode": "sarcasm"},
            action="reply",
        )
        assert len(wording_pkt["items"]) == 1
        assert wording_pkt["items"][0]["value"]["mode"] == "wording"
        assert wording_pkt["items"][0]["value"]["examples"] == []
        assert all(t["kind"] == "punctuation" for t in wording_pkt["items"][0]["value"]["traits"])

        # Known banter intent with unclear expression_mode stays casual (non-empty rotated examples)!
        assert usage_mode({"communication_intent": "banter", "expression_mode": "unclear"}) == "casual"
    finally:
        store.close()


def test_candidate_decouples_mixed_hash_evidence_and_stale_checks(tmp_path):
    scope = "夏目安安:GroupMessage:888001"
    h1 = "aaaa1111" * 8
    h2 = "bbbb2222" * 8
    now = time.time()
    evidence = []
    for m_idx, member in enumerate(("u1", "u2", "u3")):
        for i in range(10):
            day_offset = 0 if i < 5 else 86400
            p_hash = h1 if i < 5 else h2  # Mixed SHA256 hashes, SAME persona_id!
            evidence.append(
                _make_verified_source(
                    scope,
                    p_hash,
                    member,
                    f"m_{m_idx}_{i}",
                    f"短反应句{m_idx}_{i}！",
                    now - day_offset - i * 10,
                    persona_id="wb_natsuume_anan",
                )
            )
    raw_style = {
        "category": "expression_style",
        "key": "group_expression_style",
        "member": "",
        "days": 30,
        "reason": "test",
        "evidence_ids": [e["id"] for e in evidence],
        "value": {
            "sample_ids": [e["id"] for e in evidence],
            "traits": [
                {
                    "kind": "rhythm",
                    "observation": "短句带叹号节奏明快",
                    "guidance": "轻松闲聊时可短句收尾",
                    "source_ids": [evidence[0]["id"], evidence[10]["id"], evidence[20]["id"]],
                    "marker": "",
                }
            ],
            "example_ids": _auto_select_style_examples(evidence, [], []),
        },
    }
    prop = candidate(raw_style, evidence, None)
    assert prop["persona"] == "wb_natsuume_anan"
    assert prop["persona_id"] == "wb_natsuume_anan"
    assert len(prop["value"]["examples"]) >= 3

    # Mixed logical persona_ids MUST STILL BE REJECTED!
    bad_ev = list(evidence)
    bad_ev[-1] = _make_verified_source(
        scope, h2, "u3", "m_bad", "不同角色消息", now - 5, persona_id="completely_different_persona"
    )
    raw_bad = {**raw_style, "evidence_ids": [e["id"] for e in bad_ev], "value": {**raw_style["value"], "sample_ids": [e["id"] for e in bad_ev]}}
    with pytest.raises(ValueError, match="mixed scope or persona"):
        candidate(raw_bad, bad_ev, None)

    # Stale check must NOT mark logical persona_id proposal stale when prompt hash changes!
    store, engine = _make_engine(tmp_path, [scope])
    try:
        _seed_native_scope(store, scope, h2, "wb_natsuume_anan")
        engine.current_personas[scope] = h2
        asyncio.run(engine.refresh())
        p_obj = {
            **prop,
            "id": "p_test",
            "entry_id": digest([scope, "wb_natsuume_anan", "", "expression_style", "group_expression_style"]),
            "base_revision": 0,
            "state": "pending",
            "created": now,
            "updated": now,
        }
        assert stale_reason(engine, p_obj) == ""
    finally:
        store.close()


def test_upgraded_prompts_and_kinds_cover_diversity_dimensions():
    assert {"humor", "teasing", "rhythm", "multibubble", "contrast", "length", "punctuation", "fragment"} <= KINDS
    for kw in ("短接梗", "轻吐槽", "标点节奏", "多气泡", "情绪反差", "不得留空"):
        assert kw in ANALYZE_STYLE, f"Missing '{kw}' in ANALYZE_STYLE"
    for kw in ("短接梗", "轻吐槽", "多气泡", "情绪反差"):
        assert kw in REVIEW_STYLE, f"Missing '{kw}' in REVIEW_STYLE"
    for kw in ("短接梗", "轻吐槽", "情绪反差"):
        assert kw in ANALYZE_SCENES, f"Missing '{kw}' in ANALYZE_SCENES"


def test_privacy_mute_excludes_examples_and_invalidates_frozen(tmp_path):
    store, engine, scope, _legacy_hash, new_hash, _other = _seed_group_with_pool(tmp_path, num_examples=6, num_scenes=0)
    try:
        # Mute u1 before drawing: no u1 expression_example should appear.
        store.set_local_privacy_mute(scope, "u1", True, actor="admin")
        pkt = engine.expressions.context(
            scope=scope,
            persona=new_hash,
            persona_id="wb_natsuume_anan",
            member="u2",
            scene={"communication_intent": "banter", "expression_mode": "joke"},
            action="reply",
            query="翻车",
        )
        assert len(pkt["items"]) == 1
        item = pkt["items"][0]
        ee_ids = [sid for sid in item["selection"]["sample_ids"] if sid.startswith("ee:")]
        # Verify none of the drawn ee samples belong to muted u1.
        u1_pids = {
            f"ee:{e['proposal_id'][:16]}"
            for e in engine.cache
            if e["category"] == "expression_example" and e["member"] == "u1"
        }
        assert not (set(ee_ids) & u1_pids)

        # Now mute u2 & u3 if any ee was drawn from them -> frozen re-validation must fail!
        if ee_ids:
            store.set_local_privacy_mute(scope, "u2", True, actor="admin")
            store.set_local_privacy_mute(scope, "u3", True, actor="admin")
            frozen = {k: item[k] for k in ("source_id", "revision", "selection")}
            reval = engine.expressions.context(
                scope=scope,
                persona=new_hash,
                persona_id="wb_natsuume_anan",
                member="u9",
                frozen=frozen,
            )
            assert reval["items"] == []
    finally:
        store.close()


def test_persisted_provider_receipts_hydrate_3_turn_exclusion_across_restart(tmp_path):
    store, engine, scope, _legacy_hash, new_hash, _other = _seed_group_with_pool(tmp_path, num_examples=12, num_scenes=4)
    try:
        # Simulate 3 provider receipts persisted in SQLite before a restart.
        persisted_drawn: set[str] = set()
        for t in range(3):
            pkt = engine.expressions.context(
                scope=scope,
                persona=new_hash,
                persona_id="wb_natsuume_anan",
                member="u1",
                scene={"communication_intent": "banter", "expression_mode": "joke"},
                action="reply",
                query=f"pre-restart-{t}",
            )
            item = pkt["items"][0]
            sids = item["selection"]["sample_ids"]
            persisted_drawn.update(sids)
            store.scenes.provider_receipt(
                {
                    "stage": "provider_kwargs_after_boundaries",
                    "scope": scope,
                    "member": "u1",
                    "scene_trace": {
                        "scope": scope,
                        "persona": new_hash,
                        "member": "u1",
                        "turn_id": f"turn_{t}",
                    },
                    "learning": [
                        {
                            "source_id": item["source_id"],
                            "revision": item["revision"],
                            "category": "expression_style",
                            "example_ids": sids,
                        }
                    ],
                }
            )
        # Simulate restart: clear in-memory _turn_history and refresh from SQLite.
        engine.expressions._turn_history.clear()
        engine.expressions._turn_seq.clear()
        asyncio.run(engine.refresh())

        after_pkt = engine.expressions.context(
            scope=scope,
            persona=new_hash,
            persona_id="wb_natsuume_anan",
            member="u1",
            scene={"communication_intent": "banter", "expression_mode": "joke"},
            action="reply",
            query="post-restart",
        )
        after_sids = set(after_pkt["items"][0]["selection"]["sample_ids"])
        assert len(after_sids) >= 2
        assert not (after_sids & persisted_drawn), f"Post-restart repeated persisted samples: {after_sids & persisted_drawn}"
    finally:
        store.close()


def test_analyze_backfills_examples_and_applies_under_logical_persona_id(tmp_path):
    scope = "夏目安安:GroupMessage:777001"
    h1 = "1111aaaa" * 8
    h2 = "2222bbbb" * 8
    now = time.time()
    store = Store(tmp_path / "learning.sqlite3")
    _seed_native_scope(store, scope, h1, "wb_natsuume_anan")
    _seed_native_scope(store, scope, h2, "wb_natsuume_anan")

    # Seed 30 verified messages (10 each from 3 members across 2 days, split across h1 and h2!).
    sample_texts = [
        "笑死根本绷不住",
        "你小子算盘打真响",
        "别急马上反转",
        "怎么突然画大饼",
        "行吧算你嘴硬赢了",
        "居然还能这样接！",
        "差一点就翻车了",
        "哪有自己先拆台的",
        "这波纯属自己挖坑",
        "太真实了我直接笑出声",
    ]
    sources = []
    with store.transaction():
        for m_idx, member in enumerate(("u1", "u2", "u3")):
            for i in range(10):
                day_offset = 0 if i < 5 else 86400
                p_hash = h1 if i < 5 else h2
                src = _make_verified_source(
                    scope,
                    p_hash,
                    member,
                    f"msg_{m_idx}_{i}",
                    f"{sample_texts[i]}（{m_idx}）",
                    now - day_offset - i * 15,
                    persona_id="wb_natsuume_anan",
                )
                sources.append(src)
                store.db.execute(
                    "INSERT INTO profile_messages VALUES(?,?,?,?,?,?)",
                    (scope, p_hash, src["message_id"], member, src["timestamp"], encode(src)),
                )

    async def _fake_model(role, _instruction, data):
        if role == "analysis_provider":
            s_rows = data["sample"]
            # Deliberately return empty example_ids=[] to verify auto-backfill prevents empty examples!
            return {
                "style": {
                    "traits": [
                        {
                            "kind": "rhythm",
                            "observation": "大家常用短句和感叹节奏回应",
                            "guidance": "轻松闲聊时可以用短句接话",
                            "source_ids": [s_rows[0]["id"], s_rows[10]["id"], s_rows[20]["id"]],
                            "marker": "",
                        }
                    ],
                    "example_ids": [],
                }
            }
        return {"verdict": "approve", "reason": "有跨成员证据且去身份合规", "risks": []}

    config = {
        "enabled": True,
        "sessions": [scope],
        "expression_style_enabled": True,
        "expression_style_review": "llm",
        "analysis_provider": "p1",
        "review_provider": "p2",
    }
    engine = Engine(store, config, _fake_model)
    engine.current_personas[scope] = h2
    try:
        asyncio.run(engine.refresh())
        asyncio.run(engine.expressions.analyze(scope, h2))
        asyncio.run(engine.refresh())
        # Applied expression_style entry should be bound to logical persona_id and have non-empty examples!
        applied = [e for e in engine.cache if e["scope"] == scope and e["category"] == "expression_style" and e["active"]]
        assert len(applied) == 1
        assert applied[0]["persona"] == "wb_natsuume_anan"
        assert applied[0].get("persona_id") == "wb_natsuume_anan"
        assert len(applied[0]["value"]["examples"]) >= 3
    finally:
        store.close()


def test_chat_dynamics_expression_style_validate_and_budget_interop(tmp_path):
    """Cross-verify our packet directly against chat_dynamics/core/integrations/expression_style.py validate() & budget_examples()."""
    cd_expr = PLUGIN_DIR.parent / "astrbot_plugin_chat_dynamics" / "core" / "integrations" / "expression_style.py"
    if not cd_expr.exists():
        pytest.skip("chat_dynamics staging not present")

    store, engine, scope, _legacy_hash, new_hash, _other = _seed_group_with_pool(tmp_path)
    try:
        pkt = engine.expressions.context(
            scope=scope,
            persona=new_hash,
            persona_id="wb_natsuume_anan",
            member="u1",
            scene={"communication_intent": "banter", "expression_mode": "joke", "turn_update": "continues_joke"},
            action="reply",
            query="翻车",
        )
        # Validate exact contract expectations from chat_dynamics/core/integrations/expression_style.py:
        assert pkt["schema_version"] == 1
        assert pkt["scope"] == scope
        assert pkt["persona"] == new_hash
        assert pkt["persona_id"] == "wb_natsuume_anan"
        assert pkt["member"] == "u1"
        assert len(pkt["items"]) == 1
        assert pkt["versions"] == [pkt["items"][0]["source_id"]]
        assert len(json.dumps(pkt, ensure_ascii=False, allow_nan=False)) <= 4000
        row = pkt["items"][0]
        assert row["category"] == "expression_style"
        assert row["member"] == ""
        assert row["source_umo"] == scope
        assert row["provenance_complete"] is True
        assert isinstance(row["selection"], dict)
        assert 2 <= len(row["value"]["examples"]) <= 3
        assert row["value"]["rotated_sample_ids"] == row["selection"]["sample_ids"] == row["selection"]["example_ids"]
        for ex in row["value"]["examples"]:
            assert ex["id"] == ex["sample_id"]
            assert isinstance(ex["text"], str) and ex["text"]
    finally:
        store.close()


@pytest.mark.skipif(not SNAPSHOT_DB.exists(), reason="Staged live learning.sqlite3 snapshot not present")
def test_live_snapshot_all_groups_revive_and_rotate_under_new_persona_hash(tmp_path):
    """Read-only verification against staged copy of live learning.sqlite3 (16 expression_style, 234 scene_pattern, 1231 expression_example)."""
    # Copy snapshot into pytest tmp_path so even the staged snapshot file is untouched!
    working_copy = tmp_path / "snapshot_copy.sqlite3"
    shutil.copy2(SNAPSHOT_DB, working_copy)

    conn = sqlite3.connect(working_copy)
    es_rows = conn.execute(
        "SELECT json_extract(body,'$.scope'), json_extract(body,'$.persona') "
        "FROM entries WHERE json_extract(body,'$.category')='expression_style' AND json_extract(body,'$.active')=1"
    ).fetchall()
    conn.close()
    assert len(es_rows) == 16
    all_scopes = sorted({r[0] for r in es_rows})
    assert len(all_scopes) == 8

    # Live new persona hash + a completely fresh hypothetical prompt hash (both bound to wb_natsuume_anan).
    live_new_hash = "dabcfb00904fe53b"
    conn = sqlite3.connect(working_copy)
    full_live_hash = conn.execute(
        "SELECT persona FROM observed_personas WHERE persona LIKE ? LIMIT 1", (live_new_hash + "%",)
    ).fetchone()[0]
    conn.close()
    brand_new_hash = "1234567890abcdef" * 4

    store, engine = _make_engine(tmp_path, all_scopes, db_copy=working_copy)
    try:
        for test_hash in (full_live_hash, brand_new_hash):
            for sc in all_scopes:
                engine.current_personas[sc] = test_hash
                if test_hash == brand_new_hash:
                    engine.character_scopes[(sc, test_hash)] = {
                        "platform": "夏目安安",
                        "umo": sc,
                        "persona_id": "wb_natsuume_anan",
                        "instance_id": "wb_natsuume_anan",
                    }
            # Reset in-memory turn history between hash passes so we test full rotation cleanly.
            engine.expressions._turn_history.clear()
            engine.expressions._turn_seq.clear()

            for sc in all_scopes:
                drawn_history: list[set[str]] = []
                for turn_idx in range(4):
                    pkt = engine.expressions.context(
                        scope=sc,
                        persona=test_hash,
                        persona_id="wb_natsuume_anan",
                        member="test_member",
                        scene={"communication_intent": "banter", "expression_mode": "joke", "turn_update": "continues_joke"},
                        action="reply",
                        query=f"群聊测试第{turn_idx}句哈哈",
                    )
                    assert pkt["schema_version"] == 1
                    assert pkt["scope"] == sc
                    assert pkt["persona"] == test_hash
                    assert pkt["persona_id"] == "wb_natsuume_anan"
                    assert len(pkt["items"]) == 1, f"Group {sc} returned empty under {test_hash[:12]}"
                    item = pkt["items"][0]
                    assert item["provenance_complete"] is True
                    assert len(item["value"]["traits"]) >= 1
                    examples = item["value"]["examples"]
                    assert len(examples) >= 2, f"Group {sc} returned fewer than 2 examples: {examples}"
                    assert len(examples) <= 3
                    assert len(json.dumps(pkt, ensure_ascii=False, allow_nan=False)) <= 4000

                    sids = set(item["selection"]["sample_ids"])
                    assert item["selection"]["example_ids"] == item["selection"]["sample_ids"]
                    assert item["value"]["rotated_sample_ids"] == item["selection"]["sample_ids"]

                    # Verify frozen re-validation passes verbatim without re-rotating!
                    frozen = {k: item[k] for k in ("source_id", "revision", "selection")}
                    reval = engine.expressions.context(
                        scope=sc,
                        persona=test_hash,
                        persona_id="wb_natsuume_anan",
                        member="test_member",
                        frozen=frozen,
                    )
                    assert reval["items"] == pkt["items"], f"Frozen mismatch on {sc}"

                    # All groups with >= 12 samples must have ZERO repeat across 3 turns!
                    if sc != "夏目安安:GroupMessage:746594075":
                        recent_union = set().union(*drawn_history[-3:]) if drawn_history else set()
                        assert not (sids & recent_union), f"Group {sc} turn {turn_idx} repeated sample: {sids & recent_union}"
                    drawn_history.append(sids)

        # Performance regression guard on largest live group (620537488: 592 ee, 62 sp, 2 es):
        big_sc = "夏目安安:GroupMessage:620537488"
        engine.current_personas[big_sc] = full_live_hash
        # Warm pool cache once
        warm_pkt = engine.expressions.context(
            scope=big_sc,
            persona=full_live_hash,
            persona_id="wb_natsuume_anan",
            member="perf_member",
            scene={"communication_intent": "banter", "expression_mode": "joke", "turn_update": "continues_joke"},
            action="reply",
            query="性能基准预热",
        )
        assert len(warm_pkt["items"]) == 1
        t0 = time.perf_counter()
        for i in range(20):
            warm_pkt = engine.expressions.context(
                scope=big_sc,
                persona=full_live_hash,
                persona_id="wb_natsuume_anan",
                member="perf_member",
                scene={"communication_intent": "banter", "expression_mode": "joke", "turn_update": "continues_joke"},
                action="reply",
                query=f"性能基准{i}",
            )
        warm_ms = (time.perf_counter() - t0) * 1000.0 / 20.0
        assert warm_ms < 5.0, f"Warm expressions.context too slow: {warm_ms:.2f} ms"

        row = warm_pkt["items"][0]
        frozen = {k: row[k] for k in ("source_id", "revision", "selection")}
        t0 = time.perf_counter()
        for _ in range(20):
            reval = engine.expressions.context(
                scope=big_sc,
                persona=full_live_hash,
                persona_id="wb_natsuume_anan",
                member="perf_member",
                frozen=frozen,
            )
            assert reval["items"] == warm_pkt["items"]
        frozen_ms = (time.perf_counter() - t0) * 1000.0 / 20.0
        assert frozen_ms < 1.0, f"Frozen expressions.context too slow: {frozen_ms:.2f} ms"
    finally:
        store.close()
