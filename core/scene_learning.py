"""Opt-in background scene learning and cached reply projection."""
from __future__ import annotations

import asyncio
import time
from collections import defaultdict

from .contract import candidate, clean_persona_id, digest, encode
from .model_projection import format_system_prompt
from .scenes import ANALYZE_SCENES, DISAMBIGUATE, SCENE_CATEGORIES, episodes, scene_labels, select_patterns


class SceneLearning:
    def __init__(self, engine):
        self.engine = engine
        self.recent = {}

    def enabled(self, scope, persona=None, persona_id=''):
        e = self.engine
        if not (e.allowed(scope) and ':GroupMessage:' in scope and e.config.get('scene_learning_enabled', False)):
            return False
        if persona is None and not persona_id:
            return True
        current_p = e.current_personas.get(scope)
        if current_p:
            if persona and current_p == persona:
                return True
            if hasattr(e, 'persona_matches'):
                return e.persona_matches(scope, persona or '', current_p, entry_persona_id=persona_id)
            return False
        resolved_pid = e.resolve_persona_id(scope, persona or '', persona_id=persona_id) if hasattr(e, 'resolve_persona_id') else clean_persona_id(persona_id)
        return bool(resolved_pid or persona)

    def context(self, *, scope, persona, member, persona_id='', scene=None, frozen=None, query='', **_):
        e = self.engine
        logical_pid = e.resolve_persona_id(scope, persona, persona_id=persona_id) if hasattr(e, 'resolve_persona_id') else clean_persona_id(persona_id)
        result = {'schema_version': 1, 'scope': scope, 'persona': persona, 'member': member, 'items': [], 'versions': []}
        if logical_pid:
            result['persona_id'] = logical_pid
        if not self.enabled(scope, persona, persona_id=logical_pid):
            return result
        now = time.time()
        pair_entries = (
            e._entries_for_logical_persona(
                scope, persona, persona_id=logical_pid, categories=('scene_pattern', 'scene_adjustment')
            )
            if hasattr(e, '_entries_for_logical_persona')
            else (e._entries_for(scope, persona) if hasattr(e, '_entries_for') else e.cache)
        )
        matches_persona = (
            (lambda row: e.persona_matches(scope, row['persona'], persona, entry_persona_id=row.get('persona_id', ''), target_persona_id=logical_pid))
            if hasattr(e, 'persona_matches')
            else (lambda row: row['persona'] == persona)
        )
        if frozen is not None:
            if not isinstance(frozen, list) or len(frozen) > 1:
                return result
            wanted = {(r.get('source_id'), r.get('revision')) for r in frozen if isinstance(r, dict)}
            selected = [row for row in pair_entries if row['scope'] == scope and matches_persona(row)
                        and row['category'] == 'scene_pattern' and row.get('scene_policy') == 1 and not row['member']
                        and row['active'] and row['expires'] > now and (row['proposal_id'], row['revision']) in wanted]
        else:
            selected = select_patterns(pair_entries, scope, persona, scene, now, self.recent, query, persona_matches=matches_persona)
        total_budget = e.reply_projection_budget() if hasattr(e, 'reply_projection_budget') else 6000
        if frozen is None and hasattr(e, '_turn_budget_remaining'):
            cap = min(3200, e._turn_budget_remaining(scope, persona, member, query, include_scene=False))
        else:
            cap = min(3200, total_budget)
        for row in selected[:1]:
            value = {k: row['value'][k] for k in ('scene', 'method', 'conditions', 'avoid', 'examples', 'support')}
            item = {'source_id': row['proposal_id'], 'revision': row['revision'], 'member': '', 'category': 'scene_pattern',
                    'source_umo': scope, 'source_uids': row.get('source_uids', []),
                    'provenance_complete': row.get('provenance_complete', False), 'expires': row['expires'], 'value': value}
            item_len = len(encode(item))
            if frozen is None and item_len > cap and value.get('examples'):
                item = {**item, 'value': {**value, 'examples': []}}
                item_len = len(encode(item))
            if item_len <= cap:
                result['items'].append(item)
                result['versions'].append(row['proposal_id'])
                if frozen is None and hasattr(e, '_record_turn_budget'):
                    e._record_turn_budget(scope, persona, member, query, scene=item_len)
        return result

    async def disambiguate(self, *, scope, persona, member, turn_id, text, context=None, **_):
        e = self.engine
        if not self.enabled(scope, persona) or not e.config.get('scene_disambiguation_enabled', False):
            return {}
        if not isinstance(text, str) or len(text) > 4000 or not isinstance(context, list) or len(encode(context)) > 8000:
            return {}
        token = e.scope_token(scope)
        provider = e.provider_for('analysis_provider')
        # This is also capped by the host; queue time counts towards the five seconds.
        try:
            async with asyncio.timeout(5):
                result = await e.invoke_model('analysis_provider', DISAMBIGUATE,
                    {'scope': scope, 'member': member, 'text': text, 'context': context},
                    lambda: self.enabled(scope, persona) and token == e.scope_token(scope),
                    fast_lane=True)
            if token != e.scope_token(scope) or provider != e.provider_for('analysis_provider') or not self.enabled(scope, persona):
                return {}
            if not isinstance(result, dict) or set(result) != set(scene_labels({})):
                return {}
            return scene_labels(result)
        except TimeoutError:
            raise
        except Exception:
            return {}

    def _sources(self, scope, persona, persona_id=''):
        store = self.engine.store
        aliases = (
            self.engine.persona_aliases(scope, persona, persona_id=persona_id)
            if hasattr(self.engine, 'persona_aliases')
            else {persona}
        )
        rows = store.profiles.sources(scope, persona, personas=aliases)
        # Resolve missing explicit parents, at most five hops, within retained native sources.
        found = {e['message_id']: e for e in rows}
        for _ in range(5):
            missing = {e.get('context', {}).get('reply_to') for e in found.values()} - set(found) - {None, ''}
            if not missing:
                break
            additions = store.profiles.sources_for_events(
                scope, persona, [{'message_id': x} for x in missing], personas=aliases
            )
            if not additions:
                break
            found.update(additions)
        group = self.engine.social.groups.get(scope, {}) if self.engine.social else {}
        names = [
            clean
            for u in group.get('users', {}).values()
            if isinstance(u, dict) and u.get('name')
            for clean in (str(u.get('name', '')).strip()[:128],)
            if len(clean) >= 2 and (not clean.isascii() or len(clean) >= 3)
        ][:2000]
        for row in found.values():
            # Keep only names actually present; never copy the whole group directory into each piece of evidence.
            present = [name for name in names if name in row['text']]
            existing_tokens = [
                clean
                for t in row['context'].get('identity_tokens', [])
                for clean in (str(t or '').strip()[:128],)
                if len(clean) >= 2 and (not clean.isascii() or len(clean) >= 3)
            ]
            row['context']['identity_tokens'] = list(dict.fromkeys([*existing_tokens, *present]))
        return list(found.values())

    async def analyze(self, scope, persona):
        e = self.engine
        if not self.enabled(scope, persona):
            return
        async with e.operation('scene_analysis', scope):
            async with e.lock:
                if not self.enabled(scope, persona):
                    return
                token = e.scope_token(scope)
                self.recent = await asyncio.to_thread(e.store.scenes.recent)
            logical_pid = e.resolve_persona_id(scope, persona) if hasattr(e, 'resolve_persona_id') else ''
            storage_key = logical_pid or persona
            aliases = e.persona_aliases(scope, persona, persona_id=logical_pid) if hasattr(e, 'persona_aliases') else {persona}
            sources = await asyncio.to_thread(self._sources, scope, persona, logical_pid)
            pairs = episodes(sources)
            # Preserve the latest complete episodes within the model's input limit.
            while len(encode(pairs)) > 70000:
                pairs.pop(0)
            fingerprint = digest(pairs)
            def previous():
                with e.store.lock:
                    row = e.store.db.execute('SELECT fingerprint FROM scene_analysis WHERE scope=? AND persona=?', (scope, storage_key)).fetchone()
                    if row is None and storage_key != persona:
                        row = e.store.db.execute('SELECT fingerprint FROM scene_analysis WHERE scope=? AND persona=?', (scope, persona)).fetchone()
                    return row[0] if row else None
            if len(pairs) >= 3 and fingerprint != await asyncio.to_thread(previous):
                ids = {identity for pair in pairs for identity in pair['source_ids']}
                submitted = [row for row in sources if row['id'] in ids]
                char_ctx = await asyncio.to_thread(e.character_context_for, scope, persona)
                instruction = format_system_prompt(ANALYZE_SCENES, char_ctx)
                result = await e.invoke_model('analysis_provider', instruction, {'scope': scope, 'episodes': pairs},
                    lambda: self.enabled(scope, persona) and token == e.scope_token(scope)
                    and not e.store.source_withdrawals.has_withdrawn(scope, submitted))
                if not isinstance(result, dict) or set(result) != {'patterns'} or not isinstance(result['patterns'], list) or len(result['patterns']) > 2:
                    raise ValueError('invalid scene analysis output')
                by_id = {p['id']: p for p in pairs}
                new = []
                for value in result['patterns']:
                    if not isinstance(value, dict) or not isinstance(value.get('episode_ids'), list):
                        continue
                    ids = {i for ep in value['episode_ids'] if isinstance(ep, str) and ep in by_id for i in by_id[ep]['source_ids']}
                    evidence = [s for s in sources if s['id'] in ids]
                    raw = {'category': 'scene_pattern', 'key': 'scene', 'member': '', 'value': value,
                           'reason': '跨成员和日期的独立对话；分别审查表达方法与具体内容。',
                           'evidence_ids': [s['id'] for s in evidence], 'days': 30}
                    try:
                        new.append(candidate(raw, evidence, None))
                    except (ValueError, TypeError, KeyError):
                        continue
                async with e.lock:
                    if not self.enabled(scope, persona) or token != e.scope_token(scope):
                        return
                    def commit():
                        with e.store.transaction():
                            if e.store.source_withdrawals.has_withdrawn(scope, submitted):
                                return
                            for data in new:
                                e.store.propose(data, e.mode('scene_pattern'), 'llm:scene-analysis')
                            e.store.db.execute('INSERT OR REPLACE INTO scene_analysis VALUES(?,?,?)', (scope, storage_key, fingerprint))
                    await e.review_write(commit)
            await self.propose_adjustments(scope, persona, token)
            # Retry deferred/failed scene reviews on subsequent cycles, without bypassing claims.
            pending = await asyncio.to_thread(
                e.store.pending_proposals_by_categories, scope, persona, SCENE_CATEGORIES, 64, aliases
            )
            managed = await e.automatic_reviews.enqueue(pending)
            pending_ids = []
            for p in [p for p in pending if p['id'] not in managed
                      and (p['state'] == 'reviewed' or not e.automatic_review_waiting(p, time.time()))][:8]:
                if not self.enabled(scope, persona) or token != e.scope_token(scope):
                    break
                if p['state'] == 'reviewed':
                    from .contract import llm_approved
                    if p['mode'] == 'llm' and e.mode(p['category']) == 'llm' and llm_approved(p):
                        await e.action(p['id'], 'approve', 'system:scene-review', p['updated'])
                else:
                    pending_ids.append(p['id'])
            if pending_ids and self.enabled(scope, persona) and token == e.scope_token(scope):
                await e.review_batch(
                    pending_ids,
                    valid=lambda: self.enabled(scope, persona) and token == e.scope_token(scope),
                    automatic=True,
                )

    async def propose_adjustments(self, scope, persona, token, expression=False):
        e = self.engine
        aliases = e.persona_aliases(scope, persona) if hasattr(e, 'persona_aliases') else {persona}
        facts = await asyncio.to_thread(e.store.scenes.adjustment_evidence, scope, persona, aliases)
        groups = defaultdict(list)
        for fact in facts:
            for ref in fact['context']['scene_feedback']['targets']:
                groups[tuple(ref)].append(fact)
        async with e.lock:
            enabled = e.expressions.enabled if expression else self.enabled
            if not enabled(scope, persona) or token != e.scope_token(scope):
                return
            for (pid, revision), evidence in list(groups.items())[:20]:
                if not any(r['proposal_id'] == pid and r['revision'] == revision and r['category'] == ('expression_style' if expression else 'scene_pattern') and r['active'] and r['expires'] > time.time() for r in e.cache):
                    continue
                category = 'expression_adjustment' if expression else 'scene_adjustment'
                raw = {'category': category, 'key': pid, 'member': '', 'days': 30,
                       'value': {'target_id': pid, 'target_revision': revision, 'penalty': .5, 'feedback_ids': [s['id'] for s in evidence[:20]]},
                       'reason': '两次独立回复收到明确纠正；仅建议降低关联模式优先级，不证明模型实际采用了它。',
                       'evidence_ids': [s['id'] for s in evidence[:20]]}
                try:
                    data = candidate(raw, evidence[:20], None)
                    await e.review_write(lambda: e.store.propose(data, e.mode(category), 'system:scene-feedback'))
                except (ValueError, TypeError):
                    continue
