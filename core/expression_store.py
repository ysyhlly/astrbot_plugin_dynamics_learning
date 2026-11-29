"""Bounded expression scheduling and actual-output repetition observations."""
import json
import time

from .contract import encode
from .expressions import balanced_sample


class ExpressionStore:
    def __init__(self, store):
        self.store = store
        store.db.executescript('''
        CREATE TABLE IF NOT EXISTS expression_analysis(scope TEXT,persona TEXT,last_attempt REAL,frontier INTEGER,
            PRIMARY KEY(scope,persona));
        CREATE TABLE IF NOT EXISTS expression_deliveries(scope TEXT,persona TEXT,message_id TEXT,created REAL,markers TEXT,
            PRIMARY KEY(scope,persona,message_id));
        CREATE INDEX IF NOT EXISTS expression_delivery_time ON expression_deliveries(scope,persona,created);
        CREATE INDEX IF NOT EXISTS expression_deliveries_created ON expression_deliveries(created);
        CREATE TABLE IF NOT EXISTS expression_source_counts(scope TEXT,persona TEXT,counter INTEGER NOT NULL,
            PRIMARY KEY(scope,persona));
        CREATE TRIGGER IF NOT EXISTS expression_source_insert AFTER INSERT ON profile_messages BEGIN
            INSERT INTO expression_source_counts VALUES(NEW.scope,NEW.persona,1)
            ON CONFLICT(scope,persona) DO UPDATE SET counter=counter+1;
        END;
        ''')

    def _sample_limit(self):
        limits = self.store._resource_limits() if hasattr(self.store, '_resource_limits') else {}
        return max(100, int(limits.get('learning_expression_sample_limit', 4000)))

    def sample(self, scope, persona, personas=None):
        sample_limit = self._sample_limit()
        p_list = list(dict.fromkeys(str(p) for p in (personas or (persona,)) if p)) or [persona]
        placeholders = ','.join('?' for _ in p_list)
        with self.store.lock:
            rows = self.store.db.execute(f'''SELECT source_id, body FROM (SELECT source_id, body, created,
                row_number() OVER(PARTITION BY member,cast(created/86400 AS INTEGER) ORDER BY created DESC,rowid DESC) AS n
                FROM profile_messages p WHERE scope=? AND persona IN ({placeholders}) AND created>? AND NOT EXISTS (
                SELECT 1 FROM withdrawn_review_sources w WHERE w.scope=p.scope AND w.member=p.member AND w.message_id=p.source_id
                )) WHERE n<=10 ORDER BY created DESC LIMIT ?''',
                (scope, *p_list, time.time() - 30 * 86400, sample_limit)).fetchall()
            seen = set()
            deduped = []
            for source_id, body in rows:
                if source_id in seen:
                    continue
                seen.add(source_id)
                deduped.append(json.loads(body))
            selected = balanced_sample(deduped)
            parents = {e.get('context', {}).get('reply_to') for e in selected} - {None, ''} - {e['message_id'] for e in selected}
            linked = self.store.profiles.sources_for_events(
                scope, persona, [{'message_id': i} for i in sorted(parents)[:20]], personas=p_list
            )
            counter = self.store.db.execute(
                f'SELECT COALESCE(SUM(counter), 0) FROM expression_source_counts WHERE scope=? AND persona IN ({placeholders})',
                (scope, *p_list),
            ).fetchone()
            frontier = int(counter[0]) if counter and counter[0] else 0
            return selected, list(linked.values()), frontier

    def reserve(self, scope, persona, frontier, now):
        with self.store.transaction():
            old = self.store.db.execute('SELECT last_attempt,frontier FROM expression_analysis WHERE scope=? AND persona=?', (scope, persona)).fetchone()
            if old:
                fresh = frontier - old[1]
                if now - old[0] < 86400 or fresh < 20:
                    return False
            self.store.db.execute('INSERT OR REPLACE INTO expression_analysis VALUES(?,?,?,?)', (scope, persona, now, frontier))
            return True

    def release_reservation(self, scope, persona, frontier, reserved_at):
        with self.store.transaction():
            self.store.db.execute('DELETE FROM expression_analysis WHERE scope=? AND persona=? AND frontier=? AND last_attempt=?',
                                  (scope, persona, frontier, reserved_at))

    def delivered(self, event, entries, persona_matches=None):
        reply = event.get('reply', {})
        if reply.get('delivered') is not True or not reply.get('message_id') or not isinstance(reply.get('text'), str):
            return
        matcher = persona_matches if callable(persona_matches) else (lambda e: e['persona'] == event['persona'])
        now = time.time()
        markers = {t['marker'] for e in entries if e['scope'] == event['scope'] and matcher(e)
                   and e['category'] == 'expression_style' and e['active'] and e['expires'] > now
                   for t in e['value']['traits'] if t.get('marker') and t['marker'] in reply['text']}
        with self.store.transaction():
            self.store.db.execute('INSERT OR IGNORE INTO expression_deliveries VALUES(?,?,?,?,?)',
                (event['scope'], event['persona'], str(reply['message_id']), event['received_at'], encode(sorted(markers))))

    def recent(self, persona_key=None):
        result = {}
        cutoff = time.time() - 3600
        resolve_key = persona_key if callable(persona_key) else (lambda _scope, persona: persona)
        with self.store.lock:
            rows = self.store.db.execute('''SELECT scope,persona,markers,created FROM (
                SELECT *,row_number() OVER(PARTITION BY scope,persona ORDER BY created DESC) AS n
                FROM expression_deliveries WHERE created>?) WHERE n<=3''', (cutoff,))
            for row in rows:
                pkey = resolve_key(row[0], row[1]) or row[1]
                entry = result.setdefault((row[0], pkey), {'markers': set(), 'examples': set(), 'turns': [], 'expires': 0})
                entry['expires'] = max(entry['expires'], row[3] + 3600)
                entry['markers'].update(json.loads(row[2]))
            # Provider evidence only controls prompt diversity; it does not claim adoption.
            rows = self.store.db.execute('''SELECT scope,persona,body,created FROM (
                SELECT *,row_number() OVER(PARTITION BY scope,persona ORDER BY created DESC) AS n
                FROM scene_receipts WHERE stage='provider' AND created>?) WHERE n<=3 ORDER BY created ASC''', (cutoff,))
            for row in rows:
                pkey = resolve_key(row[0], row[1]) or row[1]
                entry = result.setdefault((row[0], pkey), {'markers': set(), 'examples': set(), 'turns': [], 'expires': 0})
                entry['expires'] = max(entry['expires'], row[3] + 3600)
                turn_samples = set()
                for ref in json.loads(row[2]).get('refs', []):
                    ids = ref.get('sample_ids') or ref.get('example_ids') or []
                    turn_samples.update(s for s in ids if isinstance(s, str) and s)
                if turn_samples:
                    entry['examples'].update(turn_samples)
                    entry['turns'].append(turn_samples)
                    if len(entry['turns']) > 3:
                        entry['turns'] = entry['turns'][-3:]
        return result

    def purge(self, scope):
        for table in ('expression_analysis', 'expression_deliveries', 'expression_source_counts'):
            self.store.db.execute('DELETE FROM ' + table + ' WHERE scope=?', (scope,))

    def prune(self, days, *, batch_size=500):
        cutoff = time.time() - max(1, int(days)) * 86400
        self.store._prune_batched('expression_deliveries', 'created<?', (cutoff,), batch_size=batch_size)
