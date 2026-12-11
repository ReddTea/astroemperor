"""Transactional operational state; ready means verified delivery to Sirius."""
from contextlib import contextmanager
from datetime import datetime, timezone
import csv
import fcntl
import io
import json
import os
from pathlib import Path
import sqlite3
import tempfile


def utc():
    return datetime.now(timezone.utc).isoformat()


def atomic(path, content):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix='.' + path.name, dir=path.parent)
    try:
        with os.fdopen(fd, 'w') as stream:
            stream.write(content)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(name, path)
    finally:
        if os.path.exists(name):
            os.unlink(name)


def write_json(path, value):
    atomic(path, json.dumps(value, indent=2, allow_nan=False) + '\n')


@contextmanager
def cycle_lock(root):
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    with (root / 'cycle.lock').open('a') as guard:
        fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


class State:
    def __init__(self, root, targets):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(self.root / 'manager.sqlite3', timeout=30)
        self.db.row_factory = sqlite3.Row
        self.db.executescript('''
            PRAGMA journal_mode=WAL;
            CREATE TABLE IF NOT EXISTS targets (
                target TEXT PRIMARY KEY, ordinal INTEGER NOT NULL,
                epoch_sha256 TEXT, generation TEXT, ready_receipt TEXT,
                status TEXT NOT NULL DEFAULT 'waiting_for_epochs', error TEXT,
                updated_utc TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS products (
                target TEXT NOT NULL, product TEXT NOT NULL, status TEXT NOT NULL,
                path TEXT, sha256 TEXT, detail TEXT NOT NULL, updated_utc TEXT NOT NULL,
                PRIMARY KEY(target,product));
            CREATE TABLE IF NOT EXISTS cloak (
                target TEXT NOT NULL, generation TEXT NOT NULL, status TEXT NOT NULL,
                job_id TEXT, detail TEXT NOT NULL, updated_utc TEXT NOT NULL,
                PRIMARY KEY(target,generation));
            CREATE TABLE IF NOT EXISTS events (
                id INTEGER PRIMARY KEY, utc TEXT NOT NULL, stage TEXT NOT NULL,
                target TEXT, detail TEXT NOT NULL);
        ''')
        if len(targets) != len(set(targets)):
            raise ValueError('Roster contains duplicate target labels')
        existing = {r['target'] for r in self.db.execute('SELECT target FROM targets')}
        if existing and existing != set(targets):
            raise ValueError('State belongs to a different frozen roster')
        with self.db:
            self.db.executemany('INSERT OR IGNORE INTO targets(target,ordinal,updated_utc) VALUES(?,?,?)',
                                [(target, i, utc()) for i, target in enumerate(targets)])

    def event(self, stage, detail, target=None):
        with self.db:
            self.db.execute('INSERT INTO events(utc,stage,target,detail) VALUES(?,?,?,?)',
                            (utc(), stage, target, json.dumps(detail)))

    def inventory(self, records, *, replace=True):
        """Replace observations, or explicitly merge a bounded partial audit."""
        known = {r['target'] for r in self.db.execute('SELECT target FROM targets')}
        rows = []
        for target, products in records.items():
            if target not in known:
                raise ValueError('Inventory target escapes roster: ' + target)
            for product, record in products.items():
                rows.append((target, product, record['status'], record.get('path'),
                             record.get('sha256'), json.dumps(record), utc()))
        with self.db:
            if replace:
                self.db.execute('DELETE FROM products')
            self.db.executemany('INSERT OR REPLACE INTO products VALUES(?,?,?,?,?,?,?)', rows)

    def target(self, name):
        row = self.db.execute('SELECT * FROM targets WHERE target=?', (name,)).fetchone()
        return dict(row) if row else None

    def target_status(self, name, status, *, epoch_sha256=None, generation=None, receipt=None, error=None):
        if status not in {'waiting_for_epochs', 'preparing', 'processing', 'prepared', 'blocked', 'ready'}:
            raise ValueError('Invalid EMPRESS target state')
        if status == 'ready':
            if (not receipt or not generation or not epoch_sha256
                    or receipt.get('remote_verified') is not True
                    or not receipt.get('manifest_sha256')
                    or any(receipt.get(key) != expected for key, expected in
                           (('target', name), ('generation', generation), ('epoch_sha256', epoch_sha256)))):
                raise ValueError('Ready requires an epoch identity and exactly bound verified remote receipt')
        else:
            # Prior generations remain in the cloak history; they must not
            # become current completion credit while a replacement is pending.
            generation = None
            receipt = None
        with self.db:
            self.db.execute('''UPDATE targets SET status=?, epoch_sha256=?,
                generation=?,ready_receipt=?,error=?,updated_utc=? WHERE target=?''',
                (status, epoch_sha256, generation, json.dumps(receipt) if receipt else None, error, utc(), name))

    def cloak_status(self, target, generation, status, detail):
        if status not in {'pending', 'submitting', 'cloaking', 'cloaked', 'failed', 'blocked', 'unknown'}:
            raise ValueError('Invalid CLOAK state')
        current = self.target(target)
        if current is None or not generation:
            raise ValueError('CLOAK state requires a roster target and nonempty generation')
        if status == 'cloaked' and detail.get('computational_success') is not True:
            raise ValueError('Cloaked requires a verified computational success receipt')
        if current['status'] == 'ready' and current['generation'] == generation:
            receipt = json.loads(current['ready_receipt'])
            if any(detail.get(key) != receipt.get(key) for key in ('epoch_sha256', 'manifest_sha256')):
                raise ValueError('CLOAK observation differs from the current delivered input pins')
        with self.db:
            old = self.db.execute('SELECT status FROM cloak WHERE target=? AND generation=?',
                                  (target,generation)).fetchone()
            if (old and old['status'] == 'cloaked' and status != 'cloaked'
                    and not (status == 'failed' and detail.get('computational_success') is False)):
                raise ValueError('Completed computational receipt cannot be downgraded')
            self.db.execute('INSERT OR REPLACE INTO cloak VALUES(?,?,?,?,?,?)',
                (target, generation, status, detail.get('job_id'), json.dumps(detail), utc()))

    def export(self, archive_root, products):
        archive = Path(archive_root)
        targets = list(self.db.execute('SELECT * FROM targets ORDER BY ordinal'))
        ready = [r['target'] for r in targets if r['status'] == 'ready']
        atomic(archive / 'targets_with_GDR4_through_empress_ready.txt', ''.join(t + '\n' for t in ready))
        write_json(archive / 'targets_with_GDR4_through_empress_ready.json', {
            'schema':'gaia-manager-empress-ready-v1','updated_utc':utc(),
            'target_count':len(targets),'ready_count':len(ready),
            'targets':{r['target']:json.loads(r['ready_receipt']) for r in targets if r['status']=='ready'}})
        cloak = {(r['target'],r['generation']):dict(r) for r in self.db.execute('SELECT * FROM cloak')}
        current_cloak = []
        active_cloak = [run for run in cloak.values() if run['status'] in {'submitting','cloaking'}]
        active_requests = set()
        for run in active_cloak:
            detail = json.loads(run['detail'])
            active_requests.add(run['job_id'] or detail.get('batch_id') or
                                (run['target'],run['generation']))
        out = io.StringIO()
        writer = csv.writer(out)
        writer.writerow(['target','cloaking','cloaked','status','generation','job_id','updated_utc',
                         'active_job_ids','active_generations'])
        for row in targets:
            run = cloak.get((row['target'],row['generation']), {}) if row['status'] == 'ready' else {}
            if run:
                current_cloak.append(run)
            active = [item for item in active_cloak if item['target'] == row['target']]
            status = run.get('status', row['status'])
            writer.writerow([row['target'],int(bool(active)),int(status=='cloaked'),
                             status,row['generation'] or '',run.get('job_id') or '',run.get('updated_utc',row['updated_utc']),
                             ';'.join(item['job_id'] for item in active if item['job_id']),
                             ';'.join(item['generation'] for item in active)])
        atomic(archive / 'targets_cloaking_cloaked.csv', out.getvalue())
        out = io.StringIO()
        writer = csv.writer(out)
        writer.writerow(['target','product','status','path','sha256','updated_utc'])
        counts = {p:{} for p in products}
        for row in self.db.execute('SELECT p.* FROM products p JOIN targets t USING(target) ORDER BY t.ordinal,p.product'):
            writer.writerow([row[k] or '' for k in ('target','product','status','path','sha256','updated_utc')])
            counts.setdefault(row['product'],{}).setdefault(row['status'],0)
            counts[row['product']][row['status']] += 1
        atomic(archive / 'products_manifest.csv', out.getvalue())
        summary = {'schema':'gaia-manager-summary-v1','updated_utc':utc(),'targets':len(targets),
                   'empress_ready':len(ready),'products':counts,
                   'active_cloak_jobs':len(active_requests),
                   'active_cloak_systems':len(active_cloak),
                   'actively_cloaking_targets':len({run['target'] for run in active_cloak}),
                   'cloak':{s:sum(r['status']==s for r in current_cloak) for s in sorted({r['status'] for r in current_cloak})},
                   'cloak_history':{s:sum(r['status']==s for r in cloak.values()) for s in sorted({r['status'] for r in cloak.values()})}}
        candidate_status=archive/'_manager/candidates-243/status.json'
        if candidate_status.exists():
            provisional=json.loads(candidate_status.read_text())
            summary['provisional_acquisition']={key:value for key,value in provisional.items()
                if key not in {'completed_source_products','issues'}}
        identity_status=archive/'_manager/identity-sync.json'
        if identity_status.exists():
            summary['identity_review']=json.loads(identity_status.read_text())
        write_json(archive / 'manager_status.json', summary)
        lines = ['# Gaia manager manifesto', '', 'ReddSample_v1: ' + str(len(targets)) + ' target labels (4344 + 127).',
                 '', 'Updated: ' + summary['updated_utc'], '',
                 'A product is completed only after its verified files are filed here. Successful empty queries are recorded separately. Missing and failed requests remain pending or unknown.',
                 '', '| Product | Filed | Queried empty | Confirmed unavailable | Other / pending |', '|---|---:|---:|---:|---:|']
        for product in products:
            c = counts[product]
            filed = c.get('filed',0)
            empty = c.get('queried_empty',0)
            absent=c.get('unavailable',0)
            lines.append(f'| {product} | {filed} | {empty} | {absent} | {len(targets)-filed-empty-absent} |')
        lines += ['', 'Epoch astrometry alone triggers EMPRESS preparation. Other requested Gaia products do not gate it. Native input integrity, target identity and consumer loading still have to pass.',
                  '', f'Verified EMPRESS inputs delivered to Sirius: {len(ready)}.', '',
                  'CLOAK states describe computational execution. A completed run does not establish a planet detection or adequate scientific convergence.',
                  '', f'Active CLOAK job requests across preserved input generations: {len(active_requests)}; active system generations: {len(active_cloak)}. Current completion credit requires the currently delivered generation; active earlier jobs remain visible in the target list.',
                  '', 'Detailed current files: [products_manifest.csv](./products_manifest.csv), [EMPRESS ready targets](./targets_with_GDR4_through_empress_ready.txt), [CLOAK target states](./targets_cloaking_cloaked.csv).',
                  '', 'Configuration, logs, per-stage receipts and transactional state live in [_manager/](./_manager/).']
        if 'provisional_acquisition' in summary:
            provisional=summary['provisional_acquisition']
            lines += ['',f"Unconfirmed acquisition covers {provisional['requested_targets']} targets; {provisional['targets_with_source_candidates']} currently have candidate source IDs and {provisional['targets_with_epoch_astrometry']} have at least one verified candidate epoch-astrometry file. These do not count as confirmed target coverage or inference readiness.",
                      '', 'Candidate data and availability: [candidate products manifest](./_manager/candidates-243/products_manifest.csv), [discovery checkpoint](./_manager/candidates-243/current.json).']
        atomic(archive / 'MANIFESTO.md','\n'.join(lines)+'\n')
        return summary
