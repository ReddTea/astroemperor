"""Operational download order from EMPRESS markers, never scientific selection."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path


def ruled_out_targets(config):
    """Read current review memory only when the installation opts into priority.

    Missing review records have no marker. Malformed existing evidence must not
    silently turn a ruled-out target into a preferred target.
    """
    path = Path(config['state_root']) / 'download-priority.json'
    if not path.exists():
        return None
    policy = json.loads(path.read_text())
    if (policy.get('schema') != 'gaia-manager-download-priority-v1'
            or policy.get('policy') != 'empress_not_ruled_out_first'):
        raise ValueError('Unsupported download priority policy')
    records = Path(policy['review_root']) / 'records'
    if not records.is_dir():
        raise ValueError('EMPRESS review memory is unavailable')
    result = set()
    for record in records.glob('*.json'):
        value = json.loads(record.read_text())
        target = value.get('target')
        if (value.get('schema') != 'empress-data-workspace-memory-v1'
                or not isinstance(target, str)
                or record.stem != hashlib.sha256(target.encode()).hexdigest()[:20]):
            raise ValueError('EMPRESS priority record identity differs')
        review = value['review']
        marker = review['flags']['rule_out']
        if type(marker) is not bool:
            raise ValueError('EMPRESS Rule out marker must be Boolean')
        if marker or review.get('priority_override') == 9:
            result.add(target)
    return result


def selected_sources_first(config, campaign=None):
    """Read the optional acquisition-only preference for selected source IDs."""
    path = Path(config['state_root']) / 'download-priority.json'
    if not path.exists():
        return None
    policy = json.loads(path.read_text())
    enabled = policy.get('selected_sources_first', False)
    if type(enabled) is not bool:
        raise ValueError('Selected-source download priority must be Boolean')
    if not enabled:
        return None
    if campaign is None:
        campaign = json.loads(Path(config['campaign_plan']).read_text())
    sources = set()
    for row in campaign['targets'].values():
        sid = row.get('selected_source_id')
        if sid is None:
            continue
        if not isinstance(sid, str) or not sid.isascii() or not sid.isdecimal() or not 0 < int(sid) < 2**63:
            raise ValueError('Selected-source download priority needs exact source IDs')
        sources.add(sid)
    return sources


def order_tasks(tasks, ruled_out, *, selected_sources=None):
    """Stable operational tiers, preserving every request and its ownership."""
    if ruled_out is None and selected_sources is None:
        return list(tasks)
    def deferred(task):
        targets = task['targets']
        if not isinstance(targets, list) or not targets:
            raise ValueError('Download priority requires target associations')
        return ruled_out is not None and all(target in ruled_out for target in targets)
    return sorted(tasks, key=lambda row: (
        selected_sources is not None and row['source_id'] not in selected_sources,
        deferred(row)))
