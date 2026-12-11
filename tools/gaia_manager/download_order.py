"""Pure source-priority and retry-cohort selection for a single product.

Call only for a new batch, after retry deadlines have been applied. Existing
UWS pending batches retain their original ordered keys/IDs and bypass selection.
"""
from __future__ import annotations

from collections.abc import Mapping
import re

_PRODUCTS = frozenset("ap_rvs ap_xp gaia_source all_source_flags vari_rotation_modulation ap_emission epoch_photometry spurious_signal gaia_source_environment all_source_astrometry dr3_neighbourhood gaia_exoplanet_candidates all_source_photometry all_source_rvs epoch_astrometry".split())
_CURSOR = "gaia-manager-download-order-v1"
_PREFERRED_TURNS = 4


def _source(value):
    if not isinstance(value, str) or not re.fullmatch(r"[1-9][0-9]*", value) or int(value) > 2**63 - 1:
        raise ValueError("Download order requires exact positive int64 source strings")
    return value


def _attempt(value, *, nullable=False):
    if value is None and nullable:
        return None
    if type(value) is not int or value < 0:
        raise ValueError("Download order requires nonnegative integer attempt counts")
    return value


def _cursor(value):
    if value is None or type(value) is int:
        _attempt(value, nullable=True)
        # Activating source priority starts fresh per-tier rotation rather than
        # carrying a provisional cohort index into the selected-source tier.
        return {"schema": _CURSOR, "preferred": None, "other": None,
                "preferred_streak": 0, "last_tier": None,
                "preferred_retry": None, "preferred_fresh_streak": 0}
    if not isinstance(value, Mapping) or value.get("schema") != _CURSOR:
        raise ValueError("Unsupported download-order cursor")
    required = {"schema", "preferred", "other", "preferred_streak", "last_tier"}
    optional = {"preferred_retry", "preferred_fresh_streak"}
    if not required <= set(value) or set(value) - required - optional or value["last_tier"] not in (None, "preferred", "other"):
        raise ValueError("Malformed download-order cursor")
    for name in ("preferred", "other"):
        _attempt(value[name], nullable=True)
    if type(value["preferred_streak"]) is not int or not 0 <= value["preferred_streak"] <= _PREFERRED_TURNS:
        raise ValueError("Invalid preferred-source turn count")
    result = dict(value)
    result.setdefault("preferred_retry", None)
    result.setdefault("preferred_fresh_streak", 0)
    _attempt(result["preferred_retry"], nullable=True)
    if result["preferred_retry"] == 0:
        raise ValueError("Preferred retry cursor must identify a positive retry count")
    if type(result["preferred_fresh_streak"]) is not int or not 0 <= result["preferred_fresh_streak"] <= _PREFERRED_TURNS:
        raise ValueError("Invalid preferred fresh-source turn count")
    return result


def select_batch(available_keys, todo, attempts, preferred_source_ids, last_cohort, size):
    """Return ``(ordered_keys, attempt_count, updated_cursor)`` for one product.

    Exact selected source IDs take precedence over provisional task flags.
    Within the preferred tier, allow four fresh batches before a retry batch;
    positive retry counts rotate independently. Shrink only the chosen cohort.
    When both tiers remain eligible, one other-source batch gets a turn after
    four preferred batches. With ``preferred_source_ids=None``, the
    old integer-cursor cohort policy is retained. This function never mutates
    its inputs and performs no I/O, ownership changes or job submissions.
    """
    if type(size) is not int or not 1 <= size <= 1000:
        raise ValueError("Download batch size must be an integer in 1..1000")
    if (not isinstance(available_keys, (list, tuple)) or not available_keys
            or any(not isinstance(key, str) for key in available_keys)
            or len(set(available_keys)) != len(available_keys)):
        raise ValueError("Download selection needs a nonempty ordered list of unique keys")
    if not isinstance(todo, Mapping) or not isinstance(attempts, Mapping):
        raise ValueError("Download tasks and attempts must be mappings")
    validated, products = [], set()
    for key in available_keys:
        if not isinstance(key, str) or key.count(":") != 1 or key not in todo:
            raise ValueError("Eligible download key is malformed or unassigned")
        sid, product = key.split(":")
        _source(sid)
        task = todo[key]
        if (product not in _PRODUCTS or not isinstance(task, Mapping)
                or task.get("source_id") != sid or task.get("product") != product):
            raise ValueError("Eligible key differs from its assigned source/product")
        count = _attempt(attempts.get(key, 0))
        validated.append((key, sid, count))
        products.add(product)
    if len(products) != 1:
        raise ValueError("Download selection must contain exactly one product")

    priority_enabled = preferred_source_ids is not None
    cursor = _cursor(last_cohort)
    if priority_enabled:
        if not isinstance(preferred_source_ids, (list, tuple)):
            raise ValueError("Preferred source IDs must be an exact source list")
        preferred = {_source(value) for value in preferred_source_ids}
        if len(preferred) != len(preferred_source_ids):
            raise ValueError("Preferred source IDs must be unique")
        grouped = {"preferred": [], "other": []}
        for key, sid, count in validated:
            grouped["preferred" if sid in preferred else "other"].append((key, count))
        tier = ("preferred" if grouped["preferred"] and
                (not grouped["other"] or cursor["preferred_streak"] < _PREFERRED_TURNS) else "other")
        rows, last = grouped[tier], cursor[tier]
        if tier == "preferred":
            fresh = [(key, count) for key, count in rows if count == 0]
            retry = [(key, count) for key, count in rows if count > 0]
            if fresh and (not retry or cursor["preferred_fresh_streak"] < _PREFERRED_TURNS):
                rows, last = fresh, None
            else:
                rows, last = retry, cursor["preferred_retry"]
    else:
        rows = [(key, count) for key, sid, count in validated]
        last = last_cohort if type(last_cohort) is int else cursor.get(cursor["last_tier"])

    cohorts = {}
    for key, count in rows:
        cohorts.setdefault(count, []).append(key)
    counts = sorted(cohorts)
    chosen = next((count for count in counts if last is not None and count > last), counts[0])
    selected = cohorts[chosen][:max(1, size // 2**min(chosen, 7))]
    if not priority_enabled:
        return selected, chosen, chosen
    cursor[tier] = chosen
    cursor["last_tier"] = tier
    cursor["preferred_streak"] = min(_PREFERRED_TURNS, cursor["preferred_streak"] + 1) if tier == "preferred" else 0
    if tier == "preferred":
        if chosen == 0:
            cursor["preferred_fresh_streak"] = min(_PREFERRED_TURNS, cursor["preferred_fresh_streak"] + 1)
        else:
            cursor["preferred_fresh_streak"] = 0
            cursor["preferred_retry"] = chosen
    return selected, chosen, cursor
