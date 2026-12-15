"""Fail-closed classification of Gate G confirmation receipts, without a model runtime."""
from dataclasses import dataclass
import math
import re

import audit

N = 400
CONDITIONS = frozenset(audit.CONDITIONS)
DIGEST = re.compile("[0-9a-fA-F]{64}")


@dataclass(frozen=True)
class Limits:
    risk_ratio: float = .01
    clean_loss: float = .05
    any_edit_loss: float = .05


PRIMARY = Limits()


def _counts(evidence: list) -> tuple[int, int, int, int]:
    indices, hashes = set(), set()
    accepted = survivors = clean = edits = 0
    for unit in evidence:
        if type(unit) is not dict:
            raise ValueError("Bad unit")
        i, sha, decisions = unit["index"], unit["result_sha"], unit["decisions"]
        if type(i) is not int or not 0 <= i < N or i in indices:
            raise ValueError("Repeated or invalid index")
        if type(sha) is not str or not DIGEST.fullmatch(sha) or sha.lower() in hashes:
            raise ValueError("Missing or duplicate receipt")
        if type(decisions) is not dict or decisions.keys() != CONDITIONS:
            raise ValueError("Incomplete schedule")
        indices.add(i)
        hashes.add(sha.lower())
        lost = set()
        for condition, row in decisions.items():
            if type(row) is not dict or any(type(row[k]) is not bool for k in ("base", "new")):
                raise ValueError("Expected boolean outcomes")
            if row["new"] and not row["base"]:
                raise ValueError("A veto cannot promote")
            if row["base"] and not row["new"]:
                lost.add(condition)
        accepted += decisions["s150"]["base"]
        survivors += decisions["s150"]["new"]
        clean += "clean" in lost
        edits += not lost.isdisjoint(audit.EDITS)
    return accepted, survivors, clean, edits


def decide(report: object) -> bool:
    if type(report) is not dict or report.get("cohort") != "confirm" or report.get("plan_sha") != audit.PLAN:
        return False
    if report.get("scope", "confirm") != "confirm" or report.get("exploratory", False) is not False:
        return False
    if any(type(report.get(k)) is not int or report[k] != N for k in ("n", "audited_keys")):
        return False
    evidence, bounds = report.get("evidence"), report.get("upper95")
    if type(evidence) is not list or len(evidence) != N or type(bounds) is not dict:
        return False
    try:
        accepted, survivors, clean, edits = _counts(evidence)
    except (KeyError, ValueError):
        return False
    if not accepted:
        return False
    actual = Limits(audit.upper(survivors, accepted), audit.upper(clean, N), audit.upper(edits, N))
    if bounds.keys() != vars(actual).keys():
        return False
    for key, value in vars(actual).items():
        supplied = bounds[key]
        if type(supplied) not in (int, float) or not 0 <= supplied <= 1:
            return False
        if not math.isclose(value, supplied, abs_tol=1e-9, rel_tol=0) or value > getattr(PRIMARY, key):
            return False
    return True
