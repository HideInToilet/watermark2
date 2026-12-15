"""Offline checks of the recorded experiment. Worker submissions are inert data."""
import csv
import hashlib
import json
from pathlib import Path
from statistics import median
import unittest

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "reports/context_audit_20261214"
HARNESS = ROOT / "tools/context_eval"


def sha(data):
    return hashlib.sha256(data).hexdigest()


def git_id(kind, data):
    return hashlib.sha1(f"{kind} {len(data)}\0".encode() + data).hexdigest()


def read(name):
    return json.loads((DATA / name).read_bytes())


class ContextAuditTests(unittest.TestCase):
    def test_registered_design_and_assignment(self):
        record = read("registration.json")
        self.assertEqual(git_id("commit", record["object"].encode()), record["commit"])
        tree = bytearray()
        for entry in record["listing"].splitlines():
            attrs, name = entry.split("\t")
            mode, kind, oid = attrs.split()
            data = (HARNESS / name).read_bytes()
            if name == "run.py":
                lines = data.decode().splitlines(True)
                for start, stop, original in reversed(record["runner_restore"]):
                    lines[start:stop] = original
                data = "".join(lines).encode()
            self.assertEqual(git_id(kind, data), oid)
            self.assertEqual(sha(data), read("lock.json")["design"][name])
            tree.extend(f"{mode} {name}\0".encode() + bytes.fromhex(oid))
        self.assertEqual(git_id("tree", tree), record["object"].split()[1])
        self.assertEqual(sha((DATA / "lock.json").read_bytes()), read("score.json")["lock"])

    def test_records(self):
        score, order = read("score.json"), read("order.json")
        arms = read("lock.json")["arms"]
        self.assertCountEqual(order.values(), arms.keys())
        self.assertEqual(set(order), set(score["records"]))
        warnings = read("warnings.json")
        sessions = {"judge": score["judge"]}
        trees, roots, common, artifacts = {}, {}, set(), set()
        for label, row in score["records"].items():
            arm, trace = row["arm"], row["trace"]
            self.assertEqual(arm, arms[order[label]])
            self.assertEqual(trees.setdefault(arm, trace["tree"]), trace["tree"])
            self.assertEqual(roots.setdefault(arm, trace["root"]), trace["root"])
            common.add(trace["common"])
            artifacts.add(trace["artifact"])
            self.assertEqual(sha(row["source"].encode()), trace["artifact"])
            self.assertEqual(trace["requested"], list(trace["opened"]))
            self.assertEqual(len(trace["opened"]), 6)
            for stage in ("selection", "synthesis"):
                sessions[f"{label}.{stage}"] = trace[stage]
        self.assertEqual(len(artifacts), 9)
        self.assertEqual(len(common), 1)
        self.assertEqual(len(set(trees.values())), 3)
        self.assertEqual(len(set(roots.values())), 3)
        self.assertEqual(len({s["thread"] for s in sessions.values()}), 19)
        for key, session in sessions.items():
            self.assertEqual(session["events"][-1], "turn.completed")
            self.assertLessEqual(set(session["items"]), {"agent_message", "error", "reasoning"})
            self.assertEqual(session["items"].count("error"), len(warnings[key]))
            self.assertLessEqual(set(warnings[key]), {"preview flag", "HTTPS fallback"})

    def test_recompute_pruning(self):
        score = read("score.json")
        totals = {arm: [] for arm in "ABC"}
        for key, row in score["records"].items():
            self.assertEqual(len(row["probes"]), 10)
            self.assertLessEqual(set(row["probes"]), {0, 1})
            votes = score["grades"][key][:2]
            self.assertLessEqual(set(votes), {0, 1, 2})
            self.assertEqual(row["score"], sum(row["probes"]) + sum(votes))
            totals[row["arm"]].append(row["score"])
        self.assertEqual([len(v) for v in totals.values()], [3]*3)
        medians = {a: median(v) for a, v in totals.items()}
        self.assertEqual(medians, score["medians"])
        winner = "C"
        for arm in ("B", "A"):
            if medians[arm] >= medians[winner] + 2:
                winner = arm
        self.assertEqual(winner, score["winner"])

    def test_pinned_protocols(self):
        with (DATA / "inventory.csv").open(encoding="utf8", newline="") as stream:
            inventory = list(csv.DictReader(stream))
        seen = set()
        records = read("score.json")["records"].values()
        for item in inventory:
            path = item["path"]
            self.assertNotIn(path, seen)
            seen.add(path)
            for arm in "ABC":
                traces = [r["trace"] for r in records if r["arm"] == arm]
                count = sum(path in t["opened"] for t in traces)
                self.assertEqual(count, int(item["opens_" + arm]))
                if count and path.endswith(".md"):
                    self.assertEqual(sha((ROOT / path).read_bytes()), traces[0]["opened"][path])
        self.assertEqual(sum(p.endswith(".md") for p in seen), 176)
