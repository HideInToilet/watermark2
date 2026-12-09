"""Checkpointed generation, independent calibration and paired SDXL panels."""

from dataclasses import dataclass
from hashlib import sha256
from itertools import combinations
import time

import numpy as np
from scipy.stats import beta, binomtest

from ..gateC_confirm_20261203 import gateC_core as core
from ..gateC_confirm_20261203.stageC2_pgd_pc import config_sha256, open_verified_rgb
from . import carrier
from .checkpoints import png_bytes
from .cohorts import seed_for
from .protocol import (APPD, ARMS, BARE, BENIGN_CONDITIONS, BLOCK_SIZE, BLOCKS, CONDITIONS, CONFIRM_CORE,
                       CONFIRM_IMPRINT, CORE_CONDITIONS, DCT, DISTORTIONS, DRIFTS, IMPRINT_CONDITIONS,
                       IMPRINT_STRATA, IMPRINT_UPDATES, REF_FIELD, SCRUB_CONDITIONS, SMOKE_UPDATES, SPLITS,
                       VERDICTS, decision, finite, freeze_calibration, reference_veto, require, require_sha,
                       validate_drift, validate_per_block, validate_score)
from .runtime import SIZE, distort, rgb1024


@dataclass(frozen=True)
class Case:
    key_name: str
    source: dict
    cover: dict | None = None
    reprompt: dict | None = None

    @property
    def uid(self):
        return self.source["uid"]

    @property
    def prefix(self):
        return f"{self.key_name}/{self.uid}"


class Panel:
    def __init__(self, queue, images, checkpoints, key_digests, *, runtime=None, keys=None, projection=None,
                 inputs=None):
        self.cohorts = queue["cohorts"]
        self.images, self.store = images, checkpoints
        self.inputs = checkpoints if inputs is None else inputs
        self.runtime, self.projection = runtime, projection
        self.keys, self.key_digests = keys or {}, key_digests
        self.allow_compute = runtime is not None

    def identity(self, case):
        return {"key_sha256": self.key_digests[case.key_name], "key_name": case.key_name,
                "source": case.source, "cover": case.cover, "reprompt": case.reprompt}

    def rgb(self, row):
        return rgb1024(open_verified_rgb(self.images / row["file_name"], row["sha256"]))

    def timed(self, compute):
        start = time.perf_counter()
        mark = len(self.runtime.metrics)
        result = compute()
        return result, {"seconds": time.perf_counter() - start, "stages": self.runtime.metrics[mark:]}

    def checkpoint(self, name, identity, compute, *, evidence=None, imprint_inner_ckpt=None):
        def process():
            outcome, metrics = self.timed(compute)
            return {"outcome": outcome, "metrics": metrics}

        result = self.store.record(name, identity, process, allow_compute=self.allow_compute)
        metrics = result["metrics"]
        require(finite(metrics["seconds"]) and metrics["seconds"] >= 0, f"Invalid elapsed time in {name}")
        if imprint_inner_ckpt is not None and "failure" not in result["outcome"]:
            validate_imprint_metrics(metrics, imprint_inner_ckpt)
        if evidence is not None:
            evidence[name] = config_sha256(result)
        return result["outcome"]

    def image(self, name, identity, produce):
        return self.inputs.images(name, identity, lambda: self.timed(produce), allow_compute=self.allow_compute)

    def release(self, case, arm, bare=None):
        def produce():
            key = self.keys[case.key_name]
            seed = case.source["seed"]
            written, _, _ = key.encode_signs(case.uid, np.random.default_rng(seed))
            prompt = case.source["prompt"]
            z = carrier.draft(arm, written, key, case.uid)
            if arm == BARE:
                return self.runtime.generate(prompt, seed, z)
            draft = bare[0] if arm == APPD else self.runtime.generate(prompt, seed, z)
            h = self.runtime.feature(arm, draft)
            payload = h if arm == APPD else core.binarize_sscd(h[None], self.projection)[0]
            return self.runtime.generate(prompt, seed, carrier.embed(arm, written, key, case.uid, payload))

        identity = {**self.identity(case), "arm": arm, "appd_draft_sha256": bare[1] if arm == APPD else None}
        return self.image(f"{case.prefix}/{arm}/release", identity, produce)

    def purified_features(self, image, uid, condition):
        shared = {}

        def run(arm):
            if "purified" not in shared:
                shared["purified"] = self.runtime.purify(image, seed_for("pc", uid, condition))
            if arm not in shared:
                feature = self.runtime.feature(arm, image)
                after = self.runtime.feature(arm, shared["purified"])
                drift = self.runtime.drift(arm, feature, after, self.projection)
                validate_drift(arm, drift)
                shared[arm] = (feature, drift)
            return shared[arm]

        return run

    def score(self, arm, z, key_name, features, weights):
        result, decoded = carrier.candidate(arm, z, self.keys[key_name])
        if decoded is not None:
            feature, result["drift"] = features(arm)
            result["score"] = carrier.score_semantic(arm, decoded, feature, self.projection, np.asarray(weights))
        validate_score(arm, result)
        return result

    def measure_image(self, image, arm, case, condition, weights, *, clean_z=None, smoke=False):
        require(image.mode == "RGB" and image.size == SIZE, "Bad SDXL condition image geometry")
        z = self.runtime.invert(image) if clean_z is None else clean_z
        carrier.latent(z)
        digest = sha256(png_bytes(image)).hexdigest()
        if smoke:
            stats, _ = carrier.candidate(arm, z, self.keys[case.key_name], decode=False)
            validate_score(arm, stats)
            return {"image_sha256": digest, "width": SIZE[0], "height": SIZE[1], "stats": stats,
                    "reference_veto": reference_veto(arm, stats) if stats["index_hat"] is not None
                    and arm in REF_FIELD else None, "finite": True, "inversion_steps": 50}
        get_features = self.purified_features(image, case.uid, condition)
        stats = self.score(arm, z, case.key_name, get_features, weights)
        return {"image_sha256": digest, "stats": stats}

    def rows(self, cohort, shard):
        rows = self.cohorts[cohort]
        if shard is None:
            return rows
        require(shard in (0, 1) and len(rows) % 2 == 0, f"Invalid shard for {cohort}")
        width = len(rows) // 2
        return rows[shard * width:(shard + 1) * width]

    def pc_calibration(self, shard=None):
        by_arm = {arm: [] for arm in DRIFTS}
        for row in self.rows("aux_pc_100", shard):
            uid = row["uid"]
            image, digest = self.image(f"aux_pc_100/{uid}/native", {"source": row}, lambda:
                                       self.runtime.generate_native(row["prompt"], row["seed"]))

            def compute():
                features = self.purified_features(image, uid, "aux_pc_100")
                return {arm: features(arm)[1] for arm in DRIFTS}

            result = self.checkpoint(f"aux_pc_100/{uid}/pc", {"source": row, "native_sha256": digest}, compute)
            require(set(result) == set(DRIFTS), "Incomplete auxiliary PC result")
            for arm in DRIFTS:
                validate_drift(arm, result[arm])
                by_arm[arm].append(result[arm])
        return by_arm

    def appd_pairs(self, shard=None):
        draft_hashes, release_hashes = [], []
        for row in self.rows("aux_appd_64", shard):
            case = Case("aux_appd_64", row)
            bare = self.release(case, BARE)
            release = self.release(case, APPD, bare)

            def compute():
                return {"draft_bits": self.runtime.feature(APPD, bare[0]).tolist(),
                        "release_bits": self.runtime.feature(APPD, release[0]).tolist()}

            result = self.checkpoint(f"{case.prefix}/weights", {**self.identity(case),
                                     "draft_sha256": bare[1], "release_sha256": release[1]}, compute)
            for key, hashes in (("draft_bits", draft_hashes), ("release_bits", release_hashes)):
                bits = result[key]
                require(len(bits) == 128 and all(type(x) is int and x in (0, 1) for x in bits), "Invalid fit bits")
                hashes.append(bits)
        return draft_hashes, release_hashes

    def appd_weights(self):
        draft_hashes, release_hashes = self.appd_pairs()
        require(len(draft_hashes) == len(release_hashes) == SPLITS["aux_appd_64"], "Expected 64 AppD pairs")
        weights = core.fit_tripwire_bit_weights(np.asarray(draft_hashes), np.asarray(release_hashes))
        return weights.tolist()

    def clean_calibration(self, weights, shard=None):
        clean = {arm: [] for arm in ARMS}
        for row in self.rows("cal24", shard):
            case = Case("cal24", row)
            bare = self.release(case, BARE)
            for arm in ARMS:
                released, digest = bare if arm == BARE else self.release(case, arm, bare)
                result = self.checkpoint(f"{case.prefix}/{arm}/clean", {**self.identity(case),
                                         "arm": arm, "release_sha256": digest, "weights": weights},
                                         lambda: self.observe(lambda: self.measure_image(
                                             released, arm, case, "clean", weights)))
                if not result.get("failure"):
                    require(result["image_sha256"] == digest, "Calibration clean image changed")
                clean[arm].append(result["stats"])
        return clean

    def calibrate(self, provenance):
        pc, weights = self.pc_calibration(), self.appd_weights()
        return freeze_calibration(self.clean_calibration(weights), pc, weights, provenance)

    def observe(self, compute):
        try:
            return compute()
        except (FloatingPointError, RuntimeError) as exc:
            kind = "nonfinite" if isinstance(exc, FloatingPointError) else "runtime_error"
            return {"failure": {"kind": kind, "message": str(exc)}, "stats": None}

    def execute_case(self, case, calibration=None, calibration_sha=None, *, smoke=False, phase=None,
                     imprint_inner_ckpt="on"):
        evidence = {} if phase is not None else None
        bare = self.release(case, BARE)
        sibling = None
        if phase != CONFIRM_CORE:
            sibling = self.image(f"{case.prefix}/sibling", self.identity(case), lambda: self.runtime.generate(
                case.source["prompt"], case.source["sibling_seed"]))
        if smoke:
            core_conditions = ("clean", *SCRUB_CONDITIONS)
        else:
            core_conditions = () if phase == CONFIRM_IMPRINT else CORE_CONDITIONS
        imprint_conditions = ()
        if phase != CONFIRM_CORE:
            final_step = SMOKE_UPDATES if smoke else IMPRINT_UPDATES[-1]
            selected = (final_step,) if smoke else IMPRINT_UPDATES
            imprint_conditions = tuple(f"{stratum}_{step}" for stratum in IMPRINT_STRATA for step in selected)

        outcomes = {}
        for arm in ARMS:
            release, digest = bare if arm == BARE else self.release(case, arm, bare)
            identity = {**self.identity(case), "arm": arm, "release_sha256": digest,
                        "calibration_sha256": calibration_sha, "smoke": smoke}
            if sibling is not None:
                identity["sibling_sha256"] = sibling[1]
            arm_rows = {}
            weights = None if smoke else calibration["weights"]
            inverted = None

            def clean_latent():
                nonlocal inverted
                if inverted is None:
                    inverted = self.runtime.invert(release)
                return inverted

            for condition in core_conditions:
                def measure_condition():
                    image, z = release, None
                    if condition == "clean":
                        z = clean_latent()
                    elif condition in SCRUB_CONDITIONS:
                        scrubbed = carrier.scrub_magnitude(arm, clean_latent(), seed_for("scrub_mag", case.uid),
                                                           shell_only=condition == SCRUB_CONDITIONS[1])
                        image = self.runtime.generate(case.source["prompt"], case.source["seed"], scrubbed)
                    elif condition == "reprompt":
                        image = self.runtime.generate(case.reprompt["prompt"], seed_for(condition, case.uid),
                                                      clean_latent(), reprompt=True)
                    else:
                        image = self.condition_image(case, condition, release)
                    return self.measure_image(image, arm, case, condition, weights, clean_z=z, smoke=smoke)

                outcome = self.checkpoint(f"{case.prefix}/{arm}/{condition}", identity,
                                          lambda: self.observe(measure_condition),
                                          evidence=evidence)
                if condition == "clean" and not outcome.get("failure"):
                    require(outcome["image_sha256"] == digest, "Clean image and release digests disagree")
                arm_rows[condition] = outcome

            for stratum in IMPRINT_STRATA if imprint_conditions else ():
                def run_imprint():
                    cover = sibling[0] if stratum == "sibling_imprint" else self.rgb(case.cover)
                    options = {"inner_ckpt": imprint_inner_ckpt} if phase == CONFIRM_IMPRINT else {}
                    images = self.runtime.imprint(release, cover, final_step, **options)
                    return {str(step): self.measure_image(images[step], arm, case, f"{stratum}_{step}", weights,
                                                          smoke=smoke) for step in selected}

                outcome = self.checkpoint(f"{case.prefix}/{arm}/{stratum}", {**identity,
                                          "selected_updates": list(selected)}, lambda: self.observe(run_imprint),
                                          evidence=evidence,
                                          imprint_inner_ckpt=imprint_inner_ckpt if phase == CONFIRM_IMPRINT else None)
                if outcome.get("failure"):
                    outcome = {str(step): dict(outcome) for step in selected}
                require(set(outcome) == set(map(str, selected)), "Missing or unexpected Imprint update")
                arm_rows.update({f"{stratum}_{step}": value for step, value in outcome.items()})
            for cond, outcome in arm_rows.items():
                if not outcome.get("failure"):
                    require_sha(outcome["image_sha256"], f"{arm}/{cond} image")
                if smoke:
                    if not outcome.get("failure"):
                        require(outcome["finite"] is True and outcome["inversion_steps"] == 50 and
                                (outcome["width"], outcome["height"]) == SIZE, "Incomplete smoke observation")
                else:
                    outcome.update(decision(arm, outcome["stats"], calibration))
                    outcome["decoded_assigned_index"] = (outcome["stats"] or {}).get("index_hat") == case.uid
            require(arm_rows.keys() == set(core_conditions + imprint_conditions), "Incomplete paired condition matrix")
            outcomes[arm] = arm_rows
        result = {"uid": case.uid, "cover_uid": case.cover["uid"],
                  "reprompt_uid": case.reprompt["uid"] if case.reprompt else None,
                  "key_sha256": self.key_digests[case.key_name], "outcomes": outcomes}
        if evidence is not None:
            summary = {"row_sha256": config_sha256(result), "checkpoint_data_sha256": evidence}
            recorded = self.store.record(f"{case.prefix}/summary", self.identity(case), lambda: summary,
                                         allow_compute=self.allow_compute)
            require(recorded == summary, f"Confirmation summary differs from checkpoints for {case.prefix}")
        return result

    def condition_image(self, case, condition, release):
        seed = seed_for(condition, case.uid)
        if condition in DISTORTIONS:
            return distort(release, condition, seed)
        if condition == "regen06":
            return self.runtime.regen(release, seed)
        raise ValueError(f"Invalid image condition: {condition}")

    def confirm(self, block, calibration, calibration_sha, *, phase=None, per_block=BLOCK_SIZE,
                imprint_inner_ckpt="on"):
        require(type(block) is int and 0 <= block < BLOCKS, "Invalid confirmation block")
        require(phase in (None, CONFIRM_CORE, CONFIRM_IMPRINT), "Invalid confirmation phase")
        if phase == CONFIRM_IMPRINT:
            validate_per_block(per_block)
        else:
            require(per_block == BLOCK_SIZE, "Core confirmation requires eight samples per block")
        start = block * BLOCK_SIZE
        queue = list(zip(*(self.cohorts[name][start:start + per_block]
                           for name in ("confirm32", "cross_covers32", "reprompt32")), strict=True))
        require(len(queue) == per_block, "Incomplete frozen confirmation queue")
        return [self.execute_case(Case(f"block_{block}", row, cover, target), calibration, calibration_sha,
                                  phase=phase, imprint_inner_ckpt=imprint_inner_ckpt)
                for row, cover, target in queue]

    def smoke(self):
        return [self.execute_case(Case("smoke2", row, cover), smoke=True)
                for row, cover in zip(self.cohorts["smoke2"], self.cohorts["smoke_covers2"])]

    def null(self, calibration, calibration_sha, *, allow_incomplete=False, shard=None):
        names = tuple(f"block_{block}" for block in range(BLOCKS))
        result = []
        for row in self.rows("null200", shard):
            uid = row["uid"]
            name = f"null200/{uid}"
            if allow_incomplete and not self.store.path(name).exists():
                continue

            def compute():
                image = self.rgb(row)
                z = self.runtime.invert(image)
                features = self.purified_features(image, uid, "null")
                return {"trials": {key: {arm: self.score(arm, z, key, features, calibration["weights"])
                                         for arm in ARMS} for key in names},
                        "pc_drift": {arm: features(arm)[1] for arm in DRIFTS}}

            observed = self.checkpoint(name, {"row": row, "calibration_sha256": calibration_sha,
                                       "keys": {name: self.key_digests[name] for name in names}},
                                       lambda: self.observe(compute))
            if observed.get("failure"):
                result.append({"uid": uid, "failure": observed["failure"], "pc_drift": None,
                               "trials": {key: {arm: decision(arm, None, calibration) for arm in ARMS}
                                          for key in names}})
                continue
            trials = observed["trials"]
            require(trials.keys() == set(names) and all(t.keys() == set(ARMS) for t in trials.values()),
                    "Incomplete null key-by-arm trials")
            for arm in DRIFTS:
                validate_drift(arm, observed["pc_drift"][arm])
            result.append({"uid": uid, "pc_drift": observed["pc_drift"],
                           "trials": {key: {arm: {**r, **decision(arm, r, calibration)}
                           for arm, r in outcomes.items()} for key, outcomes in trials.items()}})
        return result


def validate_imprint_metrics(metrics, mode):
    steps = IMPRINT_UPDATES[-1]
    stages = [item for item in metrics["stages"] if item["stage"] == f"imprint{steps}"]
    require(len(stages) == 1, "Missing or repeated Imprint timing")
    stage = stages[0]
    require(stage["inner_checkpointing"] == mode and type(stage["adam_updates"]) is int
            and stage["adam_updates"] == steps, "Imprint timing configuration mismatch")
    seconds, setup, adam, allocated, reserved = (stage[key] for key in
        ("seconds", "setup_seconds", "adam_mean_seconds", "allocated_mib", "reserved_mib"))
    require(all(finite(x) and x >= 0 for x in (seconds, setup, adam, allocated, reserved)) and
            setup + adam * steps <= seconds + 1e-9 and allocated <= reserved and seconds <= metrics["seconds"],
            "Invalid Imprint timing or CUDA memory")


def summarize_confirmation(blocks, expected_pairs, key_digests, *, phase=None, per_block=BLOCK_SIZE):
    require(phase in (None, CONFIRM_CORE, CONFIRM_IMPRINT), "Invalid confirmation phase")
    conditions = {None: CONDITIONS, CONFIRM_CORE: CORE_CONDITIONS, CONFIRM_IMPRINT: IMPRINT_CONDITIONS}[phase]
    if phase == CONFIRM_IMPRINT:
        validate_per_block(per_block)
    else:
        require(per_block == BLOCK_SIZE, "Core confirmation requires eight samples per block")
    require(len(blocks) == len(expected_pairs) == BLOCKS, "Expected four independent confirmation blocks")
    require(len({key_digests[f"block_{block}"] for block in range(BLOCKS)}) == BLOCKS, "Repeated confirmation key")
    for block, rows, expected in zip(range(BLOCKS), blocks, expected_pairs):
        require(expected["block"] == block and len(expected["pairs"]) == BLOCK_SIZE and len(rows) == per_block,
                "Incomplete confirmation block")
        for row, identity in zip(rows, expected["pairs"][:per_block]):
            require(all(type(row[k]) is int and row[k] == v for k, v in identity.items())
                    and row["key_sha256"] == key_digests[f"block_{block}"] and row["outcomes"].keys() == set(ARMS),
                    f"Unpaired result in block {block}")
            for arm in ARMS:
                group = row["outcomes"][arm]
                require(group.keys() == set(conditions), f"Incomplete {arm} condition matrix")
                for outcome in group.values():
                    flags = (outcome["pre_pc_accept"], outcome["pc_flag"], outcome["accepted"])
                    require(all(type(flag) is bool for flag in flags) and flags[-1] == (flags[0] and not flags[1]),
                            "Invalid paired verdict")
                    verdict = outcome["verdict"]
                    require((verdict in VERDICTS and not outcome.get("failure")) or
                            (verdict is None and outcome.get("failure")), "Missing verdict or failure")
                    require(flags[-1] == (verdict == "Watermarked"), "Watermarked count differs from acceptance")
    flattened = [row for rows in blocks for row in rows]
    summary = {}
    for condition in conditions:
        arm_rows = {arm: [r["outcomes"][arm][condition] for r in flattened] for arm in ARMS}
        rates = {arm: verdict_counts(rows) for arm, rows in arm_rows.items()}
        for arm, rows in arm_rows.items():
            rates[arm]["by_block"] = [verdict_counts(rows[i:i + per_block])
                                      for i in range(0, len(rows), per_block)]
            if condition in BENIGN_CONDITIONS:
                rates[arm]["benign_ffr"] = {"forged": rates[arm]["verdicts"]["Forged"], "n": len(rows),
                                            "rate": rates[arm]["verdicts"]["Forged"] / len(rows)}
        reference = {arm: reference_observations(arm, flattened, condition) for arm in REF_FIELD}
        comparisons = {}
        for left, right in combinations(ARMS, 2):
            a, b = (np.array([int(r["accepted"]) for r in arm_rows[arm]]) for arm in (left, right))
            comparisons[f"{left}_minus_{right}"] = paired_block_diff(a, b, per_block=per_block)
        summary[condition] = {"rates": rates, "paired": comparisons, "reference_field": reference}
    return summary


def paired_block_diff(left, right, *, per_block=BLOCK_SIZE):
    deltas = (left - right).reshape(BLOCKS, per_block).mean(axis=1)
    config = np.random.default_rng(20261209).integers(BLOCKS, size=(10000, BLOCKS))
    low, high = np.quantile(deltas[config].mean(axis=1), (.025, .975))
    positive, negative = int(sum(deltas > 0)), int(sum(deltas < 0))
    p = binomtest(positive, positive + negative).pvalue if positive + negative else 1.0
    left_only = int(sum((left == 1) & (right == 0)))
    right_only = int(sum((left == 0) & (right == 1)))
    discordant = left_only + right_only
    sample_p = binomtest(left_only, discordant).pvalue if discordant else 1.0
    return {"n": len(left), "difference": float(deltas.mean()), "ci95_low": float(low), "ci95_high": float(high),
            "by_block": deltas.tolist(), "exact_block_sign_p": float(p),
            "block_sign_min_two_sided_p": .125, "exact_mcnemar_p": float(sample_p),
            "left_only": left_only, "right_only": right_only}


def verdict_counts(rows):
    return {"n": len(rows), "verdicts": {v: sum(r["verdict"] == v for r in rows) for v in VERDICTS},
            "pre_pc_verdicts": {v: sum(r["pre_pc_verdict"] == v for r in rows) for v in VERDICTS},
            "failed": sum(r["verdict"] is None for r in rows),
            "nonfinite": sum(r.get("failure", {}).get("kind") == "nonfinite" for r in rows),
            **{key: sum(r[key] for r in rows) for key in
               ("pre_pc_accept", "pc_flag", "accepted", "decoded_assigned_index", "reference_veto")}}


def reference_observations(arm, cases, condition):
    field = REF_FIELD[arm]
    rows = []
    for case in cases:
        outcome = case["outcomes"][arm][condition]
        stats = outcome.get("stats") or {}
        rows.append({"uid": case["uid"], "Z1_all": stats.get("Z1_all"), "Z1_shell": stats.get("Z1_shell"),
                     "index_hat": stats.get("index_hat"), "failure": outcome.get("failure"),
                     "blocked": outcome["reference_veto"] if stats.get(field) is not None else None})
    eligible = sum(row["blocked"] is not None for row in rows)
    blocked = sum(row["blocked"] is True for row in rows)
    return {"field": field, "n": len(rows), "n_defined": eligible, "blocked": blocked,
            "observed_block_rate": blocked / eligible if eligible else None, "rows": rows}


def summarize_null(rows, expected_rows):
    require(len(rows) == 200 and len(expected_rows) == 200 and
            [r["uid"] for r in rows] == [r["uid"] for r in expected_rows], "Invalid independent Null-200 custody")

    def rate(observed):
        n = len(observed)
        k = sum(observed)
        return {"false_positives": k, "n_images": n, "fpr": k / n,
                "one_sided_cp95_upper": float(beta.ppf(.95, k + 1, n - k)) if k < n else 1.0}

    keys = tuple(f"block_{block}" for block in range(BLOCKS))
    report = {}
    for arm in ARMS:
        per_key = {}
        for key in keys:
            trials = [r["trials"][key][arm] for r in rows]
            per_key[key] = {**rate([trial["accepted"] for trial in trials]),
                            "verdicts": {v: sum(trial["verdict"] == v for trial in trials) for v in VERDICTS},
                            "failed": sum(trial["verdict"] is None for trial in trials)}
        report[arm] = {"per_key": per_key,
                       "any_key": rate([any(r["trials"][key][arm]["accepted"] for key in keys) for r in rows])}
    report["accounting"] = {"n": len(rows), "failed": sum(bool(r.get("failure")) for r in rows),
                            "nonfinite": sum(r.get("failure", {}).get("kind") == "nonfinite" for r in rows),
                            "failures": [{"uid": r["uid"], **r["failure"]} for r in rows if r.get("failure")]}
    drift_rows = [r for r in rows if r.get("pc_drift") is not None]
    report["natural_photo_pc_drift"] = {
        arm: {"n": len(rows), "n_defined": len(drift_rows),
              "q99": {field: float(np.quantile([r["pc_drift"][arm][field] for r in drift_rows], .99))
                      if drift_rows else None for field in DRIFTS[arm]},
              "rows": [{"uid": r["uid"], **r["pc_drift"][arm]} for r in drift_rows]}
        for arm in DRIFTS}
    return report
