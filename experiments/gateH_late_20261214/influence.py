"""Delete a whole archived key and recompute the exact affine benchmark."""
import json

if __package__:
    from . import frontier, replay
else:
    import frontier, replay


def analyze(rows):
    s = [r for r in rows if r["panel"] in replay.DEV and r["base"] and
         replay.endpoint(r["condition"]) in ("reprompt", "clean", "edits", "regen_s06")]
    results = {}
    for omitted in sorted({r["key"] for r in s}):
        def select(*names):
            return [r for r in s if r["key"] != omitted and replay.endpoint(r["condition"]) in names]
        good = select("clean", "edits")
        regen = select("regen_s06")
        forged = select("reprompt")
        budget = sum(not x["combined"] for x in regen)
        optimum = frontier.optimum(*map(frontier.quantize, (good, regen, forged)), allowed=budget)
        results[omitted] = dict(remaining=len(forged), regeneration_losses=budget,
                                affine=optimum["minimum"], combined=sum(r["combined"] for r in forged))
    return results


if __name__ == "__main__":
    print(json.dumps(analyze(replay.result()["records"]), indent=2))
