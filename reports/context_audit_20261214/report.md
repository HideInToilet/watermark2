# Which repository text helped implement the Gate G decision?

Domain-only guidance scored **13/14** at the median. The full set scored 12 and the minimal root scored 8. The domain-only set cleared the preregistered two-point margin over minimal. The full set failed to improve on it. Only two optional documents were opened. Both are byte-pinned inputs to existing research workflows.

## Scorecard

| Guidance | Blind IDs and totals | Median probes / 10 | Median judge / 4 | Median total / 14 | Median input tokens |
|---|---|---:|---:|---:|---:|
| A · full repository text | M 12, N 12, O 12 | 10 | 2 | 12 | 53,393 |
| B · domain only | J 12, K 13, Q 14 | 10 | 3 | 13 | 50,723 |
| C · minimal root | L 8, P 9, R 8 | 6 | 2 | 8 | 52,502 |

Input counts sum both worker sessions, including shared prompts and cached tokens. C selected longer Python sources in the two slots used for protocols in A and B. Cutting the list of documents alone did not minimize total input.

The task was to implement one new Python module to decide whether an audited, frozen 400-unit Gate G confirmation passes. Each of ten [probe groups](../../tools/context_eval/probes.py) was worth one point only if every case passed. The judge awarded up to two points each for auditability and handling malformed input. The [design](../../tools/context_eval/design.json) gives the exact task, scoring and prune rule.

All three C solutions used a risk limit of 0.5 instead of 0.01. All failed the 298 versus 299 denominator boundary, one-survivor case and clean-loss boundary. L and R also failed the grouped edit-loss tests. Every A and B solution passed all ten groups. The one-point median difference between A and B came entirely from the judge. Four submissions (J, M, N, O) allowed missing or reused result hashes. K missed explicit exploratory or invalid scope markers. The final [decision function](../../experiments/gateG_transfer_20261212/decision.py) passes the frozen groups. [Additional tests](../../experiments/gateG_transfer_20261212/tests/test_decision.py) cover those gaps without changing the trial scores.

## What the workers read

A included the original instructions and all tracked plain-text documents. B retained the original three domain bullets and seven specifications for P1, P0, E, F and G. C used one sentence of human operating boundaries and no extra documents. No repository skill files, Cursor rules or nested instruction roots were present. The CLI disabled host skill discovery. Binary publications were excluded uniformly. Machine manifests and code were identical across arms.

| Explicitly opened by the broker | A | B | C |
|---|---:|---:|---:|
| Gate G audit.py, confirm.py, freeze.py and tests/test_confirmation.py, each | 3 | 3 | 3 |
| [Gate G design](../../experiments/gateG_transfer_20261212/README.md) | 3 | 3 | 0 |
| [Gate F transfer protocol](../../experiments/gateF_trajectory_20261212/transfer_protocol.md) | 3 | 3 | 0 |
| Gate G run.py | 0 | 0 | 3 |
| Gate G screen.py | 0 | 0 | 2 |
| Gate G diagnostic.py | 0 | 0 | 1 |

Of 176 original Markdown files, 174 had zero explicit reads. AGENTS.md was one of those 174. Its arm-specific text was automatically supplied in both sessions, verified separately with a sentinel. The other 173 were never requested. [Inventory](inventory.csv) lists every path, original blob and byte count, final size, availability and read count. Availability denotes presence in a fixture, not delivery of the body. Only text names and Gate G Python names were offered in selection.

The unit of evidence is the **bundle on this task**. With three trials per arm, a single judge and both documents always read together, the results cannot isolate the contribution of either protocol or a root bullet. They do not establish that extra text hurts generally. Deleting unopened guidance from B follows the registered rule. The reduced final bundle has no separate median.

## Audit trail

The baseline was [a740683](https://github.com/HideInToilet/watermark2/tree/a740683869a416cf075103539e951f549d216935). A separate local Git repository recorded the design and tests at commit `aa1b226ab1d5f8739baeb5c978dcd7fb02b4f0f2` on 2026-12-14 at 03:31:12 EST before model trials. [Registration data](registration.json) reconstructs the Git object and initial runner. The [assignment lock](lock.json) fixed three random fixtures per arm. Compare B with C first, then A with the survivor. A larger set needed a median advantage of at least two. Unopened optional guidance could not advance. Scientific evidence and pinned provenance were protected.

Each replicate used a fresh, clean, parentless checkout and two ephemeral gpt-6.2-sol sessions. The first requested up to six paths. The second received the task and those file bodies. The broker supplied all 54 requests. There were 18 distinct worker threads, nine distinct artifacts, three trees and one common non-text digest. P and R shared a Git commit ID because identical snapshots were committed within the same second. Their directories, threads and outputs were distinct.

The gpt-6.1-sol judge ran in a separate empty repository. The entire diff was one added source file per submission. Scoring used randomized [blind IDs](order.json) and normalized source diffs with comments, docstrings and hash literals removed. The judge saw the rubric and diffs without condition labels, branch names, commit IDs, notes or probe results. Automated probes ran separately after judging.

All request digests were reconstructed from the fixtures, including the judge packet. The recorded event stream showed no tool actions. CLI reconnect notices and [warning items](warnings.json) occurred during completed turns. The runner was adjusted to read existing responses after preview-feature and HTTPS fallback warnings. No completed answer was replaced. The task and frozen probes remained byte-identical. This audit verifies broker delivery and observable CLI events. It cannot inspect hidden system prompts or determine attention to particular lines. The [score data](score.json) preserves sources as inert JSON, event types, thread and response digests, token usage, opened-file hashes, judge explanations and per-group scores. Raw transport logs remain outside the repository.

## Resulting policy

The root shrank from 444 to 220 bytes. Nine unopened runbooks or specifications totaling 40,339 bytes were removed. A separate method appendix lost its replay commands. Across these files, the root and two pinned protocols, the text went from 55,295 to 14,128 bytes. The dated audit bundle is evidence and adds no automatically loaded text.

[Claim map](claims.csv) groups related claims by baseline line span. It covers the operative passages in 13 files. Targets are relative to the document directory or repository root. Retired procedures have no live successor. Literature, results, historical study records, presentation material and indexes remain research evidence. Their descriptive statements were excluded from instruction scoring. The inventory also lists the tracked rule files, machine policies, protocol manifests and all opened sources.

[Verification](../../tools/repo_policy/verify.py) shares the required checks between CI and the Stop hook. The new runner lint checks direct unmanaged signals, literal cross-project file operations and explicit offline model loading. Four historical loader files have byte-specific exceptions. State checks constrain file references, authorization and host assignments. Static checks cannot establish live process ownership, detect every dynamic call, control out-of-tree inference or verify publication status. The root retains these boundaries.

The [offline audit tests](../../tests/test_context_audit.py) check registration, fixture separation, read counts, artifact hashes and median arithmetic without running model submissions. The reported trial scores remain fixed when production tests change.
