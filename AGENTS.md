# Operating Rules

Run checks after edits:

```bash
python -m tools.repo_policy.check --strict-docs
python -m unittest discover -s tests
python -m unittest discover -s experiments/gateC_confirm_20261203/tests
```

- Never run model inference or download weights locally.
- Do not touch unrelated directories under `/data0/liyanlei/` or kill other users' GPU processes.
- Use published baselines only; do not create custom attacks.
