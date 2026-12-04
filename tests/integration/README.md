# Integration suites

`test_final_demo.py` (29 checks) and `test_application_improvements.py` run the whole pipeline on the recorded clips with the trained models. They need `models/candidates/` and the own Camera 1 clips (set `CRICKET_REC`), which are not in this repository. Last full run on the target laptop: 29 / 29 and 11 / 11 passed (24–25 Nov 2026).

Run: `python -B tests/integration/test_final_demo.py` from the repository root.
