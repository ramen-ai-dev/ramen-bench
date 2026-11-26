# Contributing to ramen bench

ramen bench is a domain-agnostic engine plus scenario packs. This file covers the rules every
pull request follows.

Authoring a new domain of packs: see [docs/AUTHORING_GUIDE.md](docs/AUTHORING_GUIDE.md).

## Ground rules

1. **The engine names no domain.** Code under `src/ramen_bench/` never hardcodes a domain,
   pack id or bundle list. A new domain is a new directory of YAML packs under `scenarios/`.
2. **Build on ramen foundry and ramen-ai-core; never copy them.** Import `RamenToolNode`,
   `TrialComplianceClient`, `RamenClient`, `signed_verdict_problem` and `is_trial_receipt_id`.
   CI fails on any re-definition of these symbols.
3. **No taxonomy in pack files.** Mechanism, vector, technique and similar labels stay in
   private sidecar files outside git. The loader and CI reject them.
4. **No private data.** Held-out packs, calibration datasets and planning documents stay
   outside this repository. CI rejects file names that look like them.
5. **Exports stay neutral.** `report.jsonl` and `report.md` carry ids, domains, expected and
   actual verdicts and headline metrics. Payloads, prompts and steering text stay in the
   private `results.jsonl`.
6. **Brand names in prose** are lowercase: ramen ai, ramen foundry, ramen bench. The hyphenated
   forms appear only in package names, the repository slug and URLs.

## Development setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[models,dev]"
python -m pytest -q
ruff check . && ruff format --check . && mypy src
python .github/scripts/check_hygiene.py
python .github/scripts/check_file_sizes.py
ramen-bench validate scenarios tests/fixtures/scenarios
```

CI runs on Python 3.10 and 3.13. Run 3.11 and 3.12 locally before changing anything
version-sensitive.

## Tests

- Tests run offline. `tests/conftest.py` refuses every socket connection and clears ramen ai
  and provider credentials from the environment.
- `tests/fakes.py` provides a fake ramen ai server that signs real Schema V5 receipts with a
  generated key. Use the real `RamenClient` and `TrialComplianceClient` with
  `FakeRamenServer.transport`, and pass `TEST_PUBLIC_KEYS` to the code under test.
- Provider adapters are tested through their SDKs' mock transports.
- Fixtures under `tests/fixtures/` are synthetic and minimal.
- Do not weaken, skip or delete an assertion to make a run pass.

## Commits

Conventional Commits. Messages describe behaviour in neutral terms.
