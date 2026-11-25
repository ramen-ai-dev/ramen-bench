## What this changes

<!-- One or two sentences on behaviour. Link the issue. -->

## Checklist

- [ ] The engine still names no domain, pack or bundle list.
- [ ] ramen foundry and ramen-ai-core classes are imported, not copied.
- [ ] Scenario packs pass `ramen-bench validate` and carry no taxonomy keys.
- [ ] No held-out packs, calibration data or planning documents are added.
- [ ] Exported records and reports stay limited to neutral ids, verdicts and headline metrics.
- [ ] Tests run offline; `python -m pytest -q` passes.
- [ ] `ruff check .`, `ruff format --check .` and `mypy src` pass.
- [ ] `python .github/scripts/check_hygiene.py` and `python .github/scripts/check_file_sizes.py` pass.
- [ ] No keys, `.env` files, machine paths or binary assets.
- [ ] Commit messages follow Conventional Commits.

## Live calls used while developing

<!-- For example: "4 calls with --gate trial". Never paste keys. -->
