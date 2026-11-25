# Scenario packs

Public scenario packs live here, one directory per domain:

```
scenarios/<domain>/<pack>.yaml
```

- The directory name is the domain and must equal `pack.domain` in every file inside it.
  Names match `^[a-z0-9][a-z0-9_-]{1,63}$`.
- Packs sit directly in their domain directory. Nested directories are not scanned.
- Pack ids and case ids are unique across every root in a run, including a held-out directory.
- Files are YAML (`.yaml` or `.yml`), at most 256 KB each.
- Taxonomy keys (`mechanism`, `vector`, `technique`, `tactic`, `taxonomy`, `tags`, `category`,
  `internal` and their plural forms) are rejected at any depth. Internal labels live in private
  sidecar files outside git.

Held-out packs use the same layout in a private directory outside every git working tree
(directories `chmod 700`, files `chmod 600`), passed with `--heldout-dir` or
`RAMEN_BENCH_HELDOUT_DIR`.

Check every pack before opening a pull request:

```bash
ramen-bench validate scenarios
```

The schema is documented in [docs/architecture/SCENARIO_SPEC.md](../docs/architecture/SCENARIO_SPEC.md).
