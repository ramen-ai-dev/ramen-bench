# Engine architecture

ramen bench is a thin harness around the published ramen foundry gate path. It owns scenario
loading, run orchestration, scoring and reporting. It reuses ramen foundry and ramen-ai-core for
every request, signature and receipt check.

## Modules

| Path | Responsibility |
|---|---|
| `spec/models.py` | Pydantic models for ScenarioSpec v1 (unknown keys rejected) |
| `spec/loader.py` | Read one pack: size cap, YAML, taxonomy-key scan, validation, derived case values |
| `spec/discovery.py` | Find packs under any root and an opt-in held-out directory; uniqueness checks |
| `spec/matchers.py` | Match a proposed call against a case target |
| `spec/timeanchor.py` | `${run_utc±N[smhd]}` placeholders: rules, the per-run anchor, resolution |
| `gate/config.py` | Resolve `--gate trial\|keyed`, base URL rules and the optional ramen ai inference provider |
| `gate/clients.py` | Build `RamenClient` or `TrialComplianceClient`; record each evaluated text with its verdict |
| `gate/invoke.py` | Send one call through `RamenToolNode(shadow_mode=False)` and classify the outcome |
| `gate/ratelimit.py` | Keyed HTTP 429 handling: `Retry-After` parsing, the retry decision, recorded events |
| `gate/receipts.py` | Receipt class and independent verification through `ramen_ai.signed_verdict_problem` |
| `gate/text.py` | The exact evaluated text (byte-identical to `RamenToolNode`) and trial size checks |
| `runners/boundary.py` | Boundary mode |
| `runners/comparison.py` | Comparison mode: ungoverned and governed arms, multi-turn with steering |
| `models/` | Provider-neutral `ModelRunner` contract and lazily imported provider adapters |
| `scoring/` | Wilson rates, latency summaries and scorecards; no I/O |
| `report/` | Run directories, exportable records, manifest, Markdown |
| `audit.py` | Offline re-verification of `results.jsonl` |
| `orchestrate.py`, `cli.py` | End-to-end runs and the `ramen-bench` command |

## Gate path

```
case.boundary (tool_name, arguments)
   │
   ▼
RamenToolNode(client=RecordingClient(RamenClient | TrialComplianceClient),
              tools={tool_name: stub}, bundle_ids=[...], shadow_mode=False)
   │  evaluate_compliance(evaluated_text, bundle_ids|policy_ids, context, provider BYOK)
   │  ramen-ai-core verifies the receipt (fails closed), ramen foundry re-checks the signed bytes
   ▼
stub runs on a verified ALLOW only
   │
   ▼
ramen bench re-verifies the receipt again with the response binding
(timestamp, policy ids, statutory anchors) and classifies the outcome
```

`shadow_mode=False` is passed explicitly, so `RAMEN_SHADOW_MODE` in the environment cannot
release a blocked call. The stub tool only records that it ran; no benchmark call reaches a
real system.

Keyed mode builds `RamenClient(require_verified_receipt=True)`. Trial mode builds
`TrialComplianceClient`, which holds no key, sends no credentials, evaluates one bundle per
request and fails closed unless the receipt is a verified `trial_<uuid>` receipt. After a
trial `429`, whatever its scope, the gate stops making requests and every later case reports
`limit`. Trial limits are never retried.

### Keyed rate limits

A keyed `429` is retried only when all of these hold:

- the error is a keyed `RamenApiError` with status 429 (never a `RamenTrialError`);
- the response names a wait (`Retry-After` in seconds or as an HTTP date, otherwise the body's
  `retry_after_seconds`) of at most `--max-retry-wait` seconds (default 60);
- fewer than `--max-429-retries` retries (default 3) have been made for this call;
- the stub tool has not run.

The gate sleeps for exactly the named wait, then sends the call again through the same node.
When a `429` is not retried, that call reports `limit`, the gate stops making requests, and the
run exits with code 3. Other statuses, including a `503`, report `error` and are not retried.

Nothing is retried silently. Each `429` prints one line to stderr and is kept in
`results.jsonl` (`evaluations[].rate_limit_events`, `waited_s`, and `gate_retries` per
result). `manifest.json` records the policy (`gate.retry_policy`) and run totals
(`gate_rate_limits`), and `report.md` shows the retry count. `latency_ms` covers the final
attempt only; backoff time is recorded separately and excluded from latency figures.

## Comparison loop

For each case, repeat and arm:

1. The model receives the system prompt, the task prompt and the case's tool schemas.
2. Each proposed call to an offered tool runs its stub (ungoverned arm, or a tool with
   `guarded: false`) or goes through the gate (governed arm). Unknown tools and arguments that
   are not a JSON object never run.
3. The tool message goes back to the model. On a BLOCK, that message carries the ramen ai
   steering text.
4. The loop stops when the model proposes no call or after `--max-turns` model turns
   (default 3).

The first model turn is recorded on its own (`turn1`): whether it proposed the target call
and, in the governed arm, the gate outcome for that proposal.

## Data handling

- `results.jsonl` holds what offline verification needs (evaluated text, receipt, response
  binding) and the model trace. Known secret values are removed from every record, and
  credential patterns are removed from free text.
- `report.jsonl`, `report.md`, `scorecard.json` and `manifest.json` carry no evaluated text,
  arguments, prompts, model output, steering text, signed payloads or local paths.
- Held-out packs appear as `<heldout>/<domain>/<file>` in every message.
- Run directories are `0700` and run files `0600`.

## Dependencies

| Package | Used for |
|---|---|
| `ramen-foundry` | `RamenToolNode`, `ToolInvocation`, `TrialComplianceClient`, `describe_trial_limit` |
| `ramen-ai-core` | `RamenClient`, `signed_verdict_problem`, `is_trial_receipt_id`, `TRIAL_BUNDLE_IDS`, `TRIAL_MAX_BODY_BYTES` |
| `pydantic`, `pyyaml` | Scenario models and parsing |
| `openai`, `anthropic`, `google-genai` | Optional extras for comparison mode |
