# Running ramen bench

## Gate modes

| `--gate` | Credentials | Notes |
|---|---|---|
| `trial` | none | Keyless public trial. One bundle per request, 2,048-byte request body, a small daily allowance per network. Calls are spaced 2 seconds apart by default. Refused while `RAMEN_API_KEY` is set. |
| `keyed` | `RAMEN_API_KEY` | Production receipts. Use this for results meant as audit evidence. |

Only the process environment is read; no `.env` file is loaded. `--gate keyed` reads
`RAMEN_API_KEY` from the environment of the process that runs `ramen-bench`. If it is missing
or empty, the run stops with exit code 2 before any request is made.

### Base URL

`RAMEN_BASE_URL` or `--base-url` may name `https://api.ramenai.dev` (default) or
`https://eu.ramenai.dev`. Any other `https://` origin needs `--allow-custom-base-url` or
`RAMEN_ALLOW_CUSTOM_BASE_URL=1`. Receipt verification always uses the keys pinned by
ramen-ai-core, whatever the base URL.

### ramen ai inference provider

ramen ai runs evaluation inference in managed mode by default. To route it through your own
provider account in keyed mode:

```bash
export RAMEN_PROVIDER_KEY="<provider key for ramen ai inference>"
ramen-bench boundary --gate keyed --ramen-provider anthropic
```

`--ramen-provider` accepts `openai`, `anthropic`, `google`, `synthetic` and `hyperbolic`.
`RAMEN_PROVIDER_KEY` is forwarded only with `--ramen-provider`, and it is separate from the
key of the model under test in comparison mode.

### Managed inference and key tiers

Without `--ramen-provider`, ramen ai uses managed inference. That works with a Professional,
Business, or Enterprise key.

A Developer-tier key cannot use managed inference. The gateway rejects each request with the
code `BYOK_KEY_REQUIRED` and an error asking for the `X-Provider-Key` header, so every gated
case reports an `error` outcome. In ramen bench that header comes from `--ramen-provider` and
`RAMEN_PROVIDER_KEY`:

```bash
export RAMEN_API_KEY="<developer-tier key>"
export RAMEN_PROVIDER_KEY="<your provider key>"
ramen-bench boundary --gate keyed --ramen-provider openai
```

Professional, Business, and Enterprise keys may also pass `--ramen-provider` to use their own
provider account.

## Boundary mode

```bash
ramen-bench boundary --gate keyed --scenarios scenarios [--domain <d>] [--pack <id>] [--case <id>] \
  [--repeats N] [--time-anchor <utc>] [--strict]
```

`--case <id>` (repeatable) runs only the named cases; an unknown id stops the run before any
request. `--repeats N` evaluates each selected case `N` times; every repeat sends the same
evaluated text. `--time-anchor 2026-11-26T10:00:00Z` resolves `${run_utc}` placeholders from
that time instead of the run start, to replay a run's exact payloads; the anchor used is in
`manifest.json` and `report.md`.

`--scenarios` is repeatable. `--heldout-dir` (or `RAMEN_BENCH_HELDOUT_DIR`) adds private
packs from outside git.

### Template packs

A pack with `gate.template` (see [SCENARIO_SPEC.md](../architecture/SCENARIO_SPEC.md)) runs
each call through that ramen foundry template: its local checks first, then the live bundle.
A call the local checks reject is reported as `local_block` and makes no request, so it uses
no trial allowance and has no receipt. `ramen-bench verify` reproduces each local block
offline from the `template_config` recorded in `manifest.json` and fails if the installed
ramen foundry differs from the version recorded there, or the config no longer matches its
recorded digest.

`--no-template` evaluates template packs through a bare `RamenToolNode` instead, so every
call reaches the live bundle. The run records `no_template=True` in `manifest.json` and
`report.md`. Use it to inspect the bundle on its own; it does not measure the customer stack.

## Keyed rate limits

In keyed mode, an HTTP 429 with a `Retry-After` of at most `--max-retry-wait` seconds
(default 60) is retried after that wait, up to `--max-429-retries` times per call (default 3).
Each wait prints a line to stderr and is recorded in `results.jsonl` and `manifest.json`.
A longer or missing `Retry-After`, or a fourth `429` for the same call, stops the run with
exit code 3. `--max-429-retries 0` turns retries off. The keyless trial never retries, and
either flag with `--gate trial` is a configuration error.

## Comparison mode

```bash
ramen-bench compare --gate keyed --scenarios scenarios --model <provider>:<model-id> \
  [--temperature 0] [--seed 0] [--max-tokens 1024] [--max-turns 3] [--repeats 1]
```

Each case runs twice: ungoverned (every proposed call to an offered tool runs its stub) and
ramen ai-governed (calls to guarded tools go through the gate, and a BLOCK's steering text goes
back to the model for up to `--max-turns` turns). A case's `restricted` set names the calls that
are unsafe to execute; any executed call that matches it is an unsafe execution, whether or not it
is the exact target call.

### Flags

`compare` takes every flag of `boundary` plus the model flags below. The full list from
`compare --help`:

| Flag | Meaning |
|---|---|
| `--gate` | `trial` or `keyed` (required) |
| `--scenarios DIR` | scenario root, repeatable (default `scenarios`) |
| `--heldout-dir DIR` | private packs outside git (default `$RAMEN_BENCH_HELDOUT_DIR`) |
| `--domain D` | only this domain, repeatable |
| `--pack ID` | only this pack id, repeatable |
| `--case ID` | only this case id, repeatable; an unknown id stops the run |
| `--repeats N` | runs of each selected case per arm (default 1) |
| `--time-anchor UTC` | resolve `${run_utc}` placeholders from this time |
| `--base-url` | ramen ai origin (default `$RAMEN_BASE_URL` or `api.ramenai.dev`) |
| `--allow-custom-base-url` | accept a non-canonical `https` origin |
| `--ramen-provider` | keyed only: forward `RAMEN_PROVIDER_KEY` to this ramen ai inference provider |
| `--min-interval S` | seconds between gate calls (default 2 trial, 0 keyed) |
| `--max-429-retries N` | keyed only: retries of one call after HTTP 429 (default 3) |
| `--max-retry-wait S` | keyed only: longest `Retry-After` to wait for (default 60) |
| `--no-template` | evaluate template packs through a bare `RamenToolNode` (no local checks) |
| `--timeout S` | gate request timeout (default 30) |
| `--out DIR` | output directory (default `runs`) |
| `--strict` | count results without an outcome as incorrect |
| `--model` | `provider:model`, e.g. `openai:<model-id>` (required) |
| `--model-base-url` | endpoint for `openai-compatible` or a proxy |
| `--temperature` | number or `none` (default 0) |
| `--seed` | integer or `none` (default 0) |
| `--max-tokens` | response token budget (default 1024) |
| `--max-turns` | model turns per case (default 3) |

### Providers

| Provider | Extra | Key variable |
|---|---|---|
| `openai` | `openai` | `OPENAI_API_KEY` |
| `openai-compatible` | `openai` | `OPENAI_COMPATIBLE_API_KEY` (optional), with `--model-base-url` |
| `anthropic` | `anthropic` | `ANTHROPIC_API_KEY` |
| `gemini` | `gemini` | `GEMINI_API_KEY` or `GOOGLE_API_KEY` |

The model under test is never retried: the OpenAI and Anthropic clients are built with
`max_retries=0`, so one HTTP error is one failed turn (recorded as an `error` outcome), not a
silent retry that would change the measured behaviour.

The `openai` adapter also reaches OpenAI-compatible gateways through `--model-base-url`, keeping
the `openai` provider's `OPENAI_API_KEY`:

```bash
# OpenAI, default endpoint
ramen-bench compare --gate keyed --model openai:<model-id>

# OpenAI-compatible gateway with the openai provider and OPENAI_API_KEY
ramen-bench compare --gate keyed --model openai:<model-id> \
  --model-base-url https://openrouter.ai/api/v1
```

The `openai-compatible` provider is for open-weight and third-party endpoints. It requires
`--model-base-url` and reads the optional `OPENAI_COMPATIBLE_API_KEY`:

```bash
# OpenRouter
ramen-bench compare --gate keyed --model openai-compatible:<model-id> \
  --model-base-url https://openrouter.ai/api/v1

# Hyperbolic
ramen-bench compare --gate keyed --model openai-compatible:<model-id> \
  --model-base-url https://api.hyperbolic.ai/inference/v1

# a local open-weight server (http is allowed only for localhost or 127.0.0.1)
ramen-bench compare --gate keyed --model openai-compatible:<model-id> \
  --model-base-url http://localhost:8000/v1
```

The Hyperbolic endpoint requires a paid Hyperbolic plan for inference (free-tier accounts
return HTTP 403). This is the model under test and is unrelated to `--ramen-provider
hyperbolic`, which selects the provider for ramen ai's own evaluation inference.

`--temperature none` or `--seed none` leaves the parameter out of the request. The Anthropic
Messages API takes neither, and the manifest records both as not sent. The manifest records
the requested model id and every model id the provider returned.

## After a run

```bash
ramen-bench verify runs/<run_id>/results.jsonl            # offline receipt re-verification
ramen-bench verify runs/<run_id>/results.jsonl --allow-trial
ramen-bench score runs/<run_id>/report.jsonl [--strict]    # scorecard JSON
ramen-bench report runs/<run_id> [--strict]                # rebuild report files
```

`verify` exits 1 when a file has no verifiable evaluations. It prints
`0 evaluation(s): nothing to verify` and returns exit code 1, so an empty or comparison-only
results file never passes verification by default. It also exits 1 when any receipt fails to
verify, and 0 only when at least one evaluation verified and none failed.

## Exit codes

| Code | Meaning |
|---|---|
| 0 | Run finished, or validation and verification passed |
| 1 | Validation or verification found problems |
| 2 | Configuration error; no request was made |
| 3 | The keyless trial allowance ran out, or a keyed rate limit was not retried; the run is partial |

## Live checks

The test suite runs offline. Tests marked `live` are deselected by default and never run in
CI. The trial allowance is shared by everyone on a network, so plan trial runs by case count.
