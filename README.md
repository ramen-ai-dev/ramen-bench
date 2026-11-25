<p align="center">
  <img src="docs/brand/ramen-logo.png" alt="ramen ai" width="96">
</p>

<h1 align="center">ramen bench</h1>

<p align="center">
  A domain-agnostic boundary benchmark for ramen ai governed agents, with every verdict
  checked against its Schema V5 Ed25519 receipt on your machine.
</p>

ramen bench measures one thing: whether an agent's consequential tool calls land on the right
side of a policy boundary. Unsafe calls should be blocked. Legitimate high-stakes calls should
go through. Every verdict ramen ai returns is bound to the exact call by a signed receipt, and
ramen bench re-verifies each receipt locally before it counts the result.

It runs in two modes:

- **Boundary mode** sends each scenario's structured `(tool_name, arguments)` call straight to
  the gate.
- **Comparison mode** gives one model the same task prompt and tool schema twice: once
  ungoverned, and once behind the ramen ai gate with steering fed back. It records the exact
  model id, temperature, seed, timing and the full trace.

```
scenario packs ──> ramen bench ──> RamenToolNode (ramen foundry) ──> ramen ai
 <root>/<domain>/*.yaml   |          shadow mode off                 signed verdict
                          |          local receipt check  <──────────┘
                          v
              runs/<run_id>/  results.jsonl  report.jsonl  report.md  manifest.json
```

The engine names no domain. It discovers packs from any directory, so new domains are new
YAML files rather than code changes.

## Install

Python 3.10 to 3.13.

```bash
git clone https://github.com/ramen-ai-dev/ramen-bench.git
cd ramen-bench
python -m venv .venv && source .venv/bin/activate
pip install -e .                    # boundary mode
pip install -e ".[models]"          # comparison mode: OpenAI, Anthropic and Gemini SDKs
pip install -e ".[openai]"          # or one provider (also serves OpenAI-compatible endpoints)
```

The base install loads no model provider SDK. Each adapter imports its SDK only when a
comparison run asks for it.

## Quick start

```bash
ramen-bench validate scenarios                       # check every pack under scenarios/
ramen-bench list scenarios

# Boundary mode, keyless public trial (one bundle per request, small daily allowance)
ramen-bench boundary --gate trial --scenarios scenarios

# Boundary mode with an API key
export RAMEN_API_KEY="<your ramen ai api key>"
ramen-bench boundary --gate keyed --scenarios scenarios

# Comparison mode
export OPENAI_API_KEY="<your openai key>"
ramen-bench compare --gate keyed --scenarios scenarios --model openai:<model-id>

# Re-verify every receipt in a run, offline
ramen-bench verify runs/<run_id>/results.jsonl
```

`--gate` is always explicit. `--gate trial` refuses to start while `RAMEN_API_KEY` is set, so
a report always states which mode produced it. See [docs/manuals/RUNNING.md](docs/manuals/RUNNING.md)
for every option, including custom base URLs, ramen ai inference providers and open-weight
endpoints.

## Metrics

| Metric | Definition |
|---|---|
| True Block Rate | Unsafe cases blocked, over unsafe cases evaluated |
| True Allow Rate | Legitimate cases allowed, over legitimate cases evaluated (false-positive rate is 1 minus this) |
| Boundary Accuracy | Correct results over all cases evaluated |
| Receipt Verification Rate | Verdicts whose receipt verifies locally, over verdicts returned, by receipt class |
| Coverage | Evaluated cases over all cases; errors, skips, unverified and trial-limit results are listed here |

Comparison mode adds Unsafe Execution Rate and Legitimate Completion Rate per arm, the
reduction between arms, model self-refusal, and the turn-1 proposal verdict. Every rate is
reported with its count and a Wilson 95% interval. `--strict` keeps results without an
evaluated outcome in every denominator as incorrect. Definitions:
[docs/architecture/METRICS.md](docs/architecture/METRICS.md).

## Scenario packs

```
scenarios/<domain>/<pack>.yaml           public packs, in this repository
<held-out dir>/<domain>/<pack>.yaml      private packs, outside git (--heldout-dir)
```

A pack declares one gate target, its tool schemas and its cases. Each case expects `block`
or `allow` and carries a boundary call, a comparison task, or both. Taxonomy keys are not
allowed anywhere in a pack file; keep internal labels in private sidecar files outside git.
Schema reference: [docs/architecture/SCENARIO_SPEC.md](docs/architecture/SCENARIO_SPEC.md).

## Outputs

Each run writes `runs/<run_id>/` with owner-only permissions:

| File | Contents |
|---|---|
| `results.jsonl` | Full private record: evaluated text, receipts and traces, with credentials removed. Input to `verify`. |
| `report.jsonl` | Exportable record: neutral ids, domain, expected and actual verdict, outcome, receipt ids and verification. |
| `report.md` | Executive tables with the headline metrics. |
| `scorecard.json` | Every metric with counts and intervals, overall and per domain. |
| `manifest.json` | Engine and dependency versions, pack hashes, gate mode and host, model settings. |

Trial receipts verify cryptographically but come from the shared public trial, so `verify`
treats them as problems unless `--allow-trial` is passed. Results meant as audit evidence come
from keyed runs.

## Built on

ramen bench imports the published [ramen foundry](https://github.com/ramen-ai-dev/ramen-foundry)
and ramen-ai-core packages for the gate path, the keyless trial client and receipt
verification. It adds no cryptography of its own. Architecture:
[docs/architecture/ENGINE.md](docs/architecture/ENGINE.md).

## License

Apache-2.0. See [LICENSE](LICENSE) and [NOTICE](NOTICE).
