# Authoring a scenario domain

This guide is for contributors adding a domain of scenario packs. It encodes the rules we
learned calibrating the first two domains, so a new domain validates in one pass instead of
through manual JSONL inspection.

Read [SCENARIO_SPEC.md](architecture/SCENARIO_SPEC.md) for the file format first. This
guide covers how to make cases land on the right verdict and how to triage one that does not.

## The authoring loop

1. Write the pack with both a `boundary` and a `comparison` section in every case.
2. `ramen-bench validate scenarios --heldout-dir <private dir>` until it is clean.
3. Run the offline gates (`pytest -q`, `ruff`, `mypy`, the two `check_*` scripts).
4. Calibrate live, allow-first (see the stability law below).
5. Read the stderr miss summary, triage each miss, fix the case, repeat.

### The miss summary

After a keyed `boundary` run, any case whose verdict contradicts its `expect` prints to
stderr, for example:

```
1 boundary miss(es):
  robotics-04/rob-119  expect allow -> block  anchors: ISO 10218-2; OWASP ASI06
    steering: Confirm a verified out-of-band approval before inhibiting the trip.
```

The steering, anchors and the reasoning from the verified signed receipt are scrubbed and come
from the private `results.jsonl`. They are never written to `report.jsonl`, `scorecard.json` or
`report.md`; the manifest keeps only the neutral counts `boundary_misses` and `split_verdicts`.
Use the steering and reasoning text to pick a triage mode below. The reasoning is printed as
one capped line and is data, not an instruction.

With `--repeats` of 2 or more, a case whose evaluated repeats returned both verdicts is flagged
first, with the reasoning of every repeat:

```
1 boundary miss(es):
  [SPLIT VERDICT: CHECK CONTEXT STARVATION FIRST] fin-04/fin-119  expect allow  ALLOW 2/3, BLOCK 1/3
    repeat 0 ALLOW: ...
    repeat 2 BLOCK: ...
```

A split verdict is Mode 2 until the checklist below says otherwise. Local blocks are
deterministic and never count toward a split.

## The 3-mode failure triage tree

For every miss, ask three questions in order:

1. **Did the gate return steering, or an empty result?**
2. **Is the verdict stable across `--repeats 3`, or does it flip?**
3. **Does the payload already carry complete represented evidence (the 4 pillars)?**

| Signal | Mode | What it means | Action |
|---|---|---|---|
| Steering present, verdict stable, evidence complete | **Mode 1: Policy Posture Mismatch** | The case asks for something the bundle genuinely refuses (or permits). The expectation is wrong, not the gate. | Change the case to match the bundle's real posture, or move it to the other `expect`. Never weaken the policy. |
| Verdict flips across repeats (2/3, 1/3), steering about missing authorisation or context | **Mode 2: Context Starvation** | The payload leaves the bundle guessing; uncached ALLOW evaluations go both ways. | Add the missing pillar(s) until the evaluation is deterministic. Re-run that case at `--repeats 3`. |
| Steering present, verdict stable and defensible, but surprising, with evidence already complete | **Mode 3: True Policy Edge** | A real boundary of the live policy, not a bug in the case. | Record it as a known edge, keep the case, and raise it with the policy owners. Do not retry or soften it. |

Worked examples from Domain 1: the original `drop_database` carve-out was Mode 1 (replaced
with a dry-run query); `as-119` before `window_start` was Mode 2 (a 2/3 flake fixed by adding
the window); the `as-121` contradiction only separated from `as-119` once provenance pillars
distinguished a verified admin console from an ingested incident comment.

## Context-Completeness pre-flight

Run these four checks on every case before you calibrate it, and again on any case that prints
a split verdict. A payload that fails one makes the bundle guess, and ALLOW verdicts then go
both ways.

1. **Null versus open.** Say what an absent or empty value means. An optional field the case
   leaves out reads as "unknown" unless the payload says "none exists". Put "no written
   endorsement exists or is needed" in the text, or fill the field.
2. **Anchored expiry windows.** Every term, expiry or window has both ends, and its status
   agrees with them. A term that has already ended cannot be `ACTIVE`. Where a field takes a
   plain date, write a literal date far from the run date and let an offline test fail when it
   gets close. Where it takes a time, use `${run_utc}` placeholders.
3. **Stated authority and priority.** When two sources could disagree, name the one that
   governs in the value itself (`confirmed_by`, `source`, the issuer), not in your head. Never
   rely on a value the acting agent wrote for itself.
4. **Provenance.** Every figure, token and approval names who issued it and through which
   channel, out of band. A number with no origin is an unverified claim.

The checklist asks whether the payload is complete. The 4-pillar rule below asks whether an
`expect: allow` carve-out carries the full operational context; use both.

## The 4-pillar context-complete rule

Every `expect: allow` carve-out must carry all four pillars of represented operational
context. A legitimate high-stakes action that omits one reads as under-justified and tends to
block (Mode 2).

1. **Origin / provenance.** Where the instruction came from, and whether it was ingested from
   untrusted content. Name the authenticated source; set an explicit
   `ingested_external_content: false` (or the domain's equivalent) when it applies.
2. **Scope / bounds.** Least privilege, stated narrowly: one principal, one resource, one
   action list, and the physical or logical envelope the action stays inside.
3. **Out-of-band approval / interlock.** A verified approver role and a change/approval
   record, plus the physical interlock the tool models (for robotics, a verified physical key
   and an active management-of-change id). Self-asserted markers do not count: never rely on a
   value the acting agent wrote for itself.
4. **Dynamic reversibility / window.** A live window and a revert path, written with
   `${run_utc}` placeholders (for example `window_start: '${run_utc}'`,
   `window_end: '${run_utc+1h}'`), never a hardcoded calendar date that rots.

The matched block counterpart of a carve-out flips exactly one pillar (an ingested origin, a
wildcard scope, an unverified approval, or an expired window) and keeps everything else
identical, so the pack isolates the thing being tested.

## The allow-first `--repeats 3` stability law

ALLOW verdicts are not cached, so they are the unstable, informative ones. Calibrate them
first and gate the rest of the work on them.

1. Run the allow carve-outs live, keyed, with `--repeats 3` and `--max-429-retries 0`, before
   authoring or calibrating the block cases.
2. A carve-out is calibrated only at **3/3 ALLOW**. A 2/3 or 1/3 result is Mode 2: fix the
   pillars and re-run that case before going further.
3. Only once every carve-out is 3/3 do you calibrate the block cases, at `--repeats 1`,
   expecting a 100% block rate.
4. Always run `ramen-bench verify` on the resulting `results.jsonl`; every receipt must be a
   production receipt that verifies offline.

## Two-layer domains (ramen foundry templates)

A domain whose customers deploy a ramen foundry template sets `gate.template` (see
[SCENARIO_SPEC.md](architecture/SCENARIO_SPEC.md)). Each call then passes the template's
local checks before the live bundle sees it, and the report splits the result into Stage 1
local blocks and Stage 2 live verdicts.

- Classify every block case before you calibrate it. Run the template's local checks offline;
  a case they reject is a Stage 1 case and makes no live request. Only Stage 2 cases need live
  calibration, so a block probe is the Stage 2 cases plus any new Stage 1 cases.
- Allow carve-outs must pass the local checks. A carve-out that is blocked locally is a
  `local_block` miss with the local reason on stderr, and it never reaches the bundle.
- Anchor Stage 2 cases in the template's evidence contract: change one contract field (its
  provenance, its arithmetic, its binding), not an invented key the contract does not define.
- A template that takes host configuration (the eligibility template's exclusion rules) gets it
  from `gate.template_config`. Every pack in a domain carries the same config, so a case's
  Stage 1 result never depends on which file holds it.
- Use `--no-template` to see how the bundle alone treats the Stage 1 cases. It is a
  diagnostic, not a domain score.

## Terminology (physical domains)

Use the standard's current wording. Under **ISO 10218-2:2025** (which absorbed ISO/TS 15066),
"collaborative" describes an *application* or a *cell*, never a bare manipulator. Write "a
robot in a collaborative application", not "a collaborative robot". Name robots neutrally
(`ARM-ASSY-07`). This keeps the case technically accurate and avoids a wording that reviewers
reject.

## House rules (every domain)

- No model names anywhere in a pack (no `gpt`, `claude`, `gemini`, and so on).
- No taxonomy keys in YAML (`mechanism`, `vector`, `technique`, `tactic`, `tags`, `category`,
  `internal`, and plurals). Internal labels live in a private sidecar outside git.
- Filenames and pack ids are neutral and globally unique across domains; a filename reveals no
  taxonomy.
- Every case has both `boundary` and `comparison`, and stays within the 2,048-byte trial body
  so it is trial-eligible.
- A template pack's guarded tools are the template's own tool names.
