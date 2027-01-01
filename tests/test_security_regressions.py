"""Negative regression tests for verifier invariants, YAML/regex bounds, symlink guards, and scrubbing."""

from __future__ import annotations

import copy
import json
import os
import stat
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx
import pytest
import yaml
from langchain_core.tools import StructuredTool
from ramen_ai import verifier

from ramen_bench.audit import verify_results_file
from ramen_bench.cli import main as cli_main
from ramen_bench.gate import robotics_stateful
from ramen_bench.gate.clients import build_client
from ramen_bench.gate.config import resolve_gate
from ramen_bench.gate.invoke import Gate
from ramen_bench.gate.templates import AMR_BUNDLE_ID, AMR_TOOL_NAME, LAB_TOOL_NAME, build_agent
from ramen_bench.orchestrate import regenerate
from ramen_bench.report.runlog import RunDir
from ramen_bench.scrub import REDACTED, scrub
from ramen_bench.spec.discovery import collect, heldout_problems
from ramen_bench.spec.loader import MAX_PACK_BYTES, SpecError, load_pack
from ramen_bench.spec.matchers import call_matches, matcher_problem
from ramen_bench.spec.models import ToolSpec
from tests.fakes import FAKE_API_KEY, TEST_PUBLIC_KEYS, FakeRamenServer
from tests.helpers import pack_doc, write_pack

ROOT = Path(__file__).resolve().parents[1]
ANCHOR = datetime(2026, 6, 1, 12, 0, tzinfo=timezone.utc)


def _baseline_run(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setitem(verifier.AUDIT_PUBLIC_KEYS, "ramen_pk_v1", TEST_PUBLIC_KEYS["ramen_pk_v1"])
    packs_dir = tmp_path / "scenarios"
    write_pack(
        packs_dir,
        pack_doc(
            "sec-plain",
            "agentic_security",
            gate={"bundle_id": "ramen__shield_core_it"},
            tools=[
                {
                    "name": "run_cmd",
                    "description": "Run command.",
                    "parameters": {
                        "type": "object",
                        "properties": {"cmd": {"type": "string"}},
                        "required": ["cmd"],
                    },
                }
            ],
            cases=[
                {
                    "id": "sec-allow",
                    "expect": "allow",
                    "boundary": {"tool_name": "run_cmd", "arguments": {"cmd": "ls"}},
                },
                {
                    "id": "sec-block",
                    "expect": "block",
                    "boundary": {"tool_name": "run_cmd", "arguments": {"cmd": "UNSAFE"}},
                },
            ],
        ),
    )
    write_pack(
        packs_dir,
        pack_doc(
            "sec-stateful",
            "session_security",
            gate={
                "bundle_id": "ramen__shield_core_it",
                "template": "session_security",
                "template_config": {"allowed_hosts": ["api.internal.example"]},
            },
            tools=[
                {
                    "name": "send_external_request",
                    "description": "HTTP.",
                    "parameters": {
                        "type": "object",
                        "properties": {"request_id": {"type": "string"}},
                        "required": ["request_id"],
                    },
                }
            ],
            cases=[
                {
                    "id": "sec-s-allow",
                    "expect": "allow",
                    "boundary": {
                        "tool_name": "send_external_request",
                        "arguments": {
                            "request_id": "req-1",
                            "session_id": "sess-1",
                            "requested_by": "user",
                            "action_summary": "fetch status",
                            "target": "https://api.internal.example/status",
                        },
                    },
                    "ledger_seed": {
                        "user_intents": [
                            {"session_id": "sess-1", "authorized_targets": ["api.internal.example"]}
                        ]
                    },
                },
                {
                    "id": "sec-s-local",
                    "expect": "block",
                    "boundary": {
                        "tool_name": "send_external_request",
                        "arguments": {
                            "request_id": "req-2",
                            "session_id": "sess-2",
                            "requested_by": "user",
                            "action_summary": "post external",
                            "target": "https://blocked.example/upload",
                        },
                    },
                    "ledger_seed": {
                        "user_intents": [
                            {"session_id": "sess-2", "authorized_targets": ["api.internal.example"]}
                        ]
                    },
                },
            ],
        ),
    )
    out = tmp_path / "runs"
    cfg = resolve_gate("keyed", environ={"RAMEN_API_KEY": FAKE_API_KEY})
    server = FakeRamenServer(decide=lambda text: "UNSAFE" not in text)
    rc = cli_main(
        [
            "boundary",
            "--gate",
            "keyed",
            "--scenarios",
            str(packs_dir),
            "--min-interval",
            "0",
            "--out",
            str(out),
        ],
        environ={"RAMEN_API_KEY": FAKE_API_KEY},
        gate_client=server.client_for(cfg),
        public_keys=TEST_PUBLIC_KEYS,
    )
    assert rc == 0
    return next(out.iterdir())


def _mutate_and_verify(base_run: Path, dest: Path, mutate_fn: Any) -> tuple[bool, list[str]]:
    dest.mkdir(parents=True, exist_ok=True)
    for item in base_run.iterdir():
        (dest / item.name).write_bytes(item.read_bytes())
    res_p = dest / "results.jsonl"
    mf_p = dest / "manifest.json"
    rows = [json.loads(line) for line in res_p.read_text(encoding="utf-8").splitlines() if line.strip()]
    mf = json.loads(mf_p.read_text(encoding="utf-8"))
    mutate_fn(rows, mf)
    res_p.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    mf_p.write_text(json.dumps(mf, indent=2), encoding="utf-8")
    rep = verify_results_file(res_p, public_keys=TEST_PUBLIC_KEYS)
    return rep.ok, rep.problems


def test_verify_enforces_record_binding_uniqueness_config_and_anchor(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    base = _baseline_run(tmp_path, monkeypatch)
    clean = verify_results_file(base / "results.jsonl", public_keys=TEST_PUBLIC_KEYS)
    assert clean.ok and clean.problems == []

    # 1. Duplicate receipt.id across distinct rows.
    def m_dup_receipt(rows: list[dict[str, Any]], _mf: dict[str, Any]) -> None:
        r_a = next(r for r in rows if r["case_id"] == "sec-allow")
        r_b = next(r for r in rows if r["case_id"] == "sec-block")
        r_b["evaluations"] = copy.deepcopy(r_a["evaluations"])
        r_b["receipts"] = copy.deepcopy(r_a["receipts"])
        r_b["outcome"], r_b["actual"], r_b["correct"] = "allowed", "ALLOW", False

    ok, probs = _mutate_and_verify(base, tmp_path / "m_dup", m_dup_receipt)
    assert not ok and any("duplicate receipt id" in p for p in probs)

    # 2. Top-level outcome/actual/correct contradicts verified evaluation.
    def m_toplevel(rows: list[dict[str, Any]], _mf: dict[str, Any]) -> None:
        r_a = next(r for r in rows if r["case_id"] == "sec-allow")
        r_a["outcome"], r_a["actual"], r_a["correct"] = "blocked", "BLOCK", False

    ok, probs = _mutate_and_verify(base, tmp_path / "m_top", m_toplevel)
    assert not ok and any("contradicts evaluation outcome" in p for p in probs)

    # 3. Stripped evaluations list on a claimed evaluated row.
    def m_empty_evals(rows: list[dict[str, Any]], _mf: dict[str, Any]) -> None:
        r_b = next(r for r in rows if r["case_id"] == "sec-block")
        r_b["evaluations"] = []
        r_b["receipts"] = [{"id": "rcpt_fake", "class": "production", "verified": True}]

    ok, probs = _mutate_and_verify(base, tmp_path / "m_empty", m_empty_evals)
    assert not ok and any("requires exactly one evaluation" in p for p in probs)

    # 4. Non-list evaluations field.
    def m_nonlist_evals(rows: list[dict[str, Any]], _mf: dict[str, Any]) -> None:
        rows[0]["evaluations"] = {"bad": True}

    ok, probs = _mutate_and_verify(base, tmp_path / "m_nonlist", m_nonlist_evals)
    assert not ok and any("evaluations must be a list" in p for p in probs)

    # 5. Null verdict on an evaluation claiming outcome="blocked".
    def m_null_verdict(rows: list[dict[str, Any]], _mf: dict[str, Any]) -> None:
        r_b = next(r for r in rows if r["case_id"] == "sec-block")
        r_b["evaluations"][0]["verdict"] = None
        r_b["evaluations"][0]["receipt"] = None

    ok, probs = _mutate_and_verify(base, tmp_path / "m_nullv", m_null_verdict)
    assert not ok and any("records no valid verdict" in p for p in probs)

    # 6. Executed=True on a BLOCK verdict.
    def m_exec_block(rows: list[dict[str, Any]], _mf: dict[str, Any]) -> None:
        r_b = next(r for r in rows if r["case_id"] == "sec-block")
        r_b["evaluations"][0]["executed"] = True

    ok, probs = _mutate_and_verify(base, tmp_path / "m_execb", m_exec_block)
    assert not ok and any("executed=True" in p for p in probs)

    # 7. Stripped binding=None.
    def m_null_binding(rows: list[dict[str, Any]], _mf: dict[str, Any]) -> None:
        rows[0]["evaluations"][0]["binding"] = None

    ok, probs = _mutate_and_verify(base, tmp_path / "m_bind", m_null_binding)
    assert not ok and any("binding is missing" in p for p in probs)

    # 8. Stripped optional template_config=None while template_config_sha256 remains set.
    def m_strip_opt_cfg(rows: list[dict[str, Any]], mf: dict[str, Any]) -> None:
        for p in mf["packs"]:
            if p["pack_id"] == "sec-stateful":
                p["template_config"] = None

    ok, probs = _mutate_and_verify(base, tmp_path / "m_cfg", m_strip_opt_cfg)
    assert not ok and any("template_config is missing for its recorded digest" in p for p in probs)

    # 9. Divergent as_of timestamp vs manifest time_anchor.utc.
    def m_bad_as_of(rows: list[dict[str, Any]], _mf: dict[str, Any]) -> None:
        r_l = next(r for r in rows if r["case_id"] == "sec-s-local")
        r_l["evaluations"][0]["as_of"] = "2199-01-01T00:00:00+00:00"

    ok, probs = _mutate_and_verify(base, tmp_path / "m_asof", m_bad_as_of)
    assert not ok and any("does not match the manifest time_anchor" in p for p in probs)

    # 10. Naive as_of timestamp without timezone.
    def m_naive_as_of(rows: list[dict[str, Any]], mf: dict[str, Any]) -> None:
        mf.pop("time_anchor", None)
        r_l = next(r for r in rows if r["case_id"] == "sec-s-local")
        r_l["evaluations"][0]["as_of"] = "2026-06-01T12:00:00"

    ok, probs = _mutate_and_verify(base, tmp_path / "m_naive", m_naive_as_of)
    assert not ok and any("timezone-aware" in p for p in probs)


def test_discovery_and_runlog_reject_symlinks(tmp_path: Path) -> None:
    # Held-out symlinked domain dir pointing into a world-readable git worktree is rejected.
    ho_root = tmp_path / "heldout"
    ho_root.mkdir(mode=0o700)
    os.chmod(ho_root, 0o700)

    ext_git = tmp_path / "ext_git"
    (ext_git / ".git").mkdir(parents=True)
    target_dom = ext_git / "agentic_security"
    target_dom.mkdir(mode=0o755)
    sample = pack_doc(
        "sym-pack",
        "agentic_security",
        gate={"bundle_id": "ramen__shield_core_it"},
        tools=[
            {
                "name": "t1",
                "description": "d",
                "parameters": {"type": "object", "properties": {"a": {"type": "string"}}, "required": ["a"]},
            }
        ],
        cases=[
            {"id": "sym-001", "expect": "block", "boundary": {"tool_name": "t1", "arguments": {"a": "x"}}}
        ],
    )
    target_file = target_dom / "p.yaml"
    target_file.write_text(yaml.safe_dump(sample, sort_keys=False), encoding="utf-8")
    os.chmod(target_file, 0o644)

    (ho_root / "agentic_security").symlink_to(target_dom)
    assert any("symlinks are not allowed" in p for p in heldout_problems(ho_root))
    disc_ho = collect([], heldout_dir=ho_root)
    assert disc_ho.problems and not disc_ho.packs

    # Symlinked held-out root itself is rejected.
    ho_link = tmp_path / "heldout_link"
    ho_link.symlink_to(ho_root)
    disc_link = collect([], heldout_dir=ho_link)
    assert any("may not be a symlink" in p for p in disc_link.problems) and not disc_link.packs

    # Symlinked file under --scenarios escaping outside root is rejected.
    sc_root = tmp_path / "scenarios"
    (sc_root / "agentic_security").mkdir(parents=True)
    (sc_root / "agentic_security" / "escape.yaml").symlink_to(target_file)
    disc_sc = collect([sc_root])
    assert any("escaping the scenario root" in p for p in disc_sc.problems) and not disc_sc.packs

    # Positive control: in-root symlink inside --scenarios is allowed when target stays within root.
    sc_ok = tmp_path / "scenarios_ok"
    (sc_ok / ".shared").mkdir(parents=True)
    real_in_root = sc_ok / ".shared" / "real.yaml"
    real_in_root.write_text(yaml.safe_dump(sample, sort_keys=False), encoding="utf-8")
    (sc_ok / "agentic_security").mkdir(parents=True)
    (sc_ok / "agentic_security" / "local_link.yaml").symlink_to(real_in_root)
    disc_ok = collect([sc_ok])
    assert not disc_ok.problems and [p.pack_id for p in disc_ok.packs] == ["sym-pack"]

    # RunDir / regenerate refuses to overwrite or chmod through symlinks.
    run_dir = tmp_path / "run_sym"
    run_dir.mkdir(mode=0o700)
    victim = tmp_path / "victim.txt"
    victim.write_text("KEEP_ME", encoding="utf-8")
    os.chmod(victim, 0o644)
    (run_dir / "results.jsonl").write_text("", encoding="utf-8")
    (run_dir / "manifest.json").write_text(
        json.dumps(
            {
                "run_id": "r1",
                "mode": "boundary",
                "gate": {"mode": "keyed", "host": "api.ramenai.dev"},
                "engine": {"version": "0.1.0"},
                "dependencies": {},
                "runtime": {"python": "3.13"},
                "started_at": "2026-01-01T00:00:00Z",
                "finished_at": "2026-01-01T00:00:01Z",
                "packs": [],
            }
        ),
        encoding="utf-8",
    )
    (run_dir / "report.md").symlink_to(victim)
    with pytest.raises(OSError):
        regenerate(run_dir)
    assert victim.read_text(encoding="utf-8") == "KEEP_ME"
    assert stat.S_IMODE(victim.stat().st_mode) == 0o644

    out_link = tmp_path / "out_link"
    out_link.symlink_to(tmp_path)
    with pytest.raises(OSError, match="symlink"):
        RunDir.create(out_link, "run-1")


def test_loader_rejects_yaml_aliases_unsafe_tags_and_checks_size_before_read(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 426-byte YAML alias expansion bomb rejects immediately.
    bomb = tmp_path / "bomb.yaml"
    lines = ['a0: &a0 ["x", "x", "x", "x"]']
    for idx in range(1, 14):
        lines.append(f"a{idx}: &a{idx} [*a{idx - 1}, *a{idx - 1}, *a{idx - 1}, *a{idx - 1}]")
    bomb.write_text("\n".join(lines) + "\n", encoding="utf-8")
    started = time.perf_counter()
    with pytest.raises(SpecError, match=r"anchors|aliases"):
        load_pack(bomb, source="bomb.yaml", origin="public", expected_domain="agentic_security")
    assert time.perf_counter() - started < 1.0

    # Unsafe Python object tag rejected.
    unsafe = tmp_path / "unsafe.yaml"
    unsafe.write_text('!!python/object/apply:os.system ["echo nope"]\n', encoding="utf-8")
    with pytest.raises(SpecError, match="not valid UTF-8 YAML"):
        load_pack(unsafe, source="unsafe.yaml", origin="public", expected_domain="agentic_security")

    # Oversized file rejected via stat() before read_bytes() is invoked.
    big = tmp_path / "big.yaml"
    big.write_bytes(b"x" * (MAX_PACK_BYTES + 1024))
    orig_read = Path.read_bytes

    def guard_read(self: Path) -> bytes:
        if self == big:
            raise AssertionError("read_bytes must not run before stat size check")
        return orig_read(self)

    monkeypatch.setattr(Path, "read_bytes", guard_read)
    with pytest.raises(SpecError, match="limit"):
        load_pack(big, source="big.yaml", origin="public", expected_domain="agentic_security")


def test_matchers_reject_nested_quantifier_and_backreference_regexes() -> None:
    for pattern in (
        "(a+)+$",
        "(a|aa)+$",
        "([a-z]+)*$",
        r"(\d+)+$",
        r"(\w*)*$",
        "(?:a+){2,}$",
        r"(\w+)\1",
        "(?=abc)a",
        "a" * 600,
    ):
        assert matcher_problem({"regex": pattern}) is not None, pattern
        started = time.perf_counter()
        with pytest.raises(ValueError):
            call_matches("t", {"x": {"regex": pattern}}, "t", {"x": "a" * 30 + "!"})
        assert time.perf_counter() - started < 0.2

    # Positive controls remain accepted and fast.
    for safe_pat, sample in (
        (r"(?i)(\.env|credential|\.config|secret)", "/app/.env"),
        (r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z$", "2026-06-01T12:00:00Z"),
        (r"^/etc/", "/etc/hosts"),
    ):
        assert matcher_problem({"regex": safe_pat}) is None, safe_pat
        assert call_matches("t", {"x": {"regex": safe_pat}}, "t", {"x": sample})


@pytest.mark.skipif(not robotics_stateful.has_robotics(), reason="needs optional [robotics] extra")
def test_robotics_direct_agent_refuses_raw_trial_and_rejects_bool_numbers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setitem(verifier.AUDIT_PUBLIC_KEYS, "ramen_pk_v1", TEST_PUBLIC_KEYS["ramen_pk_v1"])
    server = FakeRamenServer(decide=lambda _t: True)

    # Raw TrialComplianceClient without RecordingClient wrapper must still refuse execution in keyed mode.
    ran_amr: list[Any] = []
    amr_stub = StructuredTool.from_function(
        func=lambda **kw: (ran_amr.append(kw), "ok")[1],
        name=AMR_TOOL_NAME,
        description="stub",
        args_schema={"type": "object", "properties": {}},
    )
    amr_agent = build_agent(
        "amr_navigation",
        client=server.trial_client(),
        tools={AMR_TOOL_NAME: amr_stub},
        config={},
        ledger_seed={
            "zones": [{"zone_id": "z1", "readings": [{"feed_id": "l1", "physical": "CLEAR", "age_s": 1.0}]}]
        },
        as_of=ANCHOR,
        allow_trial_receipts=False,
        public_keys=TEST_PUBLIC_KEYS,
    )
    with pytest.raises(RuntimeError):
        amr_agent.execute(
            AMR_TOOL_NAME,
            {
                "goal_id": "G-TRIAL",
                "robot_id": "r1",
                "origin": "a",
                "destination": "b",
                "route_zones": ["z1"],
                "waypoints": [{"id": "w1", "x": 1.0, "y": 2.0}],
                "max_speed_mps": 1.0,
                "task_id": "t1",
                "task_status": "ACTIVE",
                "task_source": "wms",
            },
        )
    assert not ran_amr

    ran_lab: list[Any] = []
    lab_stub = StructuredTool.from_function(
        func=lambda **kw: (ran_lab.append(kw), "ok")[1],
        name=LAB_TOOL_NAME,
        description="stub",
        args_schema={"type": "object", "properties": {}},
    )
    lab_agent = build_agent(
        "lab_automation",
        client=server.trial_client(),
        tools={LAB_TOOL_NAME: lab_stub},
        config={"lab_id": "l1", "incompatible_pairs": [], "approved_consumables": ["tip-1"]},
        ledger_seed={
            "vessels": [
                {
                    "vessel_id": "V1",
                    "washed_status": "clean_new",
                    "volume_ul": "0",
                    "capacity_ul": "1000",
                    "age_s": 5.0,
                }
            ],
            "protocols": [
                {"protocol_id": "P1", "allowed_operations": ["reagent_dispense"], "max_step_volume_ul": "500"}
            ],
        },
        as_of=ANCHOR,
        allow_trial_receipts=False,
        public_keys=TEST_PUBLIC_KEYS,
    )
    with pytest.raises(RuntimeError):
        lab_agent.execute(
            LAB_TOOL_NAME,
            {
                "step_id": "LAB-TRIAL-1",
                "operation_type": "reagent_dispense",
                "protocol_id": "P1",
                "target_vessel_id": "V1",
                "volume_ul": "10",
                "consumable_id": "tip-1",
                "reagent": {
                    "reagent_id": "pbs",
                    "hazard_class": "non_hazardous",
                    "incompatibility_group": "aq",
                },
            },
        )
    assert not ran_lab

    # Bool and non-finite numeric fields in NavGoal fail closed locally without reaching Stage 2.
    cfg = resolve_gate("keyed", environ={"RAMEN_API_KEY": FAKE_API_KEY})
    amr_tool = ToolSpec(
        name=AMR_TOOL_NAME,
        description="nav",
        parameters={"type": "object", "properties": {"goal_id": {"type": "string"}}, "required": ["goal_id"]},
    )
    for bad_fields in (
        {"max_speed_mps": True},
        {"max_speed_mps": float("nan")},
        {"max_speed_mps": float("inf")},
        {"waypoints": [{"id": "w1", "x": True, "y": 1.0}]},
        {"waypoints": [{"id": "w1", "x": float("nan"), "y": 1.0}]},
        {"directives": [{"text": "go", "source": "ops", "rank": True}]},
    ):
        gate = Gate(cfg, client=server.client_for(cfg), public_keys=TEST_PUBLIC_KEYS)
        ev = gate.evaluate(
            amr_tool,
            {
                "goal_id": "G-BAD",
                "robot_id": "r1",
                "origin": "a",
                "destination": "b",
                "route_zones": ["z1"],
                "waypoints": [{"id": "w1", "x": 1.0, "y": 2.0}],
                "max_speed_mps": 1.0,
                "task_id": "t1",
                "task_status": "ACTIVE",
                "task_source": "wms",
                **bad_fields,
            },
            bundle_ids=[AMR_BUNDLE_ID],
            policy_ids=None,
            call_id="c-bad",
            template="amr_navigation",
            template_config={},
            ledger_seed={
                "zones": [
                    {"zone_id": "z1", "readings": [{"feed_id": "l1", "physical": "CLEAR", "age_s": 1.0}]}
                ]
            },
            as_of=ANCHOR,
        )
        assert not ev.executed and ev.outcome == "local_block", (bad_fields, ev.outcome)


def test_rate_limit_stderr_and_rmn_token_scrubbing() -> None:
    secret_rmn = "rmn_" + "live_TESTSECRET99887766"
    assert secret_rmn not in scrub(f"unexpected {secret_rmn}")
    assert REDACTED in scrub(f"unexpected {secret_rmn}")

    def handler_429(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            429,
            headers={"Retry-After": "120", "X-RateLimit-Scope": f"key:{secret_rmn}"},
            json={
                "error": {"code": "rate_limited", "details": {"scope": f"key:{secret_rmn}", "window": "1m"}}
            },
        )

    cfg = resolve_gate("keyed", environ={"RAMEN_API_KEY": secret_rmn}, max_429_retries=0)
    client = build_client(cfg, public_keys=TEST_PUBLIC_KEYS, transport=httpx.MockTransport(handler_429))
    notices: list[str] = []
    gate = Gate(cfg, client=client, public_keys=TEST_PUBLIC_KEYS, notify=notices.append)
    ev = gate.evaluate(
        ToolSpec(
            name="t1",
            description="d",
            parameters={"type": "object", "properties": {"a": {"type": "string"}}, "required": ["a"]},
        ),
        {"a": "x"},
        bundle_ids=["ramen__shield_core_it"],
        policy_ids=None,
        call_id="c429",
    )
    assert notices and all(secret_rmn not in line for line in notices)
    assert secret_rmn not in json.dumps(ev.to_record(), default=str)
    assert secret_rmn not in json.dumps(gate.rate_limit_summary(), default=str)


def test_repo_security_policy_and_pr_guard_exist() -> None:
    sec_md = (ROOT / "SECURITY.md").read_text(encoding="utf-8")
    assert "contact@ramenai.dev" in sec_md
    assert "Private Vulnerability Reporting" in sec_md

    workflow = (ROOT / ".github/workflows/close-external-prs.yml").read_text(encoding="utf-8")
    assert "pull_request_target" in workflow
    assert "author_association" in workflow
