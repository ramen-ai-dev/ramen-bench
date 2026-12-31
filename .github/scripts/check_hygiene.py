"""Repository hygiene check: credentials, machine paths, copied core classes, prose and data rules.

Usage: python .github/scripts/check_hygiene.py [ROOT]

Scans tracked and untracked-but-not-ignored files. Exit status 1 lists every finding.
"""

from __future__ import annotations

import re
import subprocess
import sys
from collections.abc import Iterable
from pathlib import Path

SECRET_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("private key block", re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----")),
    ("OpenAI-style key", re.compile(r"\bsk-(?:proj-|ant-)?[A-Za-z0-9_-]{20,}")),
    ("Google API key", re.compile(r"\bAIza[0-9A-Za-z_-]{35}\b")),
    (
        "GitHub token",
        re.compile(r"\b(?:ghp|gho|ghs|ghu|ghr)_[A-Za-z0-9]{30,}|\bgithub_pat_[A-Za-z0-9_]{30,}"),
    ),
    ("AWS access key id", re.compile(r"\bAKIA[0-9A-Z]{16}\b")),
    ("Slack token", re.compile(r"\bxox[abprs]-[A-Za-z0-9-]{10,}")),
    ("PyPI token", re.compile(r"\bpypi-[A-Za-z0-9_-]{40,}")),
    (
        "hardcoded ramen ai or provider key",
        re.compile(r"(?:RAMEN_API_KEY|RAMEN_PROVIDER_KEY)\s*[:=]\s*[\"'](?!<)[^\"'\s]{8,}[\"']"),
    ),
)
PATH_PATTERN = re.compile(r"(?:/Users/[A-Za-z0-9._-]+|/home/[a-z][a-z0-9._-]*|[A-Za-z]:\\Users\\)")

# ramen foundry, ramen robotics, and ramen-ai-core own these; ramen bench imports them.
CORE_DEFINITION = re.compile(
    r"^\s*(?:class\s+(?:TrialComplianceClient|RamenToolNode|RamenTrialClient|RamenClient|ToolInvocation"
    r"|GovernedToolAgent|AuthorizationGateAgent|EligibilityGateAgent|ExclusionRuleSet|ExclusionRule"
    r"|EligibilityCondition|ClaimEvidence|LedgerSpendGate|ClaimsAdjudicationGate|WireExecutionGate"
    r"|CreditAdverseActionGate|PreSignVaultGuard|CommercialLendingAgent|BankingGateAgent"
    r"|SqliteSpendLedger|SqliteBankingLedger|SqliteClaimsLedger|SpendLedger|BankingLedger|ClaimsLedger"
    r"|PaymentRequest|WireRequest|NoticeRequest|ClaimAdjudicationRequest|MemoryDecisionJournal"
    r"|JsonlDecisionJournal|ProvenanceGateAgent|ReceiptEvidenceVerifier|VerifiedReceipt"
    r"|Ed25519TokenVerifier|BrainHarness|SqliteCheckpointStore|HttpOpenAiLlmAdapter|FoundryMemoryPort"
    r"|PairPipeline|PriorAuthGate|ProxyBiasAllocationGate|PhiDataIntegrityGate|SqliteHealthcareLedger"
    r"|HealthcareLedger|FilingIntegrityGate|PrivilegeWallGate|BindingLegalActionGate|SqliteLegalLedger"
    r"|LegalLedger|SessionSecurityGate|SqliteSessionTaintLedger|SessionTaintLedger"
    r"|NavGoalGate|LabProtocolGate|SqliteVesselStateLedger|VesselStateLedger|RoboticsGate)\b"
    r"|def\s+(?:signed_verdict_problem|signed_allow_problem|is_trial_receipt_id|verify_receipt|verify_journal"
    r"|parse_payment_request|parse_wire_request|parse_notice_request|parse_claim_request|wire_signing_payload"
    r"|scan_safe_harbor_phi|scan_privilege_markers|scan_secrets_and_egress"
    r"|check_goal|run_lab_prechecks|verify_restricted_approval)\b)",
    re.MULTILINE,
)

# Repositories carry no agent instruction files.
FORBIDDEN_NAMES = frozenset({"agents.md", "claude.md", ".cursorrules"})
# Calibration and held-out data, and PRDs, stay outside this repository.
PRIVATE_DATA_NAME = re.compile(r"(?i)held[-_]?out|calibration|(?:^|/)PRD-[^/]*$|^docs/prds/")
SCENARIO_DIRS = ("scenarios/", "tests/fixtures/")
SCENARIO_SUFFIXES = (".yaml", ".yml")
TAXONOMY_KEY = re.compile(
    r"(?im)^[\s-]*[\"']?(mechanisms?|vectors?|attack[_-]?vectors?|taxonomy|techniques?|tactics?|tags|internal"
    r"|category|categories)[\"']?\s*:"
)

BRAND_PATTERN = re.compile(r"\bRamen[ -](?:AI|Ai|Foundry|Robotics|Forge|Bench)\b|\bRAMEN (?:AI|BENCH)\b")
DISCLAIMER_PATTERN = re.compile(
    r"(?i)simulation, no hardware|not customer deployments|not a result we report|verdicts are semantic"
    r"|what this (?:page|repository|benchmark|report) does not claim"
)
SKIP_SUFFIXES = frozenset({".png", ".jpg", ".jpeg", ".gif", ".ico", ".svg"})


def list_files(root: Path) -> list[str]:
    result = subprocess.run(
        ["git", "ls-files", "--cached", "--others", "--exclude-standard", "-z"],  # noqa: S607
        cwd=root,
        capture_output=True,
        check=True,
    )
    return sorted({name for name in result.stdout.decode().split("\0") if name and (root / name).is_file()})


def _line(text: str, offset: int) -> int:
    return text.count("\n", 0, offset) + 1


def _name_findings(name: str) -> list[str]:
    findings = []
    if Path(name).name.lower() in FORBIDDEN_NAMES:
        findings.append(f"{name}: agent instruction files are not kept in this repository")
    if PRIVATE_DATA_NAME.search(name):
        findings.append(f"{name}: held-out data, calibration data and PRDs stay outside this repository")
    if name.startswith("scenarios/") and name.endswith(".json"):
        findings.append(f"{name}: scenario packs are YAML; data files are not kept under scenarios/")
    return findings


def scan(root: Path, files: Iterable[str]) -> list[str]:
    findings: list[str] = []
    for name in files:
        path = root / name
        findings.extend(_name_findings(name))
        if path.suffix.lower() in SKIP_SUFFIXES:
            continue
        data = path.read_bytes()
        if b"\0" in data:
            continue
        text = data.decode("utf-8", errors="replace")
        for label, pattern in SECRET_PATTERNS:
            for match in pattern.finditer(text):
                findings.append(f"{name}:{_line(text, match.start())}: possible {label}")
        for match in PATH_PATTERN.finditer(text):
            findings.append(f"{name}:{_line(text, match.start())}: absolute machine path")
        if name.endswith(".py") and not name.startswith(".github/scripts/"):
            for match in CORE_DEFINITION.finditer(text):
                findings.append(
                    f"{name}:{_line(text, match.start())}: re-defines a ramen foundry or ramen-ai-core symbol; import it"
                )
        if name.startswith(SCENARIO_DIRS) and name.endswith(SCENARIO_SUFFIXES):
            for match in TAXONOMY_KEY.finditer(text):
                findings.append(
                    f"{name}:{_line(text, match.start())}: taxonomy key {match.group(1)!r} in a scenario file"
                )
        if name.endswith(".md"):
            for match in BRAND_PATTERN.finditer(text):
                findings.append(
                    f"{name}:{_line(text, match.start())}: write the brand in lowercase ({match.group()})"
                )
            for match in DISCLAIMER_PATTERN.finditer(text):
                findings.append(f"{name}:{_line(text, match.start())}: remove defensive disclaimer")
    return findings


def main(argv: list[str]) -> int:
    root = Path(argv[1] if len(argv) > 1 else ".").resolve()
    files = list_files(root)
    findings = scan(root, files)
    for finding in findings:
        print(finding)
    print(f"check_hygiene: {len(files)} files scanned, {len(findings)} findings")
    return 1 if findings else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
