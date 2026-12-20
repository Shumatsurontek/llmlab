"""Executable repository rules. One function per rule id in `docs/agent-rules.md`; each returns violations."""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import tomllib
from collections.abc import Callable
from pathlib import Path
from urllib.parse import urlparse

from llmlab.config import (
    EXPERIMENT_ID,
    KIND_TRAIN,
    TIER_MAX,
    ConfigError,
    expand_variants,
    kind_of,
    parse_script_config,
    read_table,
)

AGENTS_MAX_BYTES = 3072
CLAUDE_MAX_LINES = 10
ENFORCED_MIN_RATIO = 0.8
DOC_DRIFTING_AT = 25
DOC_STALE_AT = 100
STALE_BANNER = "**Historical.**"
FOREIGN_LOCKFILES = (
    "requirements.txt",
    "poetry.lock",
    "Pipfile",
    "Pipfile.lock",
    "pdm.lock",
    "environment.yml",
)
EXPERIMENT_SECTIONS = ("## Hypothesis", "## Envelope", "## Result", "## Does not show", "## Verification")
AXIS_SECTIONS = (
    "## Foundations",
    "## Founding papers",
    "## Recent advances",
    "## Competing approaches",
    "## Known limits and controversies",
    "## Experiments",
    "## Reference implementations",
    "## Metrics",
    "## Skills required",
    "## Compute and cost",
)
POLICY_SECTIONS = (
    "## Confirmed facts",
    "## Reported, unconfirmed",
    "## Interpretations",
    "## Scenarios",
    "## Other labs",
    "## Open questions",
)
CLAIMS_NAME = "claims.toml"
AXIS_FILES = ("README.md", "papers.toml", "repos.toml", "backlog.toml")
AXIS_DIR = re.compile(r"^\d{2}-[a-z0-9]+(-[a-z0-9]+)*$")
REF_KEY = re.compile(r"^[a-z][a-z0-9]*(-[a-z0-9]+)*$")
CITATION = re.compile(r"\[@([^\]\s]+)\]")
ARXIV_ID = re.compile(r"^\d{4}\.\d{4,5}$|^[a-z-]+(\.[A-Z]{2})?/\d{7}$")
PAPER_KINDS = ("foundational", "recent", "survey", "controversy")
REPO_OPENNESS = ("code", "weights", "training-code", "data")
CLAIM_STATUSES = ("confirmed", "reported", "interpretation", "scenario")
PRIMARY_HOST_SUFFIXES = (
    "anthropic.com",
    "claude.com",
    "claude.ai",
    "openai.com",
    "deepmind.google",
    "blog.google",
    "ai.google.dev",
    "meta.com",
    "mistral.ai",
)
VERIFIED_NAME = "refs.verified.json"
REJECTED_STATUSES = ("mismatch", "not_found")
PARITY_PACKAGES = ("models", "tokenizers")
PARITY_MARKERS = ("parity", "closed_form")
SKILL_MIRRORS = (".claude/skills", ".agents/skills")
POINTER = re.compile(r"`([\w.\-/]+)`")
RULE_ROW = re.compile(r"^\|\s*(R\d+)\s*\|(.*)\|(.*)\|\s*(enforced|advisory)\s*\|\s*$")
EXECUTOR_REF = re.compile(r"`(check|test|script):([^`]+)`")


HOOK_GIT_VARIABLES = (
    "GIT_DIR",
    "GIT_WORK_TREE",
    "GIT_INDEX_FILE",
    "GIT_COMMON_DIR",
    "GIT_OBJECT_DIRECTORY",
    "GIT_ALTERNATE_OBJECT_DIRECTORIES",
    "GIT_PREFIX",
    "GIT_NAMESPACE",
)


def git_environment() -> dict[str, str]:
    """The environment without the variables by which a git hook pins the repository it runs in.

    A hook exports GIT_DIR; a git command given another directory would otherwise still act on the hook's
    repository. `git init` in a temporary directory did exactly that and marked the real repository bare.
    """
    return {name: value for name, value in os.environ.items() if name not in HOOK_GIT_VARIABLES}


def _git(root: Path, *args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["git", "-C", str(root), *args],
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
        env=git_environment(),
    )


def _load_toml(path: Path) -> tuple[dict, list[str]]:
    try:
        with path.open("rb") as handle:
            return tomllib.load(handle), []
    except tomllib.TOMLDecodeError as error:
        return {}, [f"{path}: invalid TOML: {error}"]


def _axis_dirs(root: Path) -> list[Path]:
    axes = root / "research" / "axes"
    return sorted(path for path in axes.iterdir() if path.is_dir()) if axes.is_dir() else []


def check_single_package_manager(root: Path) -> list[str]:
    violations = [
        f"{name}: foreign lockfile; this repo uses uv only"
        for name in FOREIGN_LOCKFILES
        if (root / name).exists()
    ]
    if not (root / "uv.lock").is_file():
        violations.append("uv.lock missing")
    return violations


def check_context_budget(root: Path) -> list[str]:
    violations = []
    agents, claude = root / "AGENTS.md", root / "CLAUDE.md"
    if not agents.is_file() or not claude.is_file():
        return ["AGENTS.md and CLAUDE.md must both exist"]
    size = len(agents.read_bytes())
    if size > AGENTS_MAX_BYTES:
        violations.append(
            f"AGENTS.md is {size} bytes, budget is {AGENTS_MAX_BYTES}; move detail behind a pointer"
        )
    claude_text = claude.read_text()
    if len(claude_text.splitlines()) > CLAUDE_MAX_LINES or "@AGENTS.md" not in claude_text:
        violations.append(f"CLAUDE.md must be a pointer: <= {CLAUDE_MAX_LINES} lines and contain @AGENTS.md")
    return violations


def check_agents_pointers(root: Path) -> list[str]:
    if not (root / "AGENTS.md").is_file():
        return ["AGENTS.md missing"]
    text = (root / "AGENTS.md").read_text()
    violations = []
    for token in sorted(set(POINTER.findall(text))):
        if "/" in token and not (root / token).exists():
            violations.append(f"AGENTS.md points to `{token}`, which does not exist")
    phrases = root / "scripts" / "agents-rules.txt"
    if not phrases.is_file():
        return [*violations, "scripts/agents-rules.txt missing"]
    for phrase in filter(None, (line.strip() for line in phrases.read_text().splitlines())):
        if phrase not in text:
            violations.append(f"AGENTS.md lost the rule phrase {phrase!r} listed in scripts/agents-rules.txt")
    return violations


def check_experiments(root: Path) -> list[str]:
    directory = root / "experiments"
    violations = []
    for experiment in (
        sorted(path for path in directory.iterdir() if path.is_dir()) if directory.is_dir() else []
    ):
        name = experiment.name
        if not EXPERIMENT_ID.match(name):
            violations.append(f"experiments/{name}: id must match {EXPERIMENT_ID.pattern}")
            continue
        try:
            table = read_table(experiment / "config.toml")
            is_train = kind_of(table) == KIND_TRAIN
            _ = expand_variants(table) if is_train else parse_script_config(table)
        except (ConfigError, FileNotFoundError, tomllib.TOMLDecodeError) as error:
            violations.append(f"experiments/{name}/config.toml: {error}")
        else:
            if table["experiment"] != name:
                violations.append(f"experiments/{name}/config.toml: experiment != directory")
            if not is_train and not (experiment / "run.py").is_file():
                violations.append(f"experiments/{name}: kind = 'script' needs a run.py")
        readme = experiment / "README.md"
        text = readme.read_text() if readme.is_file() else ""
        violations += [
            f"experiments/{name}/README.md: missing section {s!r}"
            for s in EXPERIMENT_SECTIONS
            if s not in text
        ]
        results = experiment / "results.json"
        if results.is_file():
            payload = json.loads(results.read_text())
            if (
                payload.get("experiment") != name
                or "schema_version" not in payload
                or not payload.get("runs")
            ):
                violations.append(f"experiments/{name}/results.json: not a results file for this experiment")
    return violations


def check_results_immutable(root: Path) -> list[str]:
    head = _git(root, "rev-parse", "--verify", "--quiet", "HEAD")
    if head.returncode != 0:
        return []
    merge_base = _git(root, "merge-base", "master", "HEAD")
    base = merge_base.stdout.strip() if merge_base.returncode == 0 else "HEAD"
    diff = _git(root, "diff", "--name-status", "--no-renames", base, "--", "experiments")
    if diff.returncode != 0:
        return [f"git diff against {base} failed: {diff.stderr.strip()}"]
    violations = []
    for line in filter(None, diff.stdout.splitlines()):
        status, path = line.split("\t", 1)
        if status in ("M", "D") and Path(path).name.startswith("results") and path.endswith(".json"):
            violations.append(
                f"{path}: committed results are immutable ({status}); record a new experiment instead"
            )
    return violations


def check_modules_have_tests(root: Path) -> list[str]:
    package = root / "src" / "llmlab"
    violations = []
    for module in sorted(path for path in package.rglob("*.py") if path.name != "__init__.py"):
        parts = module.relative_to(package).with_suffix("").parts
        test = root / "tests" / f"test_{'_'.join(parts)}.py"
        if not test.is_file():
            violations.append(f"{module.relative_to(root)}: no test file {test.relative_to(root)}")
            continue
        if parts[0] in PARITY_PACKAGES:
            names = re.findall(r"^def (test_\w+)", test.read_text(), flags=re.MULTILINE)
            if not any(marker in name for name in names for marker in PARITY_MARKERS):
                violations.append(
                    f"{test.relative_to(root)}: needs a test named with one of {PARITY_MARKERS}"
                )
    return violations


def _entries(path: Path, table: str, required: dict[str, type]) -> tuple[list[dict], list[str]]:
    if not path.is_file():
        return [], []
    data, violations = _load_toml(path)
    unknown_tables = sorted(set(data) - {table})
    if unknown_tables:
        violations.append(f"{path}: unknown top-level keys {unknown_tables}; expected only [[{table}]]")
    entries = data.get(table, [])
    for index, entry in enumerate(entries):
        for field, kind in required.items():
            if type(entry.get(field)) is not kind:
                violations.append(f"{path}: {table}[{index}].{field} must be a {kind.__name__}")
    return entries, violations


def _paper_violations(path: Path, paper: dict) -> list[str]:
    key = paper.get("key")
    violations = []
    if not any(paper.get(field) for field in ("arxiv", "doi", "url")):
        violations.append(f"{path}: paper {key!r} needs arxiv, doi or url")
    if "arxiv" in paper and not ARXIV_ID.match(str(paper["arxiv"])):
        violations.append(f"{path}: paper {key!r} has malformed arxiv id {paper['arxiv']!r}")
    if paper.get("kind") not in PAPER_KINDS:
        violations.append(f"{path}: paper {key!r} kind must be one of {PAPER_KINDS}")
    if paper.get("priority") not in (1, 2, 3):
        violations.append(f"{path}: paper {key!r} priority must be 1, 2 or 3")
    return violations


def collect_references(root: Path) -> tuple[dict[str, dict], dict[str, dict], list[str]]:
    papers: dict[str, dict] = {}
    repos: dict[str, dict] = {}
    violations: list[str] = []
    paper_fields = {
        "key": str,
        "title": str,
        "authors": list,
        "year": int,
        "kind": str,
        "priority": int,
        "why": str,
    }
    repo_fields = {"key": str, "url": str, "license": str, "openness": list, "why": str}
    for axis in _axis_dirs(root):
        entries, problems = _entries(axis / "papers.toml", "paper", paper_fields)
        violations += problems
        for paper in entries:
            violations += _paper_violations(axis / "papers.toml", paper)
            papers.setdefault(str(paper.get("key")), {**paper, "axis": axis.name})
        entries, problems = _entries(axis / "repos.toml", "repo", repo_fields)
        violations += problems
        for repo in entries:
            if not set(repo.get("openness", [])) <= set(REPO_OPENNESS):
                violations.append(
                    f"{axis / 'repos.toml'}: repo {repo.get('key')!r} openness must be within {REPO_OPENNESS}"
                )
            repos.setdefault(str(repo.get("key")), {**repo, "axis": axis.name})
    return papers, repos, violations


def _duplicate_keys(root: Path) -> list[str]:
    seen: dict[str, str] = {}
    violations = []
    for axis in _axis_dirs(root):
        for name, table in (("papers.toml", "paper"), ("repos.toml", "repo")):
            path = axis / name
            if not path.is_file():
                continue
            for entry in _load_toml(path)[0].get(table, []):
                key = str(entry.get("key"))
                if not REF_KEY.match(key):
                    violations.append(f"{path}: key {key!r} must match {REF_KEY.pattern}")
                if key in seen:
                    violations.append(f"{path}: key {key!r} already defined in {seen[key]}")
                seen.setdefault(key, str(path))
    return violations


def check_references(root: Path) -> list[str]:
    papers, repos, violations = collect_references(root)
    violations += _duplicate_keys(root)
    known = set(papers) | set(repos)
    research = root / "research"
    for document in sorted(research.rglob("*.md")) if research.is_dir() else []:
        if document.name == "brief.original.md":
            continue
        for key in sorted(set(CITATION.findall(document.read_text()))):
            if key not in known:
                violations.append(
                    f"{document.relative_to(root)}: cites [@{key}], which is in no papers.toml or repos.toml"
                )
    for axis in _axis_dirs(root):
        if not AXIS_DIR.match(axis.name):
            violations.append(f"research/axes/{axis.name}: directory must match {AXIS_DIR.pattern}")
        violations += [
            f"research/axes/{axis.name}: missing {name}" for name in AXIS_FILES if not (axis / name).is_file()
        ]
        readme = axis / "README.md"
        text = readme.read_text() if readme.is_file() else ""
        sections = POLICY_SECTIONS if (axis / CLAIMS_NAME).is_file() else AXIS_SECTIONS
        violations += [
            f"research/axes/{axis.name}/README.md: missing section {s!r}" for s in sections if s not in text
        ]
        violations += _backlog_violations(axis / "backlog.toml")
        violations += _claim_violations(axis / CLAIMS_NAME)
    return violations


def _backlog_violations(path: Path) -> list[str]:
    fields = {
        "id": str,
        "hypothesis": str,
        "tier": int,
        "parameters": int,
        "tokens": int,
        "memory_gb": float,
        "wall_hours": float,
        "cost_usd": float,
        "metric": str,
        "does_not_show": str,
    }
    entries, violations = _entries(path, "experiment", fields)
    for entry in entries:
        identifier = str(entry.get("id"))
        if not EXPERIMENT_ID.match(identifier):
            violations.append(f"{path}: experiment id {identifier!r} must match {EXPERIMENT_ID.pattern}")
        if type(entry.get("tier")) is int and not 0 <= entry["tier"] <= TIER_MAX:
            violations.append(f"{path}: experiment {identifier!r} tier outside [0, {TIER_MAX}]")
    return violations


def _is_primary(url: str) -> bool:
    host = urlparse(url).hostname or ""
    return any(host == suffix or host.endswith(f".{suffix}") for suffix in PRIMARY_HOST_SUFFIXES)


def _claim_violations(path: Path) -> list[str]:
    fields = {"id": str, "claim": str, "status": str, "sources": list, "retrieved": str}
    entries, violations = _entries(path, "claim", fields)
    for entry in entries:
        identifier, status, sources = entry.get("id"), entry.get("status"), entry.get("sources", [])
        if status not in CLAIM_STATUSES:
            violations.append(f"{path}: claim {identifier!r} status must be one of {CLAIM_STATUSES}")
        if status == "confirmed" and not any(_is_primary(str(source)) for source in sources):
            violations.append(f"{path}: claim {identifier!r} is 'confirmed' without a primary-source URL")
        if status in ("confirmed", "reported") and not sources:
            violations.append(f"{path}: claim {identifier!r} needs at least one source")
    return violations


def check_references_verified(root: Path) -> list[str]:
    papers, repos, _ = collect_references(root)
    records: dict[str, dict] = {}
    violations = []
    for axis in _axis_dirs(root):
        path = axis / VERIFIED_NAME
        if path.is_file():
            records.update(json.loads(path.read_text()))
    for key in sorted(set(records) - set(papers) - set(repos)):
        violations.append(f"{VERIFIED_NAME}: record for unknown key {key!r}; rerun scripts/verify-refs")
    research = root / "research"
    cited = set()
    for document in sorted(research.rglob("*.md")) if research.is_dir() else []:
        cited |= (
            set(CITATION.findall(document.read_text())) if document.name != "brief.original.md" else set()
        )
    for key in sorted(cited & (set(papers) | set(repos))):
        status = records.get(key, {}).get("status")
        if status is None:
            violations.append(f"[@{key}] is cited but never resolved; run scripts/verify-refs")
        elif status in REJECTED_STATUSES:
            violations.append(f"[@{key}] is cited but its reference is {status}; fix or remove it")
    return violations


def check_doc_freshness(root: Path) -> list[str]:
    violations = []
    docs = root / "docs"
    for document in sorted(docs.glob("*.md")) if docs.is_dir() else []:
        text = document.read_text()
        covers = re.search(r"<!--\s*doc-covers:\s*(.*?)\s*-->", text)
        verified = re.search(r"<!--\s*doc-verified:\s*([0-9a-f]{7,40})\s*-->", text)
        name = f"docs/{document.name}"
        if covers is None:
            violations.append(f"{name}: missing <!-- doc-covers: ... --> marker")
            continue
        paths = [part.strip() for part in covers.group(1).split(",") if part.strip()]
        if paths == ["none"]:
            continue
        violations += [
            f"{name}: doc-covers path {path!r} does not exist" for path in paths if not (root / path).exists()
        ]
        if (
            verified is None
            or _git(root, "cat-file", "-e", f"{verified.group(1)}^{{commit}}").returncode != 0
        ):
            violations.append(f"{name}: doc-verified must name a commit that exists")
            continue
        count = _git(root, "rev-list", "--count", f"{verified.group(1)}..HEAD", "--", *paths)
        drift = int(count.stdout.strip() or 0)
        if drift >= DOC_STALE_AT and STALE_BANNER not in text:
            violations.append(
                f"{name}: stale ({drift} commits on covered paths) without the {STALE_BANNER} banner"
            )
    return violations


def check_skills(root: Path) -> list[str]:
    violations = []
    skills = root / "skills"
    for mirror in SKILL_MIRRORS:
        path = root / mirror
        if not path.is_symlink() or path.resolve() != skills.resolve():
            violations.append(f"{mirror} must be a symlink to skills/")
    for skill in sorted(path for path in skills.iterdir() if path.is_dir()) if skills.is_dir() else []:
        document = skill / "SKILL.md"
        text = document.read_text() if document.is_file() else ""
        where = f"skills/{skill.name}/SKILL.md"
        requirements = {
            f"frontmatter name: {skill.name}": f"name: {skill.name}\n" in text,
            "positive trigger 'Use when'": "Use when" in text,
            "negative trigger 'Do not use'": "Do not use" in text,
            "section '## Preconditions' with a 'stop and report' hard stop": "## Preconditions" in text
            and "stop and report" in text,
            "section '## Verification'": "## Verification" in text,
        }
        violations += [f"{where}: missing {label}" for label, present in requirements.items() if not present]
    return violations


def check_rule_registry(root: Path) -> list[str]:
    registry = root / "docs" / "agent-rules.md"
    if not registry.is_file():
        return ["docs/agent-rules.md missing"]
    rows = [match for line in registry.read_text().splitlines() if (match := RULE_ROW.match(line))]
    violations = []
    enforced = 0
    listed_checks = set()
    for row in rows:
        rule, executor, status = row.group(1), row.group(3), row.group(4)
        references = EXECUTOR_REF.findall(executor)
        if status == "advisory":
            continue
        enforced += 1
        if not references:
            violations.append(f"{rule}: enforced but names no executor (`check:`, `test:` or `script:`)")
        for kind, target in references:
            if kind == "check":
                listed_checks.add(target)
                if target not in CHECKS:
                    violations.append(
                        f"{rule}: executor check:{target} is not registered in tools/repo_checks.py"
                    )
            elif kind == "test":
                path, _, name = target.partition("::")
                if not (root / path).is_file() or f"def {name}(" not in (root / path).read_text():
                    violations.append(f"{rule}: executor test:{target} does not exist")
            elif not (root / target).is_file():
                violations.append(f"{rule}: executor script:{target} does not exist")
    for check in sorted(set(CHECKS) - listed_checks):
        violations.append(f"check {check!r} is registered but no rule in docs/agent-rules.md names it")
    if not rows or enforced / len(rows) < ENFORCED_MIN_RATIO:
        violations.append(f"enforced rules are {enforced}/{len(rows)}, below {ENFORCED_MIN_RATIO:.0%}")
    return violations


CHECKS: dict[str, Callable[[Path], list[str]]] = {
    "single-package-manager": check_single_package_manager,
    "context-budget": check_context_budget,
    "agents-pointers": check_agents_pointers,
    "experiments": check_experiments,
    "results-immutable": check_results_immutable,
    "modules-have-tests": check_modules_have_tests,
    "references": check_references,
    "references-verified": check_references_verified,
    "doc-freshness": check_doc_freshness,
    "skills": check_skills,
    "rule-registry": check_rule_registry,
}


def main(argv: list[str]) -> int:
    root = Path(__file__).resolve().parent.parent
    unknown = sorted(set(argv) - set(CHECKS))
    if unknown:
        print(f"unknown check(s) {unknown}; known: {sorted(CHECKS)}")
        return 2
    failed = 0
    for name in argv or list(CHECKS):
        violations = CHECKS[name](root)
        failed += len(violations)
        print(f"{'ok  ' if not violations else 'FAIL'} {name}")
        for violation in violations:
            print(f"     - {violation}")
    print(f"{failed} violation(s)")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
