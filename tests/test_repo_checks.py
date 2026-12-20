from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest

from tests.conftest import REPO_ROOT, TINY_TABLE, toml_dump
from tools import repo_checks
from tools.repo_checks import AGENTS_MAX_BYTES, AXIS_SECTIONS, EXPERIMENT_SECTIONS, VERIFIED_NAME

PAPER = """
[[paper]]
key = "vaswani2017attention"
title = "Attention Is All You Need"
authors = ["Vaswani"]
year = 2017
arxiv = "1706.03762"
kind = "foundational"
priority = 1
why = "The architecture every later experiment varies."
"""


def write(path: Path, text: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    return path


def make_axis(root: Path, name: str, readme: str, papers: str = PAPER) -> Path:
    axis = root / "research" / "axes" / name
    write(axis / "README.md", "\n".join(AXIS_SECTIONS) + "\n" + readme)
    write(axis / "papers.toml", papers)
    write(axis / "repos.toml", "# none\n")
    write(axis / "backlog.toml", "# none\n")
    return axis


def git(root: Path, *args: str) -> None:
    identity = ["-c", "user.name=test", "-c", "user.email=test@example.invalid", "-c", "commit.gpgsign=false"]
    subprocess.run(
        ["git", "-C", str(root), *identity, *args],
        check=True,
        capture_output=True,
        timeout=30,
        env=repo_checks.git_environment(),
    )


def test_git_started_from_a_hook_acts_on_the_directory_it_is_given_not_on_the_hooks_repository(
    tmp_path, monkeypatch
):
    hooked, other = tmp_path / "hooked", tmp_path / "other"
    hooked.mkdir()
    other.mkdir()
    git(hooked, "init", "-q", "-b", "master")
    config_before = (hooked / ".git" / "config").read_text()
    monkeypatch.setenv("GIT_DIR", str(hooked / ".git"))
    monkeypatch.setenv("GIT_INDEX_FILE", str(hooked / ".git" / "index"))
    git(other, "init", "-q", "-b", "master")
    assert (other / ".git").is_dir(), "init must create a repository where it was told to"
    assert (hooked / ".git" / "config").read_text() == config_before, "the hook's repository was rewritten"
    assert repo_checks._git(other, "rev-parse", "--git-dir").stdout.strip() == ".git"


@pytest.mark.parametrize(
    "check",
    [
        "single-package-manager",
        "context-budget",
        "agents-pointers",
        "modules-have-tests",
        "skills",
        "rule-registry",
    ],
)
def test_this_repository_satisfies_its_own_structural_rules(check):
    assert repo_checks.CHECKS[check](REPO_ROOT) == []


def test_foreign_lockfile_is_a_violation(tmp_path):
    write(tmp_path / "uv.lock", "")
    assert repo_checks.check_single_package_manager(tmp_path) == []
    write(tmp_path / "requirements.txt", "torch\n")
    assert "requirements.txt" in repo_checks.check_single_package_manager(tmp_path)[0]


def test_agents_file_over_budget_is_a_violation(tmp_path):
    write(tmp_path / "CLAUDE.md", "@AGENTS.md\n")
    write(tmp_path / "AGENTS.md", "x" * AGENTS_MAX_BYTES)
    assert repo_checks.check_context_budget(tmp_path) == []
    write(tmp_path / "AGENTS.md", "x" * (AGENTS_MAX_BYTES + 1))
    assert "budget" in repo_checks.check_context_budget(tmp_path)[0]


def test_claude_file_with_its_own_rules_is_a_violation(tmp_path):
    write(tmp_path / "AGENTS.md", "rules\n")
    write(tmp_path / "CLAUDE.md", "\n".join(f"rule {n}" for n in range(20)))
    assert "pointer" in repo_checks.check_context_budget(tmp_path)[0]


def test_dangling_pointer_and_lost_rule_phrase_are_violations(tmp_path):
    write(tmp_path / "docs" / "REAL.md", "")
    write(tmp_path / "scripts" / "agents-rules.txt", "Results are written once\n")
    write(tmp_path / "AGENTS.md", "Read `docs/REAL.md`. Results are written once. Use `uv` only.\n")
    assert repo_checks.check_agents_pointers(tmp_path) == []
    write(tmp_path / "AGENTS.md", "Read `docs/GONE.md`.\n")
    violations = repo_checks.check_agents_pointers(tmp_path)
    assert any("docs/GONE.md" in violation for violation in violations)
    assert any("Results are written once" in violation for violation in violations)


def test_experiment_without_required_sections_or_with_a_counter_id_is_a_violation(tmp_path):
    good = tmp_path / "experiments" / "core-unit-test"
    write(good / "config.toml", toml_dump(TINY_TABLE))
    write(good / "README.md", "\n".join(EXPERIMENT_SECTIONS))
    assert repo_checks.check_experiments(tmp_path) == []
    write(good / "README.md", "\n".join(EXPERIMENT_SECTIONS[:-2]))
    write(tmp_path / "experiments" / "0002-next" / "README.md", "")
    violations = repo_checks.check_experiments(tmp_path)
    assert any("## Does not show" in violation for violation in violations)
    assert any("0002-next" in violation and "must match" in violation for violation in violations)


def test_committed_results_cannot_be_modified_or_deleted(tmp_path):
    git(tmp_path, "init", "-q", "-b", "master")
    results = write(tmp_path / "experiments" / "core-a" / "results.json", "{}\n")
    git(tmp_path, "add", ".")
    git(tmp_path, "commit", "-q", "-m", "result")
    assert repo_checks.check_results_immutable(tmp_path) == []
    results.write_text('{"edited": true}\n')
    assert "immutable (M)" in repo_checks.check_results_immutable(tmp_path)[0]
    results.unlink()
    assert "immutable (D)" in repo_checks.check_results_immutable(tmp_path)[0]


def test_model_module_without_a_parity_test_is_a_violation(tmp_path):
    write(tmp_path / "src" / "llmlab" / "models" / "rnn.py", "")
    assert "no test file" in repo_checks.check_modules_have_tests(tmp_path)[0]
    write(tmp_path / "tests" / "test_models_rnn.py", "def test_shapes():\n    pass\n")
    assert "parity" in repo_checks.check_modules_have_tests(tmp_path)[0]
    write(tmp_path / "tests" / "test_models_rnn.py", "def test_parity_with_torch_rnn():\n    pass\n")
    assert repo_checks.check_modules_have_tests(tmp_path) == []


def test_citation_of_an_undefined_key_is_a_violation(tmp_path):
    make_axis(
        tmp_path, "03-architectures", "Attention [@vaswani2017attention] and a ghost [@ghost2099paper].\n"
    )
    violations = repo_checks.check_references(tmp_path)
    assert len(violations) == 1 and "[@ghost2099paper]" in violations[0]


def test_citation_of_a_key_defined_in_another_axis_is_accepted(tmp_path):
    make_axis(tmp_path, "03-architectures", "")
    make_axis(tmp_path, "04-optimizers", "As in [@vaswani2017attention].\n", papers="# none\n")
    assert repo_checks.check_references(tmp_path) == []


def test_duplicate_key_and_malformed_arxiv_id_are_violations(tmp_path):
    make_axis(tmp_path, "03-architectures", "")
    make_axis(tmp_path, "04-optimizers", "", papers=PAPER.replace("1706.03762", "arXiv:1706"))
    violations = repo_checks.check_references(tmp_path)
    assert any("already defined" in violation for violation in violations)
    assert any("malformed arxiv id" in violation for violation in violations)


def claims(status: str, source: str) -> str:
    return (
        f'[[claim]]\nid = "c01"\nclaim = "x"\nstatus = "{status}"\n'
        f'sources = ["{source}"]\nretrieved = "2026-12-20"\n'
    )


@pytest.mark.parametrize(
    ("status", "source", "accepted"),
    [
        ("confirmed", "https://www.anthropic.com/news/x", True),
        ("confirmed", "https://support.claude.com/en/articles/1", True),
        ("confirmed", "https://www.lesswrong.com/posts/x", False),
        ("confirmed", "https://evil-anthropic.com/x", False),
        ("confirmed", "https://example.com/?u=anthropic.com", False),
        ("reported", "https://www.lesswrong.com/posts/x", True),
        ("rumour", "https://www.anthropic.com/news/x", False),
    ],
)
def test_a_confirmed_claim_needs_a_primary_source(tmp_path, status, source, accepted):
    path = write(tmp_path / "claims.toml", claims(status, source))
    assert (repo_checks._claim_violations(path) == []) is accepted


def test_cited_reference_must_be_resolved_and_not_rejected(tmp_path):
    axis = make_axis(tmp_path, "03-architectures", "See [@vaswani2017attention].\n")
    assert "never resolved" in repo_checks.check_references_verified(tmp_path)[0]
    write(axis / VERIFIED_NAME, json.dumps({"vaswani2017attention": {"status": "mismatch"}}))
    assert "is mismatch" in repo_checks.check_references_verified(tmp_path)[0]
    write(axis / VERIFIED_NAME, json.dumps({"vaswani2017attention": {"status": "verified"}}))
    assert repo_checks.check_references_verified(tmp_path) == []


def test_doc_without_markers_or_with_an_unknown_commit_is_a_violation(tmp_path):
    git(tmp_path, "init", "-q", "-b", "master")
    write(tmp_path / "src" / "a.py", "")
    git(tmp_path, "add", ".")
    git(tmp_path, "commit", "-q", "-m", "init")
    doc = write(tmp_path / "docs" / "SPEC.md", "# Spec\n")
    assert "missing <!-- doc-covers" in repo_checks.check_doc_freshness(tmp_path)[0]
    doc.write_text("<!-- doc-covers: src/a.py -->\n<!-- doc-verified: deadbeef -->\n")
    assert "doc-verified must name a commit" in repo_checks.check_doc_freshness(tmp_path)[0]
    doc.write_text("<!-- doc-covers: src/gone.py -->\n<!-- doc-verified: HEAD -->\n")
    assert any("does not exist" in violation for violation in repo_checks.check_doc_freshness(tmp_path))
    doc.write_text("<!-- doc-covers: none -->\n")
    assert repo_checks.check_doc_freshness(tmp_path) == []


def test_skill_without_a_hard_stop_or_with_a_copied_mirror_is_a_violation(tmp_path):
    body = "---\nname: demo\n---\nUse when x. Do not use for y.\n## Preconditions\n## Verification\n"
    write(tmp_path / "skills" / "demo" / "SKILL.md", body)
    (tmp_path / ".claude").mkdir()
    (tmp_path / ".agents" / "skills").mkdir(parents=True)
    (tmp_path / ".claude" / "skills").symlink_to("../skills")
    violations = repo_checks.check_skills(tmp_path)
    assert any(".agents/skills must be a symlink" in violation for violation in violations)
    assert any("stop and report" in violation for violation in violations)
    assert not any(".claude/skills" in violation for violation in violations)


def test_enforced_rule_naming_a_missing_executor_is_a_violation(tmp_path):
    rows = [
        f"| R{n} | rule | `check:{name}` | enforced |" for n, name in enumerate(repo_checks.CHECKS, start=1)
    ]
    registry = write(tmp_path / "docs" / "agent-rules.md", "\n".join(rows) + "\n")
    assert repo_checks.check_rule_registry(tmp_path) == []
    registry.write_text(
        "\n".join([*rows, "| R90 | rule | `test:tests/test_x.py::test_gone` | enforced |"]) + "\n"
    )
    assert "test:tests/test_x.py::test_gone does not exist" in repo_checks.check_rule_registry(tmp_path)[0]
    registry.write_text("\n".join([*rows[1:], "| R91 | rule | review | enforced |"]) + "\n")
    violations = repo_checks.check_rule_registry(tmp_path)
    assert any("names no executor" in violation for violation in violations)
    assert any("registered but no rule" in violation for violation in violations)


def test_mostly_advisory_registry_is_a_violation(tmp_path):
    rows = [
        f"| R{n} | rule | `check:{name}` | enforced |" for n, name in enumerate(repo_checks.CHECKS, start=1)
    ]
    advisory = [f"| R{n} | rule | review | advisory |" for n in range(50, 60)]
    write(tmp_path / "docs" / "agent-rules.md", "\n".join([*rows, *advisory]) + "\n")
    assert any("below 80%" in violation for violation in repo_checks.check_rule_registry(tmp_path))
