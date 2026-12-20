from __future__ import annotations

from tools.test_changed import mapped_test, select_tests

EXISTING = {
    "src/llmlab/train.py",
    "src/llmlab/models/gpt.py",
    "src/llmlab/models/new.py",
    "tools/repo_checks.py",
    "tests/test_train.py",
    "tests/test_models_gpt.py",
    "tests/test_repo_checks.py",
    "docs/COMPUTE.md",
}


def test_core_module_maps_to_its_test_file():
    assert mapped_test("src/llmlab/models/gpt.py") == "tests/test_models_gpt.py"
    assert mapped_test("src/llmlab/train.py") == "tests/test_train.py"
    assert mapped_test("tools/repo_checks.py") == "tests/test_repo_checks.py"
    assert mapped_test("tests/test_train.py") == "tests/test_train.py"


def test_non_code_files_map_to_nothing():
    assert mapped_test("docs/COMPUTE.md") is None
    assert mapped_test("src/llmlab/models/__init__.py") is None
    assert mapped_test("experiments/core-x/config.toml") is None


def test_only_tests_of_changed_modules_are_selected():
    selection = select_tests(["src/llmlab/train.py", "docs/COMPUTE.md"], EXISTING)
    assert selection.targets == ("tests/test_train.py",)
    assert not selection.full_suite and not selection.unmapped


def test_changed_module_without_a_test_file_is_reported_not_skipped():
    selection = select_tests(["src/llmlab/models/new.py"], EXISTING)
    assert selection.unmapped == ("src/llmlab/models/new.py",)
    assert selection.targets == ()


def test_dependency_or_fixture_change_runs_the_full_suite():
    for trigger in ("uv.lock", "pyproject.toml", "tests/conftest.py", "src/llmlab/__init__.py"):
        assert select_tests([trigger], EXISTING).full_suite, trigger


def test_deleted_file_selects_nothing():
    assert select_tests(["src/llmlab/gone.py"], EXISTING).targets == ()
