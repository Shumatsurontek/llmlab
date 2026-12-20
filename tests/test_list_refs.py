from __future__ import annotations

from tools.list_refs import UNRESOLVED, paper_rows, repo_rows

PAPERS = {
    "b2020second": {
        "priority": 2,
        "axis": "05-scaling-laws",
        "title": "Second",
        "year": 2020,
        "arxiv": "2001.00001",
    },
    "a2017first": {
        "priority": 1,
        "axis": "03-architectures",
        "title": "First",
        "year": 2017,
        "doi": "10.1/x",
    },
}
REPOS = {
    "nanogpt": {
        "axis": "08-open-ecosystem",
        "url": "https://github.com/karpathy/nanoGPT",
        "license": "MIT",
        "openness": ["code", "training-code"],
    }
}


def test_papers_are_ordered_by_priority_and_show_their_status():
    rows = paper_rows(PAPERS, {"a2017first": "verified"})
    assert rows[2] == "| 1 | 03-architectures | a2017first | First | 2017 | 10.1/x | verified |"
    assert rows[3].endswith(f"| 2001.00001 | {UNRESOLVED} |")


def test_repositories_show_licence_and_openness():
    rows = repo_rows(REPOS, {"nanogpt": "verified"})
    assert rows[2] == (
        "| 08-open-ecosystem | nanogpt | https://github.com/karpathy/nanoGPT | MIT | "
        "code, training-code | verified |"
    )
