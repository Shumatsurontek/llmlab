"""Generated view: every paper and repository across axes, by priority, with its verification status."""

from __future__ import annotations

import json
import sys
from pathlib import Path

from tools.repo_checks import VERIFIED_NAME, collect_references

UNRESOLVED = "unresolved"


def paper_rows(papers: dict[str, dict], statuses: dict[str, str]) -> list[str]:
    ordered = sorted(papers.items(), key=lambda item: (item[1]["priority"], item[1]["axis"], item[0]))
    rows = ["| priority | axis | key | title | year | id | status |", "|---|---|---|---|---|---|---|"]
    for key, paper in ordered:
        identifier = paper.get("arxiv") or paper.get("doi") or paper.get("url")
        rows.append(
            f"| {paper['priority']} | {paper['axis']} | {key} | {paper['title']} | {paper['year']} | "
            f"{identifier} | {statuses.get(key, UNRESOLVED)} |"
        )
    return rows


def repo_rows(repos: dict[str, dict], statuses: dict[str, str]) -> list[str]:
    rows = ["| axis | key | url | licence | openness | status |", "|---|---|---|---|---|---|"]
    for key, repo in sorted(repos.items(), key=lambda item: (item[1]["axis"], item[0])):
        rows.append(
            f"| {repo['axis']} | {key} | {repo['url']} | {repo['license']} | "
            f"{', '.join(repo['openness'])} | {statuses.get(key, UNRESOLVED)} |"
        )
    return rows


def load_statuses(root: Path) -> dict[str, str]:
    statuses = {}
    for path in sorted((root / "research" / "axes").glob(f"*/{VERIFIED_NAME}")):
        statuses.update({key: record["status"] for key, record in json.loads(path.read_text()).items()})
    return statuses


def main() -> int:
    root = Path(__file__).resolve().parent.parent
    papers, repos, problems = collect_references(root)
    if problems:
        print("blocked: reference files are invalid; run scripts/check", file=sys.stderr)
        return 2
    statuses = load_statuses(root)
    print(f"## Papers ({len(papers)})\n")
    print("\n".join(paper_rows(papers, statuses)))
    print(f"\n## Repositories ({len(repos)})\n")
    print("\n".join(repo_rows(repos, statuses)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
