"""Resolve every reference against its registry and record the outcome in `refs.verified.json` per axis.

Statuses: `verified` (identifier resolves, title matches), `mismatch`, `not_found`, `manual` (URL only).
A failed request is an error, never a `not_found`.
"""

from __future__ import annotations

import difflib
import json
import os
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ElementTree
from datetime import UTC, datetime
from pathlib import Path

from tools.repo_checks import REJECTED_STATUSES, VERIFIED_NAME, collect_references

USER_AGENT = "llmlab-verify-refs/0.1"
REQUEST_TIMEOUT_SECONDS = 60
ARXIV_API = "https://export.arxiv.org/api/query"
ARXIV_BATCH_SIZE = 40
ARXIV_MAX_REQUESTS = 10
ARXIV_PAUSE_SECONDS = 3.0
CROSSREF_API = "https://api.crossref.org/works/"
CROSSREF_MAX_REQUESTS = 40
GITHUB_API = "https://api.github.com/repos/"
GITHUB_MAX_REQUESTS = 50
GITHUB_TOKEN_ENV = "LLMLAB_GITHUB_TOKEN"
TITLE_MATCH_MIN = 0.9
ATOM = "{http://www.w3.org/2005/Atom}"
GITHUB_REPO = re.compile(r"^https://github\.com/([\w.-]+)/([\w.-]+?)(?:\.git)?/?$")


class VerificationBlocked(RuntimeError):
    pass


def normalise_title(title: str) -> str:
    return " ".join(re.sub(r"[^a-z0-9]+", " ", title.lower()).split())


def titles_match(declared: str, resolved: str) -> bool:
    ratio = difflib.SequenceMatcher(None, normalise_title(declared), normalise_title(resolved)).ratio()
    return ratio >= TITLE_MATCH_MIN


def batches(items: list[str], size: int, max_batches: int) -> list[list[str]]:
    chunks = [items[start : start + size] for start in range(0, len(items), size)]
    if len(chunks) > max_batches:
        raise VerificationBlocked(
            f"{len(items)} identifiers need {len(chunks)} requests, bound is {max_batches}"
        )
    return chunks


def parse_arxiv_feed(xml_text: str) -> dict[str, str]:
    titles = {}
    for entry in ElementTree.fromstring(xml_text).iter(f"{ATOM}entry"):
        identifier = (entry.findtext(f"{ATOM}id") or "").rsplit("/abs/", 1)[-1]
        title = entry.findtext(f"{ATOM}title") or ""
        if identifier and "/abs/" in (entry.findtext(f"{ATOM}id") or ""):
            titles[re.sub(r"v\d+$", "", identifier)] = " ".join(title.split())
    return titles


def _get(url: str) -> tuple[int, str]:
    headers = {"User-Agent": USER_AGENT, "Accept": "*/*"}
    token = os.environ.get(GITHUB_TOKEN_ENV)
    if token and url.startswith(GITHUB_API):
        headers["Authorization"] = f"Bearer {token}"
    request = urllib.request.Request(url, headers=headers)
    try:
        with urllib.request.urlopen(request, timeout=REQUEST_TIMEOUT_SECONDS) as response:
            return response.status, response.read().decode("utf-8", errors="replace")
    except urllib.error.HTTPError as error:
        if error.code == 404:
            return 404, ""
        raise VerificationBlocked(
            f"{url}: HTTP {error.code}; resolver unavailable, report blocked"
        ) from error
    except (urllib.error.URLError, TimeoutError) as error:
        raise VerificationBlocked(f"{url}: {error}; resolver unavailable, report blocked") from error


def resolve_arxiv(identifiers: list[str]) -> dict[str, str]:
    resolved: dict[str, str] = {}
    for index, chunk in enumerate(batches(identifiers, ARXIV_BATCH_SIZE, ARXIV_MAX_REQUESTS)):
        if index:
            time.sleep(ARXIV_PAUSE_SECONDS)
        query = urllib.parse.urlencode({"id_list": ",".join(chunk), "max_results": len(chunk)})
        _, body = _get(f"{ARXIV_API}?{query}")
        resolved.update(parse_arxiv_feed(body))
    return resolved


def resolve_doi(doi: str) -> str | None:
    status, body = _get(CROSSREF_API + urllib.parse.quote(doi, safe="/"))
    if status == 404:
        return None
    titles = json.loads(body)["message"].get("title", [])
    return titles[0] if titles else None


def resolve_github(owner: str, name: str) -> dict | None:
    status, body = _get(f"{GITHUB_API}{owner}/{name}")
    return None if status == 404 else json.loads(body)


def _record(status: str, identifier: str, title: str, resolved: str | None, now: str) -> dict:
    return {
        "status": status,
        "identifier": identifier,
        "title": title,
        "resolved": resolved,
        "checked_at": now,
    }


def _judge(identifier: str, title: str, resolved: str | None, now: str) -> dict:
    if resolved is None:
        return _record("not_found", identifier, title, None, now)
    return _record(
        "verified" if titles_match(title, resolved) else "mismatch", identifier, title, resolved, now
    )


def _is_current(previous: dict | None, identifier: str, title: str) -> bool:
    return (
        previous is not None
        and previous.get("status") in ("verified", "manual")
        and previous.get("identifier") == identifier
        and previous.get("title") == title
    )


def verify(root: Path) -> tuple[dict[str, dict[str, dict]], str | None]:
    papers, repos, problems = collect_references(root)
    if problems:
        raise VerificationBlocked("fix the reference files first: " + "; ".join(problems[:5]))
    now = datetime.now(UTC).isoformat(timespec="seconds")
    axes = root / "research" / "axes"
    previous: dict[str, dict] = {}
    for path in axes.glob(f"*/{VERIFIED_NAME}"):
        previous.update(json.loads(path.read_text()))
    outcome: dict[str, dict[str, dict]] = {}
    pending_arxiv: dict[str, tuple[str, dict]] = {}
    pending_doi: list[tuple[str, dict]] = []
    pending_github: list[tuple[str, dict, str, str]] = []

    def keep(key: str, entry: dict, record: dict) -> None:
        outcome.setdefault(entry["axis"], {})[key] = record

    for key, paper in papers.items():
        identifier = (
            f"arxiv:{paper['arxiv']}"
            if paper.get("arxiv")
            else f"doi:{paper['doi']}"
            if paper.get("doi")
            else f"url:{paper['url']}"
        )
        if _is_current(previous.get(key), identifier, paper["title"]):
            keep(key, paper, previous[key])
        elif paper.get("arxiv"):
            pending_arxiv[key] = (identifier, paper)
        elif paper.get("doi"):
            pending_doi.append((key, paper))
        else:
            keep(key, paper, _record("manual", identifier, paper["title"], None, now))
    for key, repo in repos.items():
        identifier = f"url:{repo['url']}"
        match = GITHUB_REPO.match(repo["url"])
        if _is_current(previous.get(key), identifier, repo["url"]):
            keep(key, repo, previous[key])
        elif match:
            pending_github.append((key, repo, match.group(1), match.group(2)))
        else:
            keep(key, repo, _record("manual", identifier, repo["url"], None, now))

    if len(pending_doi) > CROSSREF_MAX_REQUESTS or len(pending_github) > GITHUB_MAX_REQUESTS:
        raise VerificationBlocked(
            f"{len(pending_doi)} DOIs (bound {CROSSREF_MAX_REQUESTS}) and {len(pending_github)} repositories "
            f"(bound {GITHUB_MAX_REQUESTS}) to resolve; split the run"
        )
    try:
        arxiv_titles = resolve_arxiv(sorted({paper["arxiv"] for _, paper in pending_arxiv.values()}))
        for key, (identifier, paper) in pending_arxiv.items():
            keep(key, paper, _judge(identifier, paper["title"], arxiv_titles.get(paper["arxiv"]), now))
        for key, paper in pending_doi:
            keep(key, paper, _judge(f"doi:{paper['doi']}", paper["title"], resolve_doi(paper["doi"]), now))
        for key, repo, owner, name in pending_github:
            found = resolve_github(owner, name)
            status = "not_found" if found is None else "verified"
            record = _record(status, f"url:{repo['url']}", repo["url"], None, now)
            if found is not None:
                record["resolved"] = found.get("full_name")
                record["resolved_license"] = (found.get("license") or {}).get("spdx_id")
                record["declared_license"] = repo["license"]
            keep(key, repo, record)
    except VerificationBlocked as error:
        resolved = sum(len(records) for records in outcome.values())
        return outcome, f"{error} ({resolved} of {len(papers) + len(repos)} references recorded; rerun later)"
    return outcome, None


def main() -> int:
    root = Path(__file__).resolve().parent.parent
    try:
        outcome, blocked = verify(root)
    except VerificationBlocked as error:
        print(f"blocked: {error}", file=sys.stderr)
        return 2
    rejected = 0
    totals: dict[str, int] = {}
    for axis in sorted(path.name for path in (root / "research" / "axes").iterdir() if path.is_dir()):
        records = outcome.get(axis, {})
        path = root / "research" / "axes" / axis / VERIFIED_NAME
        path.write_text(json.dumps(dict(sorted(records.items())), indent=2) + "\n")
        counts: dict[str, int] = {}
        for key, record in sorted(records.items()):
            counts[record["status"]] = counts.get(record["status"], 0) + 1
            totals[record["status"]] = totals.get(record["status"], 0) + 1
            if record["status"] in REJECTED_STATUSES:
                rejected += 1
                print(
                    f"  {record['status']:9} {axis}: {key} ({record['identifier']}) "
                    f"resolved={record['resolved']!r}"
                )
            declared, resolved = record.get("declared_license"), record.get("resolved_license")
            if resolved and resolved != "NOASSERTION" and declared != resolved:
                print(f"  licence   {axis}: {key} declares {declared!r}, repository reports {resolved!r}")
        print(f"{axis}: {counts}")
    print(f"total: {totals}; rejected: {rejected}")
    if blocked:
        print(f"blocked: {blocked}", file=sys.stderr)
        return 2
    return 1 if rejected else 0


if __name__ == "__main__":
    sys.exit(main())
