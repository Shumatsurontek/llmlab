from __future__ import annotations

import pytest

from tools import verify_refs
from tools.verify_refs import VerificationBlocked, batches, normalise_title, parse_arxiv_feed, titles_match

FEED = """<?xml version="1.0" encoding="UTF-8"?>
<feed xmlns="http://www.w3.org/2005/Atom">
  <title>ArXiv Query</title>
  <entry>
    <id>http://arxiv.org/abs/1706.03762v7</id>
    <title>Attention Is All
  You Need</title>
  </entry>
  <entry>
    <id>http://arxiv.org/abs/cs/0001001v2</id>
    <title>An Old-Style Identifier</title>
  </entry>
  <entry>
    <id>http://arxiv.org/api/errors#incorrect_id_format_for_9999.99999</id>
    <title>Error</title>
  </entry>
</feed>
"""


def test_feed_is_parsed_to_versionless_ids_and_single_line_titles():
    assert parse_arxiv_feed(FEED) == {
        "1706.03762": "Attention Is All You Need",
        "cs/0001001": "An Old-Style Identifier",
    }


def test_error_entries_are_not_mistaken_for_papers():
    assert "9999.99999" not in parse_arxiv_feed(FEED)


def test_titles_match_ignores_case_punctuation_and_spacing():
    assert normalise_title("  Attention is all you need. ") == "attention is all you need"
    assert titles_match(
        "RoFormer: Enhanced Transformer with Rotary Position Embedding",
        "RoFormer: Enhanced Transformer with Rotary\n  Position Embedding",
    )


def test_a_different_paper_under_the_same_id_is_a_mismatch():
    assert not titles_match(
        "Attention Is All You Need", "Neural Machine Translation by Jointly Learning to Align"
    )
    assert not titles_match(
        "Scaling Laws for Neural Language Models", "Scaling Laws for Autoregressive Generative Modeling"
    )


def test_batches_split_identifiers_and_refuse_to_exceed_the_request_bound():
    assert batches(["a", "b", "c"], 2, 2) == [["a", "b"], ["c"]]
    assert batches([], 2, 2) == []
    with pytest.raises(VerificationBlocked, match="bound is 1"):
        batches(["a", "b", "c"], 2, 1)


def test_a_rate_limited_registry_keeps_what_was_resolved_and_reports_blocked(tmp_path, monkeypatch):
    axis = tmp_path / "research" / "axes" / "03-architectures"
    axis.mkdir(parents=True)
    (axis / "papers.toml").write_text(
        '[[paper]]\nkey = "vaswani2017attention"\ntitle = "Attention Is All You Need"\n'
        'authors = ["Vaswani"]\nyear = 2017\narxiv = "1706.03762"\nkind = "foundational"\n'
        'priority = 1\nwhy = "x"\n'
    )
    (axis / "repos.toml").write_text(
        '[[repo]]\nkey = "nanogpt"\nurl = "https://github.com/karpathy/nanoGPT"\n'
        'license = "MIT"\nopenness = ["code"]\nwhy = "x"\n'
    )

    def rate_limited(owner: str, name: str) -> dict:
        raise verify_refs.VerificationBlocked("HTTP 403")

    monkeypatch.setattr(verify_refs, "resolve_arxiv", lambda ids: {"1706.03762": "Attention Is All You Need"})
    monkeypatch.setattr(verify_refs, "resolve_github", rate_limited)
    outcome, blocked = verify_refs.verify(tmp_path)
    assert outcome == {
        "03-architectures": {"vaswani2017attention": outcome["03-architectures"]["vaswani2017attention"]}
    }
    assert outcome["03-architectures"]["vaswani2017attention"]["status"] == "verified"
    assert blocked is not None and "1 of 2 references recorded" in blocked


def test_a_resolved_repository_records_the_licence_the_registry_reports(tmp_path, monkeypatch):
    axis = tmp_path / "research" / "axes" / "08-open-ecosystem"
    axis.mkdir(parents=True)
    (axis / "papers.toml").write_text("# none\n")
    (axis / "repos.toml").write_text(
        '[[repo]]\nkey = "nanogpt"\nurl = "https://github.com/karpathy/nanoGPT"\n'
        'license = "Apache-2.0"\nopenness = ["code"]\nwhy = "x"\n'
    )
    found = {"full_name": "karpathy/nanoGPT", "license": {"spdx_id": "MIT"}}
    monkeypatch.setattr(verify_refs, "resolve_arxiv", lambda ids: {})
    monkeypatch.setattr(verify_refs, "resolve_github", lambda owner, name: found)
    outcome, blocked = verify_refs.verify(tmp_path)
    record = outcome["08-open-ecosystem"]["nanogpt"]
    assert blocked is None
    assert (record["status"], record["declared_license"], record["resolved_license"]) == (
        "verified",
        "Apache-2.0",
        "MIT",
    )
