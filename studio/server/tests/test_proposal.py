"""A proposal fits what the person's limit still pays for, and says nothing that the measures contradict."""

import pytest
from studio.db import dumps, now
from studio.errors import Refused
from studio.limits import CLAUDE_LIMIT_USD
from studio.pipeline.writing import affordable

from studio import advice, engine, measure, pilot

SONNET = "claude-sonnet-5-6"

REAL = pilot.Gap(named=("harder test", "main test"), certain=True, fact="harder: real")
CHANCE = pilot.Gap(named=("harder test", "main test"), certain=False, fact="harder: chance")
GENERAL = pilot.Gap(named=("general",), certain=False, fact="general: chance")


@pytest.mark.parametrize(
    ("text", "gaps", "said"),
    [
        (
            "General questions fell from 76% to 71%, so some abilities were lost.",
            [REAL, GENERAL],
            ["general: chance"],
        ),
        ("General questions went from 76% to 71%. That fall could be chance.", [REAL, GENERAL], []),
        ("General questions show no fall: 74% against 73%.", [REAL, GENERAL], []),
        ("Main test: a tie. Kept step 195. Validation loss rose afterwards.", [CHANCE, GENERAL], []),
        ("The trained model beats the best prompt by 32 points.", [REAL, GENERAL], []),
        ("The trained model beats the best prompt by 3 points.", [CHANCE, GENERAL], ["harder: chance"]),
        ("Main test: 54% against 56%. It is too close to call.", [CHANCE, GENERAL], []),
        ("Main test: 63% against 31%. It is too close to call.", [REAL, GENERAL], ["harder: real"]),
        (
            "On the main test it is ahead. General questions fell.",
            [CHANCE, GENERAL],
            ["harder: chance", "general: chance"],
        ),
    ],
)
def test_a_text_that_contradicts_a_verdict_is_corrected(text, gaps, said):
    assert pilot.overclaims(text, gaps, start=gaps[0]) == said


def test_a_gap_is_worded_by_the_rule_and_not_by_its_size():
    assert measure.verdict(-0.05, certain=False) == "The gap of 5 points could be chance"
    assert "behind by 9 points, and the gap is real" in measure.verdict(-0.09, certain=True)


def test_the_limit_of_a_real_gap_never_reads_as_zero():
    said = {
        -0.0025: "0.3 points",
        0.0042: "0.4 points",
        0.0004: "0.04 points",
        0.01: "1 point",
        0.0: "0 points",
    }
    assert {share: measure.points(share) for share in said} == said
    assert advice._likely(-0.162, -0.0025) == "The true gap is likely between 0.3 and 16 points."
    assert advice._likely(-0.162, 0.0042).endswith("between 16 points behind and 0.4 points ahead.")


def proposed(studio, *, asked: int, spent: float, same: bool = True) -> str:
    """A finished simulated run turned into one that asked Claude, with only a part of the limit left."""
    pipeline_id = studio.to_training()
    assert studio.advance(pipeline_id) == "done"
    outputs = studio.step(pipeline_id, "propose")["outputs"]
    outputs["new_examples"] = asked
    outputs["settings"] = outputs["previous"] if same else {**outputs["previous"], "epochs": 5}
    studio.connection.execute(
        "UPDATE steps SET outputs = ? WHERE pipeline_id = ? AND name = 'propose'",
        (dumps(outputs), pipeline_id),
    )
    studio.connection.execute("UPDATE pipelines SET writer = 'claude' WHERE id = ?", (pipeline_id,))
    studio.connection.execute(
        "INSERT INTO ledger VALUES ('old', 'claude', 'old', 1, 'write', 'settled', ?, ?, '', ?, ?)",
        (spent, spent, now(), now()),
    )
    return pipeline_id


def test_a_proposal_that_no_longer_fits_offers_the_largest_number_that_does(studio, monkeypatch):
    monkeypatch.setattr(engine, "check_writer", lambda *_: None)
    pipeline_id = proposed(studio, asked=200, spent=CLAUDE_LIMIT_USD - 1.09)
    offered = engine.next_version(studio.connection, studio.paths, studio.pipeline(pipeline_id))
    assert offered["refusal"] == "" and 0 < offered["new_examples"] < 200
    assert offered["claude_usd"] <= 1.09
    more, worst = affordable(
        studio.connection,
        wanted=offered["new_examples"] + 25,
        left=100,
        project=studio.project.id,
        writer="claude",
        writer_model=SONNET,
        pilot_model=SONNET,
    )
    assert more == offered["new_examples"] + 25 and worst > 1.09, "one more group would pass the limit"
    with pytest.raises(Refused, match="Check it again"):
        engine.accept(
            studio.connection, studio.paths, pipeline_id, claude_usd=offered["claude_usd"], new_examples=200
        )
    engine.accept(
        studio.connection,
        studio.paths,
        pipeline_id,
        claude_usd=offered["claude_usd"],
        new_examples=offered["new_examples"],
    )
    config = studio.pipeline(pipeline_id)["config"]
    assert config["accepted_examples"] == {"2": offered["new_examples"]}
    assert studio.step(pipeline_id, "propose")["outputs"]["new_examples"] == 200, (
        "what Claude asked for stays on record"
    )


def test_a_proposal_of_examples_alone_is_refused_when_none_can_be_paid(studio):
    pipeline_id = proposed(studio, asked=200, spent=CLAUDE_LIMIT_USD - 0.5)
    offered = engine.next_version(studio.connection, studio.paths, studio.pipeline(pipeline_id))
    assert offered["new_examples"] == 0 and offered["refusal"]


def test_new_settings_are_still_offered_without_new_examples(studio):
    pipeline_id = proposed(studio, asked=200, spent=CLAUDE_LIMIT_USD - 0.5, same=False)
    offered = engine.next_version(studio.connection, studio.paths, studio.pipeline(pipeline_id))
    assert offered["new_examples"] == 0 and offered["refusal"] == ""


def test_a_finished_run_without_a_proposal_has_no_next_version_and_can_still_be_read(studio):
    pipeline_id = studio.to_training()
    assert studio.advance(pipeline_id) == "done"
    studio.connection.execute(
        "UPDATE steps SET status = 'skipped', outputs = '{}' WHERE pipeline_id = ? AND name = 'propose'",
        (pipeline_id,),
    )
    assert engine.next_version(studio.connection, studio.paths, studio.pipeline(pipeline_id)) is None
