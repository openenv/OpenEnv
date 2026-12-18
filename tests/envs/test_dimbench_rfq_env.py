# SPDX-License-Identifier: BSD-3-Clause

"""Tests for the DimBench-RFQ environment.

Everything except the last test runs offline, against eight items from the
dataset's `rfq2` test split stored in `envs/dimbench_rfq_env/fixtures/` (images
downscaled to keep the repository small). `scoring_cases.jsonl` holds 72 real
model replies with the scores the reference scorer gave them, so any drift in
the port shows up here.
"""

from __future__ import annotations

import base64
import json
import pathlib
import threading

import pytest

pytest.importorskip("datasets", reason="datasets is not installed")

from envs.dimbench_rfq_env.models import DimBenchRfqAction, DimBenchRfqState
from envs.dimbench_rfq_env.server import data as data_module
from envs.dimbench_rfq_env.server.data import load_table
from envs.dimbench_rfq_env.server.dimbench_rfq_environment import DimBenchRfqEnvironment
from envs.dimbench_rfq_env.server.scoring import parse_answer, score

FIXTURES = (
    pathlib.Path(__file__).resolve().parents[2]
    / "envs"
    / "dimbench_rfq_env"
    / "fixtures"
)
ITEMS = [
    json.loads(line) for line in (FIXTURES / "test.jsonl").read_text().splitlines()
]
CASES = [
    json.loads(line)
    for line in (FIXTURES / "scoring_cases.jsonl").read_text().splitlines()
]


def make_env(**kwargs) -> DimBenchRfqEnvironment:
    return DimBenchRfqEnvironment(source=str(FIXTURES), split="test", **kwargs)


def wrap(answer: str) -> str:
    return f"Reasoning first.\n<answer>{answer}</answer>"


class TestScoring:
    @pytest.mark.parametrize("case", CASES, ids=lambda c: c["kind"])
    def test_matches_reference_scores(self, case):
        assert score(case["response"], case["answer"], case["scorer"]) == pytest.approx(
            case["expected"], abs=1e-6
        )

    def test_cases_cover_partial_credit(self):
        partial = [c for c in CASES if 0 < c["expected"] < 1]
        assert len(partial) >= 40
        assert {c["scorer"] for c in CASES} == {"fields", "records", "multiset"}

    @pytest.mark.parametrize("item", ITEMS, ids=lambda i: i["kind"])
    def test_answer_key_scores_one(self, item):
        assert score(wrap(item["answer"]), item["answer"], item["scorer"]) == 1.0

    def test_no_answer_block_scores_zero(self):
        item = ITEMS[0]
        assert parse_answer("I think it is 42.") is None
        assert score("I think it is 42.", item["answer"], item["scorer"]) == 0.0

    def test_last_answer_block_wins_and_fences_are_stripped(self):
        text = '<answer>{"a": 1}</answer> then <answer>```json\n{"a": 2}\n```</answer>'
        assert parse_answer(text) == {"a": 2}

    def test_extra_fields_count_against(self):
        gold = {"title": "SHAFT", "material": None}
        assert score(wrap(json.dumps(gold)), gold, "fields") == 1.0
        assert score(
            wrap(json.dumps(dict(gold, invented="1.4301"))), gold, "fields"
        ) == pytest.approx(2 / 3)

    def test_envelope_accepts_swapped_sides(self):
        gold = {"type": "prismatic", "length": 120, "width": 80, "height": 20}
        swapped = dict(gold, length=80, width=120)
        assert score(wrap(json.dumps(swapped)), gold, "envelope") == 1.0

    def test_records_count_non_object_entries_as_extra(self):
        hole = {"kind": "plain", "count": 2, "dia": 6.6, "depth": "THRU"}
        assert score(wrap(json.dumps([hole])), [hole], "records") == 1.0
        assert score(wrap(json.dumps([hole, "junk"])), [hole], "records") == 0.5

    def test_records_with_empty_key_and_junk_reply_scores_zero(self):
        assert score(wrap(json.dumps(["junk", 3])), [], "records") == 0.0
        assert score(wrap("[]"), [], "records") == 1.0

    def test_generated_envelope_items_keep_the_fields_scorer(self):
        envelopes = [item for item in ITEMS if item["kind"] == "extract_envelope"]
        assert all(item["scorer"] == "fields" for item in envelopes)

    def test_spelling_variants_are_equal(self):
        gold = ["4X Ø6.6 THRU"]
        assert score(wrap(json.dumps(["4x ⌀6,6 through"])), gold, "multiset") == 1.0

    def test_multiset_counts_non_string_entries_against_precision(self):
        gold = ["4X Ø6.6 THRU", "M8x1.25"]
        assert score(wrap(json.dumps(gold)), gold, "multiset") == 1.0
        junk = gold + [{"callout": "M8x1.25"}, ["4X Ø6.6 THRU"]]
        assert score(wrap(json.dumps(junk)), gold, "multiset") == pytest.approx(2 / 3)
        assert score(wrap(json.dumps([{"a": 1}])), [], "multiset") == 0.0

    def test_unknown_scorer_raises(self):
        with pytest.raises(ValueError):
            score(wrap("{}"), {}, "exact_match")


class TestEnvironment:
    def test_reset_serves_drawing_and_question(self):
        env = make_env()
        obs = env.reset(index=0)
        assert obs.question == ITEMS[0]["question"]
        assert obs.kind == ITEMS[0]["kind"] and obs.scorer == ITEMS[0]["scorer"]
        assert obs.done is False and obs.reward is None
        assert obs.answer_key is None
        assert base64.b64decode(obs.image_png_base64)[:8] == b"\x89PNG\r\n\x1a\n"
        assert env.state.item_id == ITEMS[0]["id"] and env.state.submitted is False

    @pytest.mark.parametrize("index", range(len(ITEMS)))
    def test_reference_reply_earns_reference_score(self, index):
        env = make_env()
        env.reset(index=index)
        obs = env.step(DimBenchRfqAction(response=ITEMS[index]["reference_reply"]))
        assert obs.done is True
        assert obs.reward == pytest.approx(ITEMS[index]["reference_score"], abs=1e-6)
        assert obs.score == obs.reward
        assert obs.answer_key == ITEMS[index]["answer"]
        assert obs.answered is True
        assert obs.image_png_base64 is None

    def test_exact_answer_is_flagged(self):
        env = make_env()
        env.reset(index=3)
        obs = env.step(DimBenchRfqAction(response=wrap(ITEMS[3]["answer"])))
        assert obs.reward == 1.0 and obs.exact is True
        assert obs.feedback == "Fully correct."

    def test_unparseable_reply_scores_zero(self):
        env = make_env()
        env.reset(index=1)
        obs = env.step(DimBenchRfqAction(response="no idea"))
        assert obs.reward == 0.0 and obs.answered is False and obs.exact is False

    def test_seed_is_reproducible_and_kind_filters(self):
        env = make_env()
        first = env.reset(seed=7).item_id
        assert all(env.reset(seed=7).item_id == first for _ in range(3))
        for _ in range(5):
            assert env.reset(kind="extract_holes").kind == "extract_holes"

    def test_bad_reset_arguments_raise(self):
        env = make_env()
        with pytest.raises(ValueError):
            env.reset(kind="read_minds")
        with pytest.raises(ValueError):
            env.reset(kind="extract_holes", split="validation")
        with pytest.raises(IndexError):
            env.reset(index=len(ITEMS))

    def test_one_answer_per_episode(self):
        env = make_env()
        with pytest.raises(RuntimeError):
            env.step(DimBenchRfqAction(response=wrap("{}")))
        env.reset(index=0)
        env.step(DimBenchRfqAction(response=wrap("{}")))
        with pytest.raises(RuntimeError):
            env.step(DimBenchRfqAction(response=wrap("{}")))
        assert isinstance(env.state, DimBenchRfqState) and env.state.step_count == 1

    def test_return_image_off(self):
        assert make_env(return_image=False).reset(index=0).image_png_base64 is None

    def test_sessions_share_the_loaded_split(self):
        assert load_table(str(FIXTURES), "rfq2", "test") is load_table(
            str(FIXTURES), "rfq2", "test"
        )

    def test_slow_load_does_not_block_a_loaded_split(self, tmp_path, monkeypatch):
        loaded = load_table(str(FIXTURES), "rfq2", "test")
        started, release = threading.Event(), threading.Event()

        class SlowTable:
            def __init__(self, directory, split):
                started.set()
                release.wait(timeout=10)

        monkeypatch.setattr(data_module, "LocalTable", SlowTable)
        worker = threading.Thread(
            target=load_table, args=(str(tmp_path), "rfq2", "hard")
        )
        worker.start()
        try:
            assert started.wait(timeout=10)
            result = []
            reader = threading.Thread(
                target=lambda: result.append(load_table(str(FIXTURES), "rfq2", "test"))
            )
            reader.start()
            reader.join(timeout=2)
            assert result == [loaded], "a cached split waited for another split's load"
        finally:
            release.set()
            worker.join(timeout=10)

    def test_web_view_shows_the_drawing(self):
        env = make_env()
        obs = env.reset(index=0)
        page = env.render_web(obs.model_dump())
        assert "data:image/png;base64," in page and "&lt;answer&gt;" in page


class TestServer:
    def test_websocket_round_trip(self, monkeypatch):
        from fastapi.testclient import TestClient

        monkeypatch.setenv("DIMBENCH_RFQ_SOURCE", str(FIXTURES))
        monkeypatch.setenv("DIMBENCH_RFQ_SPLIT", "test")
        from envs.dimbench_rfq_env.server.app import app

        with TestClient(app) as client, client.websocket_connect("/ws") as ws:
            ws.send_text(json.dumps({"type": "reset", "data": {"index": 4}}))
            reset = json.loads(ws.receive_text())["data"]
            assert reset["observation"]["question"] == ITEMS[4]["question"]
            assert reset["done"] is False
            ws.send_text(
                json.dumps(
                    {"type": "step", "data": {"response": ITEMS[4]["reference_reply"]}}
                )
            )
            step = json.loads(ws.receive_text())["data"]
            assert step["done"] is True
            assert step["reward"] == pytest.approx(
                ITEMS[4]["reference_score"], abs=1e-6
            )
            assert step["observation"]["answer_key"] == ITEMS[4]["answer"]


@pytest.mark.network
def test_hub_dataset_loads():
    env = DimBenchRfqEnvironment(split="test")
    obs = env.reset(index=0)
    assert obs.config == "rfq2" and obs.question
    assert base64.b64decode(obs.image_png_base64)[:4] == b"\x89PNG"
    result = env.step(DimBenchRfqAction(response=wrap(env._item.answer)))
    assert result.reward == 1.0
