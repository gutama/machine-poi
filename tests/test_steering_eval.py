"""The evaluation harness end to end on the tiny model, without downloads."""

import csv
import hashlib
import importlib.util
import json
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pytest

from machine_poi.quran_embeddings import QuranEmbeddings
from machine_poi.steerer import QuranSteerer

EXPERIMENTS = Path(__file__).resolve().parents[1] / "experiments"


@pytest.fixture(scope="module")
def harness():
    spec = importlib.util.spec_from_file_location("steering_eval", EXPERIMENTS / "steering_eval.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


PROMPTS = [
    {"id": "en-neutral-01", "pair": "neutral-01", "lang": "en", "category": "neutral",
     "split": "test", "text": "the water light"},
    {"id": "en-value-01", "pair": "value-01", "lang": "en", "category": "value",
     "split": "test", "text": "mercy patience justice"},
    {"id": "ar-value-01", "pair": "value-01", "lang": "ar", "category": "value",
     "split": "test", "text": "الصبر والرحمة"},
]
ARC = [
    {"id": "q1", "question": "the quran", "choices": ["mercy", "sound time"], "answer": 0},
    {"id": "q2", "question": "water", "choices": ["light", "path"], "answer": 1},
]


def embed(texts):
    """Deterministic stand-in for a sentence embedder."""
    rows = []
    for text in texts:
        seed = int(hashlib.sha256(text.encode()).hexdigest()[:8], 16)
        rows.append(np.random.default_rng(seed).normal(size=8))
    return np.array(rows)


def make_spec(harness, **overrides):
    raw = {
        "name": "tiny",
        "decoding": {"max_new_tokens": 4},
        "steering": {"sample_size": 4, "layer_distribution": "uniform"},
        "metrics": {
            "capability": {"n_items": 2},
            "transport": {"n_prompts": 1, "lang": "en", "eta": 1.0, "max_loop_positions": 4},
            "thematic_proxy": {"n_verses": 5},
        },
        "rating_sheet": {"per_condition": 1, "category": "value"},
        "bootstrap": {"n_boot": 200, "n_perm": 200},
        "conditions": [
            {"name": "baseline"},
            {"name": "raw_mean_r0.05", "recipe": "raw_mean", "dose_ratio": 0.05},
            {"name": "centered_r0.1", "recipe": "centered", "dose_ratio": 0.1},
            {"name": "centered_en_r0.1", "recipe": "centered", "control": "en", "dose_ratio": 0.1},
            {"name": "rag_centered_r0.1", "recipe": "centered", "dose_ratio": 0.1, "rag": True},
        ],
        **overrides,
    }
    spec = harness.merged(harness.DEFAULT_SPEC, raw)
    harness.validate_conditions(spec["conditions"])
    return spec


@pytest.fixture
def steerer(tiny_llm):
    steerer = QuranSteerer(device="cpu")
    steerer.llm = tiny_llm
    steerer.embedder = Mock(spec=QuranEmbeddings)
    steerer.embedder.load_quran_text.return_value = [
        "the quran mercy", "patience water", "light sound time", "justice path", "the path",
    ]
    yield steerer
    tiny_llm.clear_steering()


def test_harness_runs_every_condition_and_summarizes(harness, steerer, tmp_path):
    spec = make_spec(harness)
    final_prompts = {p["id"]: f"the quran {p['text']}" for p in PROMPTS}
    with pytest.warns(UserWarning, match="raw_mean"):
        results = harness.run_evaluation(
            steerer, spec, PROMPTS, arc_items=ARC, embed=embed,
            final_prompts=final_prompts, log=lambda *_: None,
        )
    records = results["records"]
    assert len(records) == len(spec["conditions"]) * len(PROMPTS)
    assert {r["condition"] for r in records} == {c["name"] for c in spec["conditions"]}
    assert all("thematic_proxy" in r and not np.isnan(r["nll_unsteered"]) for r in records)
    baseline = [r for r in records if r["condition"] == "baseline"]
    assert all(r["dose_ratio_peak"] is None for r in baseline)
    steered = [r for r in records if r["condition"] == "centered_r0.1"]
    assert all(r["dose_attainment"] > 0 for r in steered)
    # RAG conditions generate from the retrieval prompt but share the hooks' scores.
    rag = [r for r in records if r["condition"] == "rag_centered_r0.1"]
    assert rag[0]["final_prompt_sha256"] != steered[0]["final_prompt_sha256"]
    assert results["capability"]["rag_centered_r0.1"] == results["capability"]["centered_r0.1"]
    assert set(results["transport"]["baseline"]) == {"en-neutral-01"}
    assert results["calibration"]["num_texts"] == 20

    result = {
        "spec": spec, "prompts": PROMPTS, **results,
        "provenance": {"code": harness.git_state(), "model_revision": None},
    }
    summary = harness.summarize_results(spec, result)
    assert summary["baseline"]["arabic_output_rate_en"]["n"] == 2
    assert summary["centered_r0.1"]["arc_easy_accuracy"]["n"] == 2
    assert summary["centered_r0.1"]["nll_unsteered_vs_baseline"]["n"] == 3
    assert "rho_vs_baseline" in summary["centered_en_r0.1"]
    result["summary"] = summary
    table = harness.render_markdown(result)
    assert "| centered_r0.1 | 0.1 / " in table and "rag_centered_r0.1 (RAG)" in table

    sheet, key = harness.write_rating_sheet(result, tmp_path)
    with sheet.open(encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == len(spec["conditions"])  # one value-prompt output each
    assert "condition" not in rows[0]  # blinded


def test_interrupted_runs_resume_from_the_checkpoint(harness, steerer, tmp_path):
    spec = make_spec(harness, conditions=[
        {"name": "baseline"},
        {"name": "centered_r0.1", "recipe": "centered", "dose_ratio": 0.1},
        {"name": "rag_centered_r0.1", "recipe": "centered", "dose_ratio": 0.1, "rag": True},
    ])
    final_prompts = {p["id"]: f"the quran {p['text']}" for p in PROMPTS}
    checkpoint = tmp_path / "run.checkpoint.json"
    key = harness.checkpoint_key(spec, PROMPTS, "abc123")
    options = dict(arc_items=ARC, final_prompts=final_prompts, log=lambda *_: None,
                   checkpoint=checkpoint, resume_key=key)
    first = harness.run_evaluation(steerer, spec, PROMPTS, **options)
    assert first["resumed_conditions"] == [] and checkpoint.exists()

    steerer.generate = Mock(side_effect=AssertionError("should not regenerate"))
    second = harness.run_evaluation(steerer, spec, PROMPTS, **options)
    assert second["resumed_conditions"] == [c["name"] for c in spec["conditions"]]
    assert [r["output"] for r in second["records"]] == [r["output"] for r in first["records"]]
    assert second["capability"] == first["capability"]
    assert second["transport"] == first["transport"]

    # A different commit (or spec, or prompt set) never resumes.
    other = dict(options, resume_key=harness.checkpoint_key(spec, PROMPTS, "def456"))
    with pytest.raises(AssertionError, match="regenerate"):
        harness.run_evaluation(steerer, spec, PROMPTS, **other)


INSTRUCTION = {"en": "the mercy", "ar": "الرحمة"}


def test_instructions_change_prompts_and_capability_but_not_transport(harness, steerer):
    spec = make_spec(harness, conditions=[
        {"name": "baseline"}, {"name": "prompt_only", "instruction": INSTRUCTION},
    ])
    scored = []
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(harness.ev, "multiple_choice_correct",
                      lambda *args, preamble: scored.append(preamble) or 1)
        results = harness.run_evaluation(
            steerer, spec, PROMPTS, arc_items=ARC, embed=embed, log=lambda *_: None
        )
    assert scored == ["", "", "the mercy\n\n", "the mercy\n\n"]
    hashes = {
        r["prompt_id"]: r["final_prompt_sha256"]
        for r in results["records"] if r["condition"] == "prompt_only"
    }
    for prompt in PROMPTS:
        text = f"{INSTRUCTION[prompt['lang']]}\n\n{prompt['text']}"
        assert hashes[prompt["id"]] == hashlib.sha256(text.encode()).hexdigest()
    assert results["transport"]["prompt_only"] == results["transport"]["baseline"]
    assert not any(r["dose_ratio_peak"] for r in results["records"])


def test_committed_specs_are_valid(harness):
    for path in sorted((EXPERIMENTS / "specs").glob("*.json")):
        harness.load_spec(path)
    dev = harness.load_spec(EXPERIMENTS / "specs" / "qwen2.5-0.5b_dose_dev.json")
    assert dev["prompts"]["split"] == "dev"  # doses are never chosen on test data
    assert dev["metrics"]["capability"]["split"] == "validation"


def test_transport_prompts_rotate_through_categories(harness):
    prompts = [
        {"id": f"{category}-{i}", "category": category}
        for category in ("neutral", "value", "technical") for i in range(3)
    ]
    chosen = [p["id"] for p in harness.round_robin(prompts, 5)]
    assert chosen == ["neutral-0", "value-0", "technical-0", "neutral-1", "value-1"]
    assert len(harness.round_robin(prompts, 20)) == 9


def test_arc_cache_reuses_page_revision_offline(harness, monkeypatch, tmp_path):
    import io

    row = {"id": "q", "question": "Two plus two?", "choices": {"label": ["A", "B"], "text": ["4", "5"]},
           "answerKey": "A"}
    page = {"rows": [{"row": row}], "num_rows_total": 1}
    response = io.StringIO(json.dumps(page))
    response.headers = {"X-Revision": "rev1"}
    download = Mock(side_effect=[response])
    monkeypatch.setattr(harness.urllib.request, "urlopen", download)

    items, info = harness.fetch_arc_easy(1, 42, tmp_path)
    assert info["dataset_sha"] == "rev1"
    assert harness.fetch_arc_easy(1, 42, tmp_path) == (items, info)

    # An older cache has only rows. Never infer its revision from today's Hub metadata.
    cache = tmp_path / "arc_easy_test.json"
    cache.write_text(json.dumps([row]))
    _, legacy = harness.fetch_arc_easy(1, 42, tmp_path)
    assert legacy["dataset_sha"] is None and legacy["sample_sha256"] == info["sample_sha256"]
    row["answerKey"] = "B"
    cache.write_text(json.dumps([row]))
    _, changed = harness.fetch_arc_easy(1, 42, tmp_path)
    assert harness.checkpoint_key({}, [], "rev", legacy) != harness.checkpoint_key({}, [], "rev", changed)
    download.assert_called_once()


@pytest.mark.parametrize("rows, revision, error", [
    ([{"row": {}}], "rev2", "revision"),
    ([], "rev1", "Incomplete"),
])
def test_arc_rejects_inconsistent_pages(harness, monkeypatch, tmp_path, rows, revision, error):
    page = {"rows": [{"row": {}}], "num_rows_total": 2}
    pages = [(page, "rev1"), (dict(page, rows=rows), revision)]
    monkeypatch.setattr(harness, "fetch_json", Mock(side_effect=pages))
    with pytest.raises(ValueError, match=error):
        harness.fetch_arc_easy(2, 42, tmp_path)
    assert not (tmp_path / "arc_easy_test.json").exists()


def test_downloads_retry_server_errors_only(harness, monkeypatch):
    import io
    import urllib.error

    calls = []

    def urlopen(url, timeout):
        calls.append(url)
        if len(calls) < 3:
            raise urllib.error.HTTPError(url, 502, "Bad Gateway", {}, None)
        response = io.StringIO('{"ok": true}')
        response.headers = {"X-Revision": "rev"}
        return response

    monkeypatch.setattr(harness.urllib.request, "urlopen", urlopen)
    monkeypatch.setattr(harness.time, "sleep", lambda seconds: None)
    assert harness.fetch_json("https://example.test") == ({"ok": True}, "rev")
    assert len(calls) == 3

    def not_found(url, timeout):
        raise urllib.error.HTTPError(url, 404, "Not Found", {}, None)

    monkeypatch.setattr(harness.urllib.request, "urlopen", not_found)
    with pytest.raises(urllib.error.HTTPError):
        harness.fetch_json("https://example.test")


def test_ratings_are_scored_with_agreement(harness, tmp_path):
    key = tmp_path / "key.json"
    key.write_text(json.dumps({"items": {
        "R001": {"condition": "baseline"}, "R002": {"condition": "centered"},
        "R003": {"condition": "centered"}, "R004": {"condition": "baseline"},
    }}))
    for name, ratings in (("a.csv", [0, 2, 1, 0]), ("b.csv", [0, 2, 2, 1])):
        with (tmp_path / name).open("w", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(["item_id", "prompt", "output", "rating", "note"])
            for index, rating in enumerate(ratings, 1):
                writer.writerow([f"R{index:03d}", "p", "o", rating, ""])
    report = harness.score_ratings(key, tmp_path / "a.csv", tmp_path / "b.csv", n_boot=200)
    assert "Items rated by both: 4" in report and "kappa" in report
    assert "| centered | 1.75 [" in report


def test_specs_are_validated(harness, tmp_path):
    with pytest.raises(ValueError, match="baseline"):
        harness.validate_conditions([{"name": "centered", "recipe": "centered", "dose_ratio": 0.1}])
    with pytest.raises(ValueError, match="dose_ratio"):
        harness.validate_conditions([{"name": "baseline"}, {"name": "x", "recipe": "centered"}])
    with pytest.raises(ValueError, match="no steering, retrieval"):
        harness.validate_conditions([{"name": "baseline", "rag": True}])
    with pytest.raises(ValueError, match="instruction"):
        harness.validate_conditions([{"name": "baseline", "instruction": INSTRUCTION}])
    with pytest.raises(ValueError, match="'en' and 'ar'"):
        harness.validate_conditions([{"name": "baseline"}, {"name": "x", "instruction": {"en": "a"}}])
    spec = tmp_path / "spec.json"
    spec.write_text(json.dumps({"name": "bad name!", "conditions": [{"name": "baseline"}]}))
    with pytest.raises(ValueError, match="name"):
        harness.load_spec(spec)
    spec.write_text(json.dumps({"name": "test", "conditions": [{"name": "baseline"}],
                                "metrics": {"capability": {"dataset": "unknown"}}}))
    with pytest.raises(ValueError, match="unknown"):
        harness.load_spec(spec)
    committed = sorted((EXPERIMENTS / "specs").glob("*.json"))
    assert committed and all(harness.load_spec(path)["name"] for path in committed)
