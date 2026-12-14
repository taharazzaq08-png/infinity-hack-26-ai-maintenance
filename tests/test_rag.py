"""Tests for manual ingestion, search and the Q&A flow (LLM is faked, no network)."""
import pytest
try:
    import pymupdf as fitz
except ImportError:
    import fitz

from src import llm
from src.agent import manual_qa
from src.rag import ingest
from src.rag.search import ManualSearch, ref

PAGES = [
    "DEMO MOTOR MANUAL\nCover page",
    "1 INTRODUCTION\nThis manual explains installation and operation of the demo motor.",
    "2 INSTALLATION\nMount the motor on a flat base. Align the coupling before starting.",
    ("3 FAULT FINDING\nProblem | Possible cause | Corrective measure\n"
     "Motor overheats under load | Blocked air ducts | Clean the air ducts\n"
     "Motor overheats under load | Overloading | Measure the current and reduce the load\n"
     "Motor will not start | Two supply cables interrupted | Check the control panel and cables"),
    "4 NOISE\nUnusual noise with load: check coupling alignment and the base.\nBearing noise: replace the bearing.",
    "5 LUBRICATION\nGrease the bearings every 4000 hours. Use the grease type on the nameplate.",
    ("6 STARTING THE MOTOR\nBefore starting the motor, start the cooling fans. Turn the shaft by hand,\n"
     "then start the motor with no load. After the motor has started, check the starting current."),
]
OFFSET = 6  # footers carry printed numbers = pdf page + 6


@pytest.fixture()
def manual_dir(tmp_path):
    doc = fitz.open()
    for i, body in enumerate(PAGES, start=1):
        pg = doc.new_page()
        pg.insert_text((50, 80), body, fontsize=10)
        if i >= 3:
            pg.insert_text((50, 800), f"{i + OFFSET} I Demo motor manual 0001", fontsize=8)
    doc.save(tmp_path / "demo_manual.pdf")
    return tmp_path


def test_ingest_tags_pages_and_infers_printed_numbers(manual_dir):
    chunks, report = ingest.build_chunks(manual_dir)
    assert report[0]["pages"] == len(PAGES)  # demo pages are tiny, so looks_scanned is expected here
    fault = next(c for c in chunks if "overheats" in c["text"])
    assert fault["pdf_page"] == 4 and fault["printed_page"] == 4 + OFFSET


def test_search_finds_fault_table_page(manual_dir):
    chunks, _ = ingest.build_chunks(manual_dir)
    s = ManualSearch(chunks)
    assert s.search("motor overheating when loaded")[0]["pdf_page"] == 4
    assert s.search("how often to grease bearings")[0]["pdf_page"] == 6
    assert s.search("zzzz qqqq") == []
    assert "printed p.10" in ref(s.search("overheats")[0])


def _fake_llm(answer):
    def chat(prompt, system=None, order=None):
        if "Return ONLY JSON" in prompt:
            return '{"language": "roman_urdu", "english_query": "motor overheating noise"}'
        return answer
    return chat


def test_qa_flags_invented_page_numbers(manual_dir, monkeypatch):
    s = ManualSearch(ingest.build_chunks(manual_dir)[0])
    monkeypatch.setattr(llm, "chat", _fake_llm("1. Clean the ducts [PDF p.4]. 2. Reduce load [PDF p.99]."))
    res = manual_qa.answer_question("motor bohat garam hai", s)
    assert res["language"] == "roman_urdu" and res["sources"]
    assert any("99" in w for w in res["warnings"])


def test_qa_still_returns_excerpts_when_llm_is_down(manual_dir, monkeypatch):
    s = ManualSearch(ingest.build_chunks(manual_dir)[0])

    def boom(*a, **k):
        raise RuntimeError("rate limited")

    monkeypatch.setattr(llm, "chat", boom)
    res = manual_qa.answer_question("motor overheats under load", s)
    assert res["sources"] and res["sources"][0]["pdf_page"] == 4
    assert any("unavailable" in w.lower() for w in res["warnings"])


def test_roman_urdu_works_even_when_llm_router_fails(manual_dir, monkeypatch):
    s = ManualSearch(ingest.build_chunks(manual_dir)[0])
    seen = {}

    def chat(prompt, system=None, order=None):
        if "Return ONLY JSON" in prompt:
            raise RuntimeError("rate limited")
        seen["prompt"], seen["system"] = prompt, system
        return "1. Air ducts saaf karein [PDF p.4]."

    monkeypatch.setattr(llm, "chat", chat)
    res = manual_qa.answer_question("motor bohat garam ho rahi hai aur awaaz aa rahi hai", s)
    assert res["language"] == "roman_urdu"
    assert "overheating" in res["search_query"] and "noise" in res["search_query"]
    assert {h["pdf_page"] for h in res["sources"]} >= {4, 5}
    assert "Roman Urdu" in seen["system"] and "Roman Urdu" in seen["prompt"]


def test_llm_misjudging_roman_urdu_as_english_is_corrected(manual_dir, monkeypatch):
    s = ManualSearch(ingest.build_chunks(manual_dir)[0])

    def chat(prompt, system=None, order=None):
        if "Return ONLY JSON" in prompt:
            return '{"language": "english", "english_query": "motor overheating"}'
        return "ok [PDF p.4]"

    monkeypatch.setattr(llm, "chat", chat)
    assert manual_qa.answer_question("motor garam hai aur chal nahi rahi", s)["language"] == "roman_urdu"


def test_language_detection_has_no_false_positives():
    d = manual_qa.detect_language
    assert d("Motor is overheating under load, what should I check?") is None
    assert d("Motor does not start") is None
    assert d("The stator winding heats up when operating under load") is None
    assert d("motor bohat garam ho rahi hai") == "roman_urdu"
    assert d("موٹر گرم ہو رہی ہے") == "urdu"


def test_llm_down_message_is_in_the_users_language(manual_dir, monkeypatch):
    s = ManualSearch(ingest.build_chunks(manual_dir)[0])

    def boom(*a, **k):
        raise RuntimeError("down")

    monkeypatch.setattr(llm, "chat", boom)
    res = manual_qa.answer_question("motor bohat garam ho rahi hai", s)
    assert "dastiyab" in res["answer"] and res["sources"]


def _counting_llm(router_reply, answer="ok [PDF p.4]"):
    calls = {"answer": 0}

    def chat(prompt, system=None, order=None):
        if "Return ONLY JSON" in prompt:
            if isinstance(router_reply, Exception):
                raise router_reply
            return router_reply
        calls["answer"] += 1
        return answer

    return chat, calls


def test_fault_table_beats_generic_start_procedure(manual_dir):
    s = ManualSearch(ingest.build_chunks(manual_dir)[0])
    q = "motor does not start"
    assert s.search(q, trouble_boost=False)[0]["pdf_page"] == 7  # decoy wins without the boost
    assert s.search(q)[0]["pdf_page"] == 4                       # fault table wins with it


def test_off_topic_gets_polite_refusal_in_users_language(manual_dir, monkeypatch):
    s = ManualSearch(ingest.build_chunks(manual_dir)[0])
    chat, calls = _counting_llm('{"intent": "off_topic", "language": "roman_urdu", "english_query": "joke"}')
    monkeypatch.setattr(llm, "chat", chat)
    res = manual_qa.answer_question("mujhe ek joke sunao", s)
    assert res["kind"] == "off_topic" and "dayre se bahar" in res["answer"]
    assert res["sources"] == [] and calls["answer"] == 0


def test_greeting_works_even_when_llm_is_down(manual_dir, monkeypatch):
    s = ManualSearch(ingest.build_chunks(manual_dir)[0])
    chat, _ = _counting_llm(RuntimeError("down"))
    monkeypatch.setattr(llm, "chat", chat)
    res = manual_qa.answer_question("Hello", s)
    assert res["kind"] == "greeting" and "maintenance engineer" in res["answer"]


def test_question_unrelated_to_manual_says_not_available_without_asking_llm(manual_dir, monkeypatch):
    s = ManualSearch(ingest.build_chunks(manual_dir)[0])
    chat, calls = _counting_llm('{"intent": "maintenance", "language": "english", "english_query": "capital of France"}')
    monkeypatch.setattr(llm, "chat", chat)
    res = manual_qa.answer_question("what is the capital of France", s)
    assert res["kind"] == "not_found" and "not available" in res["answer"]
    assert res["sources"] == [] and calls["answer"] == 0


def test_not_in_manual_marker_becomes_localized_message(manual_dir, monkeypatch):
    s = ManualSearch(ingest.build_chunks(manual_dir)[0])
    chat, _ = _counting_llm('{"intent": "maintenance", "language": "roman_urdu", "english_query": "motor bearing grease"}',
                            answer="NOT_IN_MANUAL")
    monkeypatch.setattr(llm, "chat", chat)
    res = manual_qa.answer_question("motor ki grease kitni dein", s)
    assert res["kind"] == "not_found" and "mojood nahi" in res["answer"] and res["sources"] == []
