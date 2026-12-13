"""Manual Q&A: technician question (English / Roman Urdu / Urdu) -> repair steps + page refs.

Flow: 1) detect language (word-list heuristic first, LLM second) and build an English query
      2) keyword search over the manual   3) LLM answers ONLY from the excerpts, citing pages
      4) we check that every cited page was actually retrieved (no invented page numbers).
Language handling does not depend on the LLM: if the LLM is down or misjudges, Roman Urdu is
still recognised, searched with a built-in glossary, and answered in Roman Urdu.
If the LLM is unavailable the retrieved excerpts are still returned.
"""
import json
import re

from src import llm
from src.rag.search import ManualSearch, ref

LANGS = {"english", "roman_urdu", "urdu"}
LANG_INSTRUCTION = {
    "english": "English",
    "roman_urdu": "Roman Urdu (Urdu written in English letters, e.g. 'Pehle power band karein'); "
                  "keep part names, numbers and page citations in English",
    "urdu": "Urdu script; keep part names, numbers and page citations in English",
}

NO_HITS = {
    "english": "I could not find anything relevant in the manual for this problem. "
               "Please contact the manufacturer or a senior technician.",
    "roman_urdu": "Manual mein is masle ka koi zikr nahi mila. Baraye meherbani manufacturer ya "
                  "senior technician se rabta karein.",
    "urdu": "مینول میں اس مسئلے کا ذکر نہیں ملا۔ براہ کرم مینوفیکچرر یا سینئر ٹیکنیشن سے رابطہ کریں۔",
}
LLM_DOWN = {
    "english": "The AI answer service is unavailable right now. Relevant manual text is shown below.",
    "roman_urdu": "AI jawab abhi dastiyab nahi hai. Manual ke mutaliqa hisse neeche dikhaye gaye hain.",
    "urdu": "اے آئی جواب ابھی دستیاب نہیں۔ مینول کے متعلقہ حصے نیچے دکھائے گئے ہیں۔",
}

ROUTER_SYSTEM = "You turn a factory technician's message into a search query. Output JSON only."
ANSWER_SYSTEM = """You are an AI maintenance engineer helping a floor technician in a Pakistani factory.
REPLY LANGUAGE: {lang}. This applies to everything you write, including saying that the manual
does not cover something.
Answer ONLY from the manual excerpts provided. Rules:
- Give short numbered repair steps in a sensible order.
- Cite the page after each step taken from the manual, exactly as labelled in the excerpts,
  e.g. [PDF p.43]. Do not invent other citation labels.
- If the excerpts do not answer the question, say the manual does not cover it and advise
  contacting the manufacturer or a senior technician. Never invent steps or page numbers.
- If a step involves electrical work, begin with a one-line reminder to isolate and lock out
  the power (no citation needed for that reminder)."""

# ---- language heuristics (no LLM needed) -------------------------------------
_URDU_SCRIPT = re.compile(r"[؀-ۿ]")
_ROMAN_URDU_WORDS = {
    "hai", "hain", "ho", "hota", "hoti", "hua", "hui", "rahi", "raha", "rahe", "bohat", "bahut",
    "aur", "nahi", "nahin", "nahi", "kya", "kyun", "kyu", "kaise", "kese", "mein", "ka", "ki", "ke",
    "ko", "par", "pe", "chal", "chalta", "chalti", "chalu", "awaaz", "awaz", "aawaz", "garam",
    "thanda", "band", "shuru", "baar", "karo", "karna", "karein", "wala", "wali", "mujhe", "tez",
    "dhuan", "bijli", "tel", "pani", "halka", "zyada", "kam", "kharab", "masla", "madad", "aa", "aati",
}
# Roman Urdu word -> English maintenance search terms (used when the LLM is unavailable).
_GLOSSARY = {
    "garam": "overheating hot high temperature heats up", "gram": "overheating hot heats up",
    "awaaz": "noise unusual noise", "awaz": "noise unusual noise", "aawaz": "noise unusual noise",
    "shor": "noise", "kaampna": "vibration", "kampan": "vibration", "kharab": "defective damaged",
    "band": "stops stopped shuts down", "bijli": "power supply voltage", "dhuan": "smoke burning",
    "boo": "burning smell", "tel": "oil lubrication leak", "pani": "water moisture",
    "tez": "high", "zyada": "high excessive", "kam": "low", "halka": "low", "thanda": "cold low temperature",
    "chalta": "start run", "chalti": "start run", "chalu": "start", "shuru": "start",
}


def detect_language(text: str):
    """'urdu' / 'roman_urdu' / None (None = looks like English)."""
    if _URDU_SCRIPT.search(text):
        return "urdu"
    tokens = re.findall(r"[a-z']+", text.lower())
    hits = sum(t in _ROMAN_URDU_WORDS for t in tokens)
    if hits >= 2 or (tokens and hits >= 1 and hits / len(tokens) >= 0.3):
        return "roman_urdu"
    return None


def rough_english_query(text: str) -> str:
    """Glossary-based English search query for Roman Urdu (works with no LLM)."""
    tokens = re.findall(r"[a-z']+", text.lower())
    terms = [_GLOSSARY[t] for t in tokens if t in _GLOSSARY]
    if "nahi" in tokens or "nahin" in tokens:
        terms.append("does not start fails")
    kept = [t for t in tokens if t not in _ROMAN_URDU_WORDS and t not in _GLOSSARY]
    return " ".join(terms + kept)


def _route(question: str):
    prompt = (
        'Return ONLY JSON: {"language": "english" | "roman_urdu" | "urdu", '
        '"english_query": "<the problem restated as an English maintenance search query, '
        'adding likely technical synonyms, e.g. overheating = heats up, high temperature>"}\n\n'
        f"Technician message: {question}"
    )
    raw = llm.chat(prompt, system=ROUTER_SYSTEM)
    data = json.loads(re.search(r"\{.*\}", raw, re.S).group(0))
    lang = str(data.get("language", "english")).lower()
    return (lang if lang in LANGS else "english"), (data.get("english_query") or question)


def answer_question(question: str, search: ManualSearch, k: int = 8) -> dict:
    warnings = []
    heuristic = detect_language(question)
    try:
        lang, query = _route(question)
    except Exception as exc:  # noqa: BLE001 - degrade gracefully
        lang = heuristic or "english"
        query = rough_english_query(question) if heuristic == "roman_urdu" else question
        warnings.append(f"Could not use the AI to translate the question ({exc}); "
                        "used the built-in word list instead.")
    if heuristic and lang == "english":  # the LLM misjudged an obviously Urdu message
        lang = heuristic

    hits = search.search(query, k=k)
    if not hits:
        return {"answer": NO_HITS[lang], "language": lang, "search_query": query,
                "sources": [], "warnings": warnings}

    excerpts = "\n---\n".join(f"[{ref(h).split(' (')[0]}] {h['text']}" for h in hits)
    prompt = (f"Technician's message: {question}\n\nManual excerpts:\n{excerpts}\n\n"
              f"Write your whole reply in {LANG_INSTRUCTION[lang]}.")
    try:
        answer = llm.chat(prompt, system=ANSWER_SYSTEM.format(lang=LANG_INSTRUCTION[lang]))
        retrieved = {h["pdf_page"] for h in hits}
        cited = {int(n) for n in re.findall(r"PDF\s*p\.?\s*(\d+)", answer)}
        bad = sorted(cited - retrieved)
        if bad:
            warnings.append(f"The answer cites page(s) {bad} that were not in the retrieved text - verify them.")
    except Exception as exc:  # noqa: BLE001
        answer = LLM_DOWN[lang]
        warnings.append(f"LLM unavailable: {exc}")
    return {"answer": answer, "language": lang, "search_query": query,
            "sources": hits, "warnings": warnings}
