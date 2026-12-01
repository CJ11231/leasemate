"""Guess whether the customer wrote German or English, so the request can say which to answer in.

The system prompt already asks the model to answer in the customer's language. But the documents
and tool results are mostly German, and in the M3 smoke test an English question got a German
answer. So the code also states the answer language explicitly in every request.

A deliberately simple heuristic: count common function words of each language (plus umlauts and
ß for German). Short or ambiguous messages ("CHF 40'000?") return None, and then only the
prompt's general rule applies. Limits: only DE/EN, and mixed-language messages go to whichever
language has more hits. Swiss German dialect usually still scores as German.
"""

import re
from typing import Literal

Language = Literal["de", "en"]

# Only words that are NOT also common in the other language ("was", "will", "in", "an", "am",
# "so" are left out on purpose).
_GERMAN = frozenset(
    """
    ich sie du wir und oder der die das dem den des ein eine einen einem einer ist sind bin
    nicht kein keine wie wer wo warum wann welche welcher welches mein meine meinen mir mich
    mit für bei von zum zur auf aus nach über unter auch noch kann können muss müssen werde
    wird werden wenn dass habe hat haben gibt bekomme kostet viel wieviel bitte danke
    """.split()
)
_ENGLISH = frozenset(
    """
    i you we they my your our the is are not no how who where why when which what would
    could should can must will be been have has do does did if that this these those with
    of from about for and or to at much many get cost costs please thanks car
    """.split()
)
_UMLAUTS = re.compile(r"[äöüß]", re.IGNORECASE)
_WORDS = re.compile(r"[a-zäöüß]+", re.IGNORECASE)


def detect_language(text: str) -> Language | None:
    words = [w.casefold() for w in _WORDS.findall(text)]
    german = sum(w in _GERMAN for w in words) + (2 if _UMLAUTS.search(text) else 0)
    english = sum(w in _ENGLISH for w in words)
    if german == english:  # includes "no evidence at all"
        return None
    return "de" if german > english else "en"


_INSTRUCTIONS: dict[Language, str] = {
    "de": "The customer wrote in German. Write your entire answer in German.",
    "en": (
        "The customer wrote in English. Write your entire answer in English, even though the "
        "documents and tool results are in German. Keep citation markers unchanged."
    ),
}


def answer_language_instruction(language: Language | None) -> str:
    """The extra system-prompt section for this request ("" when the language is unclear)."""
    if language is None:
        return ""
    return f"\n\n# Answer language for this request\n{_INSTRUCTIONS[language]}"
