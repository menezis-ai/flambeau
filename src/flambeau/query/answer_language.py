# SPDX-License-Identifier: Apache-2.0
"""Per-request answer language: catalogue, question detection, prompt rule.

Issue #665. Flambeau's answer prompt only says "the response MUST be in the
same language as the user query"; with an English question over a Spanish
corpus the model regularly follows the Context instead. Flambeau therefore states
the language explicitly, per request (``answer_language``):

- an explicit code forces that language;
- ``auto`` (the default) detects the language of the question here, on the
  server, and states it. When the question is too short or too mixed to tell,
  the most recent user turn of the conversation decides; when that is
  undetermined too, no rule is added and Flambeau's native rule applies.

Detection is a bounded, deterministic stdlib heuristic over a closed set of
languages (no third-party detector: offline posture, supply chain). It counts
function words that belong to exactly one language of the set, plus a few
unambiguous characters. A capitalised word in mid-sentence is treated as part
of a proper noun and ignored, so "Who built El Escorial?" stays English. A
language wins only with at least one signal, strictly more than any other and
at least twice the runner-up; a tie or a weak lead returns ``None`` rather
than a coin flip.

Stdlib only and at the package root, like ``_prompt_security``: the server
query routes and the opt-in L3 synthesis share it without importing each
other.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from typing import Any, Final, Literal

AnswerLanguage = Literal["auto", "en", "fr", "es", "de", "it", "pt"]

AUTO: Final = "auto"

LANGUAGE_NAMES: Final[Mapping[str, str]] = {
    "en": "English",
    "fr": "French",
    "es": "Spanish",
    "de": "German",
    "it": "Italian",
    "pt": "Portuguese",
}

# Words that are common in questions. Any word listed for two languages is
# dropped from both below, so the lists may stay readable rather than curated
# for overlaps (e.g. "de", "la", "que", "no", "a" never decide anything). Real
# cross-language words absent from one list were removed by hand ("cosa",
# "uno", "ha", "as", "dos", "nos", "come") or listed twice on purpose.
_FUNCTION_WORDS: Final[Mapping[str, str]] = {
    "en": (
        "the a an of to in on at is are was were be been do does did what "
        "which who whom whose when where why how can could should would will "
        "this that these those there their they them it its with without "
        "from for and or not about into than you your we our i my"
    ),
    "fr": (
        "le la les un une des du de et est sont qui que quoi quel quelle "
        "quels quelles où comment pourquoi quand combien dans pour par avec "
        "sans sur sous ce cette ces il elle ils elles nous vous je mon ma mes "
        "sa ses leur leurs au aux ne pas plus mais qu y son tu on si non"
    ),
    "es": (
        "el los las un una unos unas del al y o que qué cuál cuáles quién "
        "quiénes cómo como cuándo dónde por para con sin sobre entre es son "
        "está están hay fue su sus mi tu se lo le les muy más este esta estos "
        "estas ese esa no cuánto cuántos puede pueden tiene tienen porque si "
        "ser"
    ),
    "de": (
        "der die das den dem des ein eine einen einem einer und ist sind war "
        "wie was wer wo warum wann welche welcher welches nicht mit für von "
        "zu auf aus bei nach über unter ich du er sie wir ihr kann können "
        "gibt es an in will"
    ),
    "it": (
        "il lo la i gli le un una dei degli delle del della dello di da in "
        "con su per tra fra e è sono che chi quando dove perché quale "
        "quali quanto non più questo questa questi queste quello quella si "
        "ci mi ti hanno essere al"
    ),
    "pt": (
        "o os a um uma uns umas do da das no na nas em de e é são que qual "
        "quais quem como quando onde porque por para com sem sobre entre não "
        "mais muito este esta isso isto esse essa ele ela eles elas você "
        "vocês seu sua seus suas pode podem tem têm está estão foi ser há "
        "quanto"
    ),
}


def _distinctive(words: Mapping[str, str]) -> dict[str, frozenset[str]]:
    owners: dict[str, set[str]] = {}
    for language, text in words.items():
        for word in text.split():
            owners.setdefault(word, set()).add(language)
    return {
        language: frozenset(word for word in text.split() if owners[word] == {language})
        for language, text in words.items()
    }


_WORDS: Final[dict[str, frozenset[str]]] = _distinctive(_FUNCTION_WORDS)

# Characters used by one language of the set only. Inverted punctuation is
# always a signal; letters only outside capitalised (proper-noun) words.
_PUNCTUATION_SIGNALS: Final[Mapping[str, str]] = {"¿": "es", "¡": "es"}
_LETTER_SIGNALS: Final[Mapping[str, str]] = {
    "ñ": "es",
    "ß": "de",
    "ä": "de",
    "ö": "de",
    "ã": "pt",
    "õ": "pt",
    "œ": "fr",
    "ù": "fr",
    "î": "fr",
    "û": "fr",
}

# Bounded work: a question is never that long, and a pasted document must not
# turn detection into a scan.
_MAX_CHARS: Final = 2000
_TOKEN = re.compile(r"[^\W\d_]+")
_SENTENCE_END = frozenset(".?!¿¡:;")
_TRANSPARENT = frozenset("\"'«»“”‘’([")


def _starts_sentence(text: str, index: int) -> bool:
    while index > 0 and (text[index - 1].isspace() or text[index - 1] in _TRANSPARENT):
        index -= 1
    return index == 0 or text[index - 1] in _SENTENCE_END


def _tokens(text: str) -> list[tuple[str, bool]]:
    """Words with a flag telling whether they may count as a signal.

    A capitalised word inside a sentence is taken as part of a proper noun
    ("El Escorial", "Facultad de Filosofía") and does not count. An all-caps
    word still counts, so a question typed in capitals is not silenced.
    """
    tokens = []
    for match in _TOKEN.finditer(text):
        word = match.group()
        proper_noun = (
            word[0].isupper()
            and not word.isupper()
            and not _starts_sentence(text, match.start())
        )
        tokens.append((word.lower(), not proper_noun))
    return tokens


def _language_scores(sample: str) -> dict[str, int]:
    scores = dict.fromkeys(_WORDS, 0)
    for word, counts in _tokens(sample):
        if not counts:
            continue
        for language, words in _WORDS.items():
            if word in words:
                scores[language] += 1
                break
        for character, language in _LETTER_SIGNALS.items():
            if character in word:
                scores[language] += 1
    return scores


def detect_language(text: str) -> str | None:
    """Language code of ``text`` among the closed set, or ``None`` when unsure."""
    sample = (text or "")[:_MAX_CHARS]
    scores = _language_scores(sample)
    for character, language in _PUNCTUATION_SIGNALS.items():
        if character in sample:
            scores[language] += 1
    ranked = sorted(scores.items(), key=lambda item: item[1], reverse=True)
    (best, best_score), (_, second_score) = ranked[0], ranked[1]
    if best_score >= 1 and best_score > second_score and best_score >= 2 * second_score:
        return best
    return None


def _message_field(message: Any, name: str) -> Any:
    if isinstance(message, Mapping):
        return message.get(name)
    return getattr(message, name, None)


def resolve_answer_language(
    requested: str | None,
    question: str,
    conversation_history: Sequence[Any] = (),
) -> str | None:
    """Code of the language the answer must use, or ``None`` for native rule."""
    if requested and requested != AUTO:
        if requested not in LANGUAGE_NAMES:
            raise ValueError(f"unsupported answer language: {requested!r}")
        return requested
    detected = detect_language(question)
    if detected is not None:
        return detected
    for message in reversed(list(conversation_history)):
        if _message_field(message, "role") == "user":
            return detect_language(str(_message_field(message, "content") or ""))
    return None


def answer_language_instruction(code: str | None) -> str | None:
    """The explicit prompt rule for ``code``; ``None`` keeps the native rule."""
    if code is None:
        return None
    name = LANGUAGE_NAMES[code]
    return (
        f"Write the entire response in {name}, whatever the language of the "
        "user query, the conversation history or the Context. Keep document "
        "titles in their original language."
    )


def compose_user_prompt(existing: str | None, instruction: str | None) -> str | None:
    """Append ``instruction`` to an existing user prompt, never replacing it."""
    parts = [part for part in (existing, instruction) if part and part.strip()]
    return "\n".join(parts) if parts else None


__all__ = [
    "AUTO",
    "LANGUAGE_NAMES",
    "AnswerLanguage",
    "answer_language_instruction",
    "compose_user_prompt",
    "detect_language",
    "resolve_answer_language",
]
