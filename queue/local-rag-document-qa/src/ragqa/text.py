"""German text normalisation, tokenisation and sentence splitting.

Everything here is dependency-free on purpose: the same functions are used for
indexing, querying and answer extraction, so they must behave identically everywhere.
"""

from __future__ import annotations

import re

_FOLD = str.maketrans({"ä": "ae", "ö": "oe", "ü": "ue", "ß": "ss", "Ä": "Ae", "Ö": "Oe", "Ü": "Ue"})
_TOKEN_RE = re.compile(r"[a-z0-9]+")
# Split after ., ! or ? when the previous token is a word (not "24." or "2." as in
# "24. Dezember" / "2. Klasse") and the next sentence starts with an uppercase letter, a quote
# or a numbered section heading such as "4. Pruefungsphasen".
_SENT_RE = re.compile(r"(?<=[a-zäöüß)]{2}[.!?])\s+(?=[A-ZÄÖÜ\"]|\d{1,2}\. [A-ZÄÖÜ])")

# Compact German stopword list (already umlaut-folded). Question words are included
# because they carry no retrieval signal ("Wie viele ...?").
_STOPWORDS_TEXT = """
    aber alle allem allen aller alles als also am an ander andere anderen auch auf aus bei
    beim bin bis bist da damit dann das dass dem den der des dessen die dies diese diesem
    diesen dieser dieses doch dort du durch ein eine einem einen einer eines er es etwa
    euch fuer gibt hab habe haben hat hatte ich ihm ihn ihr ihre im in ist ja jede jedem
    jeden jeder jedes kann kein keine koennen man mein meine meinem meinen meiner mich
    mir mit muss muessen nach nicht noch nur ob oder sein seine sich sie sind so soll
    sollen ueber um und uns unter vom von vor wann war was weil welche welchem welchen
    welcher welches wenn wer werde werden wie wieviel wievielten viel viele vielen wir
    wird wo zu zum zur darf duerfen bekomme bekommt
    """
STOPWORDS: frozenset[str] = frozenset(_STOPWORDS_TEXT.split())

_SUFFIXES = ("ern", "en", "em", "er", "es", "e", "s", "n")


def normalize(text: str) -> str:
    """Lowercase and fold umlauts/ß so 'Fünf' and 'Fuenf' compare equal."""
    return text.translate(_FOLD).lower()


def stem(token: str) -> str:
    """Very light German suffix stripping (good enough for BM25 on short policies).

    Keeps at least four characters so short words such as 'tage' -> 'tag' stay distinct.
    """
    if len(token) <= 4 or token.isdigit():
        return token
    for suffix in _SUFFIXES:
        if token.endswith(suffix) and len(token) - len(suffix) >= 4:
            return token[: -len(suffix)]
    return token


def tokenize(text: str, *, remove_stopwords: bool = True) -> list[str]:
    """Normalise, split on non-alphanumerics, drop stopwords and stem."""
    tokens = _TOKEN_RE.findall(normalize(text))
    if remove_stopwords:
        tokens = [t for t in tokens if t not in STOPWORDS]
    return [stem(t) for t in tokens]


def split_sentences(text: str) -> list[str]:
    """Split German prose into sentences without breaking on ordinals like '31. Maerz'."""
    text = re.sub(r"\s+", " ", text).strip()
    if not text:
        return []
    return [s.strip() for s in _SENT_RE.split(text) if s.strip()]


def contains_answer(text: str, answer: str) -> bool:
    """Whitespace- and case-insensitive substring check used for evaluation."""
    squash = lambda s: re.sub(r"\s+", " ", normalize(s)).strip()  # noqa: E731
    return squash(answer) in squash(text)
