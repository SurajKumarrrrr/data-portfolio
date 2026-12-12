from ragqa.text import contains_answer, normalize, split_sentences, stem, tokenize


def test_normalize_folds_umlauts_and_case():
    assert normalize("Fünf Größen ÜBER") == "fuenf groessen ueber"


def test_stem_strips_common_suffixes_but_keeps_short_words():
    assert stem("urlaubstage") == "urlaubstag"
    assert stem("tage") == "tage"
    assert stem("2026") == "2026"


def test_tokenize_removes_stopwords_and_matches_folded_spelling():
    assert tokenize("Wie viele Urlaubstage gibt es?") == ["urlaubstag"]
    assert tokenize("Führungskraft") == tokenize("Fuehrungskraft")


def test_split_sentences_does_not_break_on_ordinals():
    text = "Der 24. Dezember ist frei. Bahnfahrten in der 2. Klasse sind Standard."
    assert split_sentences(text) == ["Der 24. Dezember ist frei.", "Bahnfahrten in der 2. Klasse sind Standard."]


def test_split_sentences_breaks_before_numbered_heading():
    text = "Das gilt immer. 4. Pruefungsphasen Waehrend der Phase gilt das."
    assert split_sentences(text) == ["Das gilt immer.", "4. Pruefungsphasen Waehrend der Phase gilt das."]


def test_split_sentences_empty():
    assert split_sentences("   \n ") == []


def test_contains_answer_is_whitespace_and_umlaut_insensitive():
    assert contains_answer("bis zum 31.  Maerz", "31. März")
    assert not contains_answer("bis zum 30. April", "31. März")
