from __future__ import annotations

import pytest

from bharat_law.query.normalize import clean, standard


@pytest.mark.parametrize(("typed", "cleaned"), [
    ("  What does\n BNS 103   say? ", "What does BNS 103 say?"),
    ("\u201cmurder\u201d and wife\u2019s dowry", "\"murder\" and wife's dowry"),
    ("IPC 302 \u2013 BNS 103", "IPC 302 - BNS 103"),
    ("section\u00a0302\u200b IPC", "section 302 IPC"),
    ("धारा ३०२ IPC", "धारा 302 IPC"),  # Devanagari digits
    ("ＩＰＣ ３０２", "IPC 302"),  # full-width letters
    ("1\u00bd kg of ganja, \u00bc kg of charas", "1 1/2 kg of ganja, 1/4 kg of charas"),  # not 11/2 kg
    ("section 103\u00b2 BNS", "section 103 BNS"),  # a footnote mark, not section 1032
    ("section 65B\u00b9 of the Evidence Act\u2074.", "section 65B of the Evidence Act ."),
])
def test_clean(typed, cleaned):
    assert clean(typed) == cleaned


@pytest.mark.parametrize(("typed", "wanted"), [
    ("u/s 304 I.P.C.", "section 304 IPC"),
    ("s. 438 Cr.P.C. anticipatory bail", "section 438 CrPC anticipatory bail"),
    ("sec 302 r/w 34 ipc", "section 302 read with 34 IPC"),
    ("302 vs 304 IPC", "302 vs 304 IPC"),
    ("Indian Penal Code section 302", "Indian Penal Code section 302"),  # full names stay: the texts have them too
    ("sections 302 and 304 of the I. P. C.", "sections 302 and 304 of the IPC"),
    ("what does BNS 103(2) say?", "what does BNS 103(2) say?"),
    ("what is this about", "what is this about"),
    ("he\u2019s 17, can he be tried as an adult?", "he's 17, can he be tried as an adult?"),  # not "section 17"
    ("what does 's 302 IPC' mean", "what does 'section 302 IPC' mean"),
])
def test_standard_wording(typed, wanted):
    assert standard(typed) == wanted
