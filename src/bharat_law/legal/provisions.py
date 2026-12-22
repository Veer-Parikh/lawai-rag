"""Split statute text into numbered sections.

Indian statute PDFs set sections in two layouts:

* India Code: ``58. Facts admitted need not be proved. –– No fact need ...``
* Gazette of India: the marginal heading is interleaved with the body, so a
  section line starts with its first words: ``Punishment 103.(1) Whoever ...``,
  ``Murder. 101. Except in the cases ...``.

India Code also marks inserted sections with an amendment footnote bracket:
``2[113B. Presumption as to dowry death.``. The footnote number may sit on the
line above, leaving ``[113B.``.

Both also contain numbered lines that are *not* sections: the arrangement of
sections, amendment footnotes (``1. Subs. by Act 4 of 1938``) and numbered
lists inside schedules. We find every candidate, then keep the longest chain of
candidates whose numbers advance like a statute does, weighting each candidate
by how much text follows it so the real body beats the table of contents.
Anything before the enacting formula ("BE it enacted ...") is never a section.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, replace

# A candidate section start at a line start, optionally preceded by up to five
# words of marginal heading and/or an amendment-footnote bracket ("2[").
# Footnote marks also turn up glued to the number ("1145." is section 145) and between the number and the heading
# ("368. 1[Power of Parliament"); after an opening bracket the number's own dot may be missing ("[86 Classification").
_CANDIDATE = re.compile(
    r"(?m)^[ \t]*"
    r"(?P<margin>[A-Z][\w,’'\-]*(?:[ \t]+[\w,’'\-]+){0,4}\.?[ \t]+)?"
    r"(?:(?P<bracket>\d{0,2}\*?\[)|\d(?=\d{3}[A-Z]{0,3}\.))?"
    r"(?P<num>\d{1,3})(?P<suffix>(?:-(?=[A-Z]))?[A-Z]{0,3})(?:\.|(?(bracket)(?=[ \t])|\.))"
    r"[ \t]*(?:[—–]+[ \t]*|\n?\d{0,2}\n?\[(?=[A-Z]))?(?=[A-Z“\"(\[‘'])"
)
_FOOTNOTE_START = re.compile(
    r"^(?:Subs|Ins|Omitted|Rep|Added|Renumbered|Vide|See|Cl|Certain\s+words|The\s+words|"
    r"Words?\s+(?:[“\"'‘]|and\s+(?:letters?|figures?|brackets?)|omitted|subs|ins)|"
    r"Inserted|Substituted|Now\s+see|For\s+the\s+words)\b"
    r"|^(?i:Cf\.|(?:This|The)\s+(?:Act|Code|Indian\s+Penal\s+Code)\s+has\s+been\s+(?:extended|amended|declared)|The\s+original\s+words|(?:S\.|Art\.|Arts\.|Section)\s*\d+[A-Z]*\s+(?:(?:re-?)?numbered|ins\.|omitted)"
    r"|(?:The\s+)?(?:(?:first|second|third|last)\s+)?(?:sub-)?(?:sections?|clauses?|cls?\.|provisos?|explanations?|illustrations?|headings?|brackets?|words?|entry|paragraphs?)\b"
    r"[^—–\n]{0,90}\b(?:omitted|ins|inserted|subs|rep|added|(?:re-?)?(?:numbered|lettered))\b)"
)
_ENDS_OPEN = re.compile(r"(?:[^.)\]”\s]|\bw\.e\.f\.|\bs\.|\bss\.|\bNo\.)\s*$")  # a footnote that goes on in the next line
_MAX_FOOTNOTE_LINES = 4
_RULED = re.compile(r"struck\s+down|unconstitutional|ultra\s+vires", re.IGNORECASE)
# India Code prints what a State changed for itself after the section: "STATE AMENDMENT / Maharashtra / Amendment of section 156.—In section
# 156 ...", often longer than the section, and sections that only that State has ("379A").
_STATE_BLOCK = re.compile(r"(?m)^[ \t]*STATE[ \t]+AMENDMENTS?\b")
_REPEALED = re.compile(r"\[?[^\n\]]{0,110}\]\s*[.—–-]*\s*(?:Rep\.|Omitted)")  # listed as "[Repealed.]", or in a range: "161 to 165A"
_EDIT = re.compile(r"^(?:Amendments?|Insertion|Substitution|Omission)\s+of\b", re.IGNORECASE)
# The rule under a Gazette page header is a run of underscores, and the page's first line of text can follow it on
# the same line: drop the header, keep that text.
_GAZETTE_PAGE = re.compile(r"THE GAZETTE OF IN")
_GAZETTE_MASTHEAD = re.compile(r"(?m)^(?:vlk/kkj|EXTRAORDINARY\s*$)")
_GAZETTE_SIGNATURE = re.compile(r"(?m)^[—–]{4,}\s*$")
_MARGIN_WIDTH = 24  # marginal notes are set in a narrow column; the text itself runs to about 90 characters
_LIST_ITEM = re.compile(r"^\([a-zA-Z0-9]{1,5}\)")
_GAZETTE_HEADER = re.compile(r"(?im)^.*THE GAZETTE OF IN(?:.*_{5,}|.*$)")
_NOISE_LINE = re.compile(r"(?im)^(?:Sec\.\s*\d+\]?.*|\s*\d{1,3}\s*)$")
_RULE = re.compile(r"_{5,}")
_SCHEDULE_HEADING = re.compile(r"(?m)^[^\w\n]*(?:\d{1,2}\[)?(?:THE\s+)?(?:FIRST\s+)?SCHEDULE\b")
_ENACTED = re.compile(r"\b(?:BE\s+it\s+enacted\b|It\s+is\s+(?:hereby\s+)?enacted\b|do\s+HEREBY\s+ADOPT,\s+ENACT\b)[^:.]{0,200}[:.][\s—–―-]*")
_FIRST_SECTION = re.compile(r"(?m)^[^\n]{0,40}\b1\.")
_PUBLISHED = re.compile(r"published\s+for\s+general\s+information:[\s—–-]*")
_CONTENTS = re.compile(r"ARRANGEMENT\s+OF\s+SECTIONS")
_REASONS_HEADING = re.compile(r"\s*STATEMENT\s+OF\s+OBJECTS\s+AND\s+REASONS\b")
# Words that are followed by a number without starting a section ("Explanation 2.—").
_NOT_A_MARGIN = re.compile(r"^(?:Explanation|Exception|Illustration|Section|Article|Chapter|Part|Schedule|Order|Rule|Form)s?\b",
                           re.IGNORECASE)
_CONTENTS_ENTRY = re.compile(r"(?m)^[ \t]*(?:\d{0,2}\[)?(\d{1,3}(?:-(?=[A-Z]))?[A-Z]{0,3})\.[ \t]*((?:\d{0,2}\[)?[“\"‘\[]?[A-Z][^\n]+)")
# India Code: "Facts admitted need not be proved. –– No fact ..."
_INDIA_CODE_HEADING = re.compile(r"^(?P<heading>[A-Z][^\n]{2,160}?)\.\s*(?:––|—|–)\s*")

# Sections may be absent (repealed, renumbered) or inserted with letters.
_MAX_GAP = 4


@dataclass(frozen=True)
class ParsedSection:
    number: str          # "103", "65B"
    heading: str | None  # Marginal heading when the layout makes it recoverable
    text: str            # Section body, whitespace-normalised
    page: int            # 1-based page on which the section starts


@dataclass(frozen=True)
class ActText:
    """An Act taken apart. Only ``sections`` and ``schedules`` are the enacted rules; ``reasons`` is not law at all."""

    preamble: tuple[int, str] | None  # (page, title and preamble up to the enacting formula)
    sections: list[ParsedSection]
    schedules: list[tuple[int, str]]  # (page, text)
    reasons: list[tuple[int, str]]    # the Bill's Statement of Objects and Reasons, printed after some Acts


def _width(line: str) -> int:
    """Printed width: a word broken with a hyphen is one line here but was two on the page."""
    return max(map(len, re.split(r"[\x02-]", line)))


def _drop_marginal_notes(page: str) -> str:
    """A Gazette page without its furniture. In the PDF's text order the marginal notes of the whole page come last, so
    they would read as the end of the page's last section."""
    masthead = _GAZETTE_MASTHEAD.search(page)  # printed first, but often last in the text order
    enacted = _ENACTED.search(page)
    if masthead and not (enacted and masthead.start() < enacted.start()):
        page = page[:masthead.start()]
    signature = _GAZETTE_SIGNATURE.search(page)
    page = page[:signature.start()] if signature else page
    lines = [line.rstrip() for line in _RULE.sub("", _GAZETTE_HEADER.sub("", page)).split("\n")]
    end = len(lines)
    while end and _width(lines[end - 1]) <= _MARGIN_WIDTH and not _LIST_ITEM.match(lines[end - 1]):
        end -= 1
    # The last sentence of the text may itself end in a short line: "... within the meaning of this / section."
    while 0 < end < len(lines) and not re.search(r"[.;:—–]$", lines[end - 1]) and re.match(r"[a-z]", lines[end]):
        end += 1
    return "\n".join(lines[:end])


def _start_of_text(pages: list[str]) -> tuple[int, int] | None:
    """(page index, offset) just after the enacting formula, or None when there is none before a section 1."""
    for index, page in enumerate(pages):
        match = _ENACTED.search(page)
        if match:
            following = page[match.end():] + "\n" + "\n".join(pages[index + 1:index + 2])
            return (index, match.end()) if _FIRST_SECTION.search(following) else None
    return None


def _operative_text(pages: list[str]) -> list[str]:
    """The pages with everything before the first section blanked, so page numbers stay right."""
    if any(_GAZETTE_PAGE.search(page) for page in pages):
        pages = [_drop_marginal_notes(page) for page in pages]
    start = _start_of_text(pages)
    if start is None:
        return pages
    index, offset = start
    return [*[""] * index, pages[index][offset:], *pages[index + 1:]]


def _clean(text: str) -> str:
    text = _RULE.sub("", _NOISE_LINE.sub("", _GAZETTE_HEADER.sub("", text)))
    # Amendment footnotes ("1. Subs. by Act 4 of 1938 ...") sit at page bottoms, some of them over several lines.
    lines: list[str] = []
    printed = text.split("\n")
    at = 0
    while at < len(printed):
        numbered = re.match(r"^\s*\d{1,2}\.\s*", printed[at])
        if not (numbered and _FOOTNOTE_START.match(printed[at][numbered.end():])):
            lines.append(printed[at])
            at += 1
            continue
        end = at + 1
        while end < min(at + _MAX_FOOTNOTE_LINES, len(printed)) and _ENDS_OPEN.search(printed[end - 1]) and printed[end].strip() \
                and not re.match(r"^\s*\d{1,2}(?:\.|\s*$)", printed[end]):
            end += 1
        if _RULED.search(" ".join(printed[at:end])):  # says that a court struck something down: a reader has to see that
            lines += printed[at + 1:end]
        at = end
    return re.sub(r"[ \t]+", " ", "\n".join(lines))


@dataclass(frozen=True)
class _Candidate:
    boundary: int    # Where the previous section ends (start of this line)
    body_start: int  # Where this section's text begins (after "103.")
    num: int
    suffix: str
    margin: str      # Marginal-heading words before the number, if any
    doubtful: bool = False  # A reading that only counts when no better one fits

    @property
    def key(self) -> tuple[int, str]:
        return (self.num, self.suffix)

    @property
    def label(self) -> str:
        return f"{self.num}{self.suffix}"


def parse_sections(pages: list[str], *, min_sections: int = 5) -> list[ParsedSection]:
    """Return sections in order. Empty when the text does not look like a statute."""
    gazette = any(_GAZETTE_PAGE.search(page) for page in pages)
    cleaned = [_clean(page) for page in _operative_text(pages)]
    offsets: list[int] = []
    position = 0
    for page in cleaned:
        offsets.append(position)
        position += len(page) + 1
    full = "\n".join(cleaned)

    listed = _contents(pages)
    blocks = [m.start() for m in _STATE_BLOCK.finditer(full)] if listed else []
    central: set[str] = set()  # sections found under the heading that the contents list gives them
    last_central = -1
    candidates: list[_Candidate] = []
    for match in _CANDIDATE.finditer(full):
        following = full[match.end(): match.end() + 120]
        if _FOOTNOTE_START.match(following):
            continue
        margin = (match.group("margin") or "").strip()
        if margin and (re.search(r"\d", margin) or _NOT_A_MARGIN.match(margin) or _EDIT.match(margin)):
            continue
        label = match.group("num") + match.group("suffix").removeprefix("-")
        titled = _same_heading(listed.get(label, ""), following)
        if any(last_central < block < match.start() for block in blocks) and (
                label in central or not titled and (label in listed or match.group("suffix")) and not _REPEALED.match(following)):
            continue  # what a State changed for itself: a section again, or one that the Act does not have
        if titled or not match.group("suffix"):
            central.add(label)
            last_central = match.start()
        candidates.append(_Candidate(
            boundary=match.start(),
            body_start=match.end(),
            num=int(match.group("num")),
            suffix=match.group("suffix").removeprefix("-"),
            margin=margin,
        ))
        glued = match.group("num")
        if len(glued) == 3 and glued[1] != "0" and not match.group("bracket"):
            # "392." may be footnote mark 3 on section 92 (CPC). The chain below keeps whichever reading fits.
            candidates.append(replace(candidates[-1], num=int(glued[1:]), doubtful=True))
    if not candidates:
        return []

    starts = sorted({c.boundary for c in candidates})
    next_start = dict(zip(starts, [*starts[1:], len(full)], strict=True))
    spans = [next_start[c.boundary] - c.boundary for c in candidates]
    weights = [0.01 if c.doubtful else 1.0 + min(span, 4000) / 4000 for c, span in zip(candidates, spans, strict=True)]

    # Longest weighted chain where each step advances the section number by a
    # statute-like amount. O(n * window) with a bounded look-back.
    best = list(weights)
    previous = [-1] * len(candidates)
    for i, current in enumerate(candidates):
        for j in range(max(0, i - 400), i):
            earlier = candidates[j]
            advances = current.key > earlier.key and current.num - earlier.num <= _MAX_GAP
            if advances and best[j] + weights[i] > best[i]:
                best[i] = best[j] + weights[i]
                previous[i] = j
    end = max(range(len(candidates)), key=best.__getitem__)
    chain = []
    while end != -1:
        chain.append(end)
        end = previous[end]
    chain.reverse()
    if len(chain) < min_sections:
        return []

    sections: list[ParsedSection] = []
    for position_in_chain, index in enumerate(chain):
        candidate = candidates[index]
        stop = candidates[chain[position_in_chain + 1]].boundary if position_in_chain + 1 < len(chain) else len(full)
        body = re.sub(r"\s+", " ", full[candidate.body_start:stop]).strip()
        heading = candidate.margin[:-1] if candidate.margin.endswith(".") else None
        heading_match = None if gazette else _INDIA_CODE_HEADING.match(body)  # the Gazette prints headings in the margin
        if heading is None and heading_match and len(heading_match.group("heading").split()) <= 20:
            heading = heading_match.group("heading").strip().removesuffix("]")
            body = body[heading_match.end():].strip()
        page_number = max(i for i, offset in enumerate(offsets) if offset <= candidate.boundary) + 1
        sections.append(ParsedSection(number=candidate.label, heading=heading, text=body, page=page_number))
    return sections


def split_act(pages: list[str]) -> ActText:
    """Take an Act apart. Schedules are tables and forms and the Statement of Objects and Reasons is the mover's
    explanation: left in place, both would end up in the last section's text."""
    reasons_at = next((i for i, page in enumerate(pages) if _REASONS_HEADING.match(page)), len(pages))
    reasons = [(i + 1, pages[i]) for i in range(reasons_at, len(pages)) if pages[i].strip()]
    pages = pages[:reasons_at]
    start = _start_of_text(pages)
    preamble = None
    if start:
        text = pages[start[0]][:start[1]]
        published = _PUBLISHED.search(text)  # the Gazette's own announcement comes first
        preamble = (start[0] + 1, text[published.end() if published else 0:].strip())

    schedules: list[tuple[int, str]] = []
    sections = parse_sections(pages)
    if sections:
        for index in range(sections[-1].page - 1, len(pages)):
            heading = _SCHEDULE_HEADING.search(pages[index])
            if heading:
                first = pages[index][heading.start():]
                schedules = [(index + 1, first), *((i + 1, pages[i]) for i in range(index + 1, len(pages)))]
                sections = parse_sections([*pages[:index], pages[index][:heading.start()]])
                break
    schedules = [(page, _RULE.sub("", _GAZETTE_HEADER.sub("", text)).strip()) for page, text in schedules]
    return ActText(preamble, sections, [s for s in schedules if s[1]], reasons)


def _words(text: str) -> set[str]:
    return set(re.findall(r"[a-z]{3,}", text.lower()))


def _same_heading(listed: str, found: str) -> bool:
    """Whether a text begins like the heading in the contents list."""
    expected, words = _words(listed), _words(found[: len(listed) + 20])
    return bool(expected) and len(expected & words) >= 0.5 * len(expected)


def _contents(pages: list[str]) -> dict[str, str]:
    """The Act's own arrangement of sections: number -> heading; empty if it has none before the enacting formula."""
    start = _start_of_text(pages)
    listed: dict[str, str] = {}
    contents = pages[: start[0]] if start else []
    # A list of amending Acts, numbered too, may come first.
    first = next((i for i, page in enumerate(contents) if _CONTENTS.search(page)), 0)
    for page in contents[first:]:
        for number, heading in _CONTENTS_ENTRY.findall(page):
            listed.setdefault(number.replace("-", ""), heading)  # Orders and rules, listed after the sections, reuse the numbers
    return listed


def heading_mismatches(pages: list[str], sections: list[ParsedSection]) -> tuple[int, list[str]]:
    """Compare the headings found with the Act's own arrangement of sections: (number compared, sections that differ).

    A parser that slips by one section still returns a complete-looking list of numbers; its headings give it away.
    """
    listed = _contents(pages)
    compared, different = 0, []
    for section in sections:
        expected, found = _words(listed.get(section.number, "")), _words(section.heading or "")
        if expected and found:
            compared += 1
            if len(expected & found) < 0.5 * min(len(expected), len(found)):
                different.append(section.number)
    return compared, different
