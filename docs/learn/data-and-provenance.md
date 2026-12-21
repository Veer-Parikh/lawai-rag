# Learn: data acquisition and provenance

Phase 1 turns public legal sources into a registry of documents that later phases can trust. A RAG system is
only as honest as its corpus: if you cannot say where a chunk came from, when it was fetched and whether its
text is complete, you cannot cite it. This note explains the ideas behind the code in `sources/` and `ingest/`.

## The pipeline in one picture

```text
discover ──► fetch ──► raw store (immutable) ──► DocumentRecord ──► registry ──► normalize ──► page-mapped text
   │           │                                                       │
   │      PoliteClient                                            stage ledger (what is done, what failed)
   └─ manifests, S3 indexes, report pages, or the owner's inbox
```

Each source is an **adapter** with three methods: `discover` lists what exists, `fetch` brings one item into
the raw store, and `records` describes the documents inside it. One runner (`ingest/acquire.py`) drives every
adapter the same way, so resuming, disk checks, metrics and failure reports are written once.

## Raw files are immutable

`RawStore` never overwrites a file. If a source publishes new bytes under the same name, the new copy is stored
as `name@<first 12 hex of sha256>.ext` next to the old one. Two reasons:

- **Reproducibility.** An answer cites a document version. If the file under it could change, the citation
  would silently point at different text.
- **Change detection for free.** A new version is a new hash. `DocumentRegistry.upsert` records it in
  `document_versions` and resets the normalisation state, so only that document is processed again.

Downloads go to `raw/.partial/` first and move into place only when complete and checked (the first bytes must
look like a PDF, a tar or a parquet file). A half-written file can never be registered.

## The registry and the ledger

- The **registry** (`documents.sqlite3`) answers "what do we have?": one `DocumentRecord` per document with
  its provenance (source URL, publisher, licence, attribution, sha256, raw path) and legal dates. The record
  validates itself: a non-https URL, a naive timestamp or a judgment filed under the India Code authority are
  rejected when the record is created, not discovered months later.
- The **ledger** (`ingest_ledger.sqlite3`) answers "what have we done?": one row per item and stage
  (`acquire`, `normalize`) with `done`, `failed` or `skipped`. A run skips items that are `done`, so stopping
  halfway (Ctrl-C, a full disk, a flaky network) costs nothing: run it again.

Keeping the two apart matters. The registry is the product's view; the ledger is the pipeline's bookkeeping,
and a failure there never produces a half-filled record.

## Polite crawling

`PoliteClient` is the only way the code talks to a source:

- **Per-host spacing** (`BL_SOURCES__MIN_INTERVAL_S`, 1 s): requests to one host are spaced out even when
  many items are queued.
- **Retries with backoff** on 429, 5xx and network errors, waiting `2, 4, 8 …` seconds or the server's
  `Retry-After`, whichever is longer. Other 4xx errors fail at once: retrying a 404 or 403 helps nobody.
- **Range resume**: an interrupted 400 MB download continues from the byte it reached.
- **Redirects checked hop by hop**: a redirect to a host outside the allowlist is refused.
- **A generic User-Agent** with no project or personal name.

### When a source says no

Reading the terms before the first request changed this phase. India Code allows single copies for personal
research but forbids systematic extraction and API use without written permission. MHA and PIB answer 403 to
any automated client. So `access.yaml` marks those hosts `manual`, and the registry refuses them before a
request is made. The owner downloads single copies in a browser; `ingest/inbox.py` recognises each file (by
name, or by the title on its first page) and files it in the raw store. The pipeline after that point is the
same as for downloaded files. A 403, a bot check or a TLS error is an answer, not an obstacle to engineer
around (rule R13).

## Bulk data without unpacking it

The Supreme Court set on AWS is one tar archive per year (up to ~1 GB) with a JSON index and a metadata
parquet file. The adapters:

- read the **index** to plan downloads and check free disk space before starting;
- read the **tar in memory**, member by member (`tarfile` streaming), hashing each PDF. Nothing is
  extracted, so no file path inside an archive can land somewhere unexpected;
- read the **parquet** with a column whitelist. The metadata includes `raw_html` with advocates' phone
  numbers and e-mail addresses; it is never loaded, not even to be dropped later.

## Page maps and why anchors need them

`normalize.py` writes each document's text with pages separated by form feeds (`\f`), plus a `.pages.json`
with each page's character offsets. Phase 2 chunks the text; a chunk's offsets then map back to a page, so a
citation can say "page 34" and a reader can check it. Without the page map, every citation would point at a
whole 400-page Act.

Normalisation also strips repeated headers and footers (lines found on at least half the pages, with digits
normalised so "Page 12" matches "Page 13"). Otherwise every chunk would start with the same running header,
and lexical search would rank it highly for every query.

## OCR flagging instead of silent emptiness

A scanned page has no text layer. The cheap mistake is to store an empty string and move on: the document
looks ingested but can never be retrieved. Instead each page with fewer than `BL_INGEST__MIN_CHARS_PER_PAGE`
characters is OCR'd when Tesseract is installed. Otherwise the document is marked `needs_ocr` (all pages
empty) or `partial` (some), and the ledger marks it `skipped`, so it is retried once OCR is available. The
report shows these counts per tier.

## Citations as metadata

`citations.py` finds statements like "Section 302 read with Section 34 of the IPC" or "Article 21 of the
Constitution" in judgment text and stores them as `act:IPC:s302`, `act:COI:a21`. That powers filters in later
phases ("judgments citing BNS 103"). The extractor prefers precision: when it cannot tell which Act a section
belongs to, it records nothing rather than guessing.

## Things to try

1. Re-run a stage: `python -I -m bharat_law.ingest.acquire --source t3` a second time. Every tar is `done`
   in the ledger, so the run makes only the index requests and finishes in seconds.
2. Corrupt a raw file: copy a small PDF from `raw/t2/lci/`, append a byte to the original, then run
   `python -I -m bharat_law.ingest.report --check-provenance`. It names the record whose sha256 no longer
   matches. Restore the copy and run it again: exit 0.
3. Watch the polite client: run `acquire --source t2 --limit 3` and read the log timestamps; requests to
   one host are a second apart.
4. Look at a page map: open a `.pages.json` under `normalized/t3/` and find the page of a phrase you see in the
   `.txt`.

## Where the code is

| Idea | Code |
| --- | --- |
| Access policies, allowlist | `src/bharat_law/sources/registry.py`, `sources/manifests/access.yaml` |
| Polite HTTP | `src/bharat_law/sources/http.py` |
| Immutable raw store | `src/bharat_law/sources/raw.py` |
| Adapters | `sources/base.py`, `sources/manifests.py`, `t0.py`, `t1.py`, `t2.py`, `sc_aws.py`, `hc_aws.py` |
| Registry, ledger, runner | `src/bharat_law/ingest/documents.py`, `ledger.py`, `acquire.py` |
| Manual downloads | `src/bharat_law/ingest/inbox.py` |
| Text, page maps, OCR flags | `src/bharat_law/ingest/normalize.py` |
| Citations | `src/bharat_law/ingest/citations.py` |
| Counts and provenance check | `src/bharat_law/ingest/report.py` |
