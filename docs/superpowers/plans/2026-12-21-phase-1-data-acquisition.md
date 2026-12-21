# Phase 1: Data Acquisition and Normalisation Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

> **Amended during execution (2026-12-21), see [ADR-0005](../../decisions/0005-acquisition-contracts.md):**
> India Code's terms forbid systematic extraction and API use without written permission, so Tasks 6–7 were
> redesigned. India Code (and later MHA and PIB, which refuse automated clients) are manual-only hosts: the
> owner downloads single copies into an inbox and `ingest/inbox.py` imports them. There is no India Code API
> client. T0 and T1 are curated manifests (T1: 20 central Acts, the Constitution and the CPC, not every central
> Act). The change watch polls only automated hosts. Every deviation is ledgered as a ruling and listed in the
> [Phase 1 audit](../../audits/2026-12-21-phase-1.md).

**Goal:** Download the T0–T3 corpus with full provenance, keep every raw file immutable, and turn each document
into page-mapped plain text with an honest extraction status. That gives Phase 2 (chunking, embedding, indexing)
a registry of documents it can trust. T4 (High Courts) is built and dry-run only.

**Architecture:** each source is an adapter (`discover` → `fetch` → `records`) driven by one resumable runner. The
runner fetches through a polite HTTP client into an immutable raw store and registers one `DocumentRecord` per
document in a SQLite registry. A per-stage ledger makes every run resumable and every failure visible.
Normalisation reads raw PDFs (also inside tar archives, without extracting them), HTML and text. It strips
repeated headers and footers, writes text plus a page map, and flags pages that need OCR instead of leaving
them silently empty. A citation extractor turns "u/s 302 IPC" into anchors (`act:IPC:s302`) for judgments.

**Tech Stack:**

- httpx (sync client, `MockTransport` in tests), pypdfium2 (PDF text), beautifulsoup4 with the stdlib
  `html.parser` (HTML), pyarrow (parquet metadata), PyYAML (manifests), tarfile (stdlib).
- Optional extra `ocr`: pytesseract + Pillow (needs the Tesseract binary).
- Sources: India Code's DSpace 9 REST API, the Gazette of India, Law Commission of India, Sansad, MHA, PIB, and
  the public AWS Open Data buckets for Supreme Court and High Court judgments (CC-BY-4.0).

**Spec:** [docs/superpowers/specs/2026-12-21-rag-learning-revamp-design.md](../specs/2026-12-21-rag-learning-revamp-design.md)
(§3 licences, §5.1 scope and data plan, §5.2 anchors, §5.4 stages, §8 scraping risk).
**Roadmap:** [2026-12-21-revamp-roadmap.md](2026-12-21-revamp-roadmap.md), Phase 1.

**Branch:** create `revamp/phase-1` from `revamp/phase-0` before Task 1 (from `main` if Phase 0 has been merged
by then). All commits in this plan go on that branch.

**Facts this plan relies on (checked 2026-12-21):**

| Source | Fact |
| --- | --- |
| Disk | C: has 7.2 GB free; D: has 191 GB free. All Phase 1 data lives under `D:/bharat-law/data`. |
| India Code | Moved to `https://indiacode.gov.in`, now DSpace 9.1 with a public REST API at `/server/api`. `robots.txt` answers 500 (no published policy). Search: `/server/api/discover/search/objects?dsoType=ITEM&scope=<collection uuid>&query=...&page=N&size=100`. Files: `/server/api/core/items/{uuid}/bundles?embed=bitstreams`, then `/server/api/core/bitstreams/{uuid}/content`. The `ORIGINAL` bundle holds the English PDF (`a2023-47.pdf`, `A1860-45.pdf`, `1974-2.pdf`) and the Hindi one (`hh202347.pdf`). |
| India Code collections | Central "Acts" `69a0c1fb-7b22-4481-b16a-1dc59b5d02e6` (848 items), "Repeal Acts" `51639377-cbe3-4c6d-91bb-7823ed0ecd14`, "Constitution of India" `d5475e8d-1998-4ac8-8694-82f941074bb7` (27 items). BNS, BNSS, BSA are in Acts; IPC, CrPC, IEA only in Repeal Acts. |
| India Code items | IPC `972afbe0-a2de-415d-9df5-8d70038056ad` ("The Indian Penal Code, 45 of 1860 (Rep., Act 45 of 2023)"), CrPC `973d60aa-105c-4a2f-94f1-7640f0b5d6a7` ("The Code of Criminal Procedure 1973, 02 of 1974 (Rep., Act 46 of 2023)"), IEA `b62073e0-4d33-4348-8eda-d92af40af24b` ("The Indian Evidence Act, 1872, 1 of 1872 (Rep., Act 47 of 2023)"), BSA `9e461245-2c13-4171-9d9d-267425c01e1d`. BNS and BNSS UUIDs are resolved in Task 7. State copies of IPC/CrPC exist in state communities and are never used. |
| AWS SC | `https://indian-supreme-court-judgments.s3.amazonaws.com`, no credentials, CC-BY-4.0. `data/tar/year=YYYY/english/english.index.json` lists `parts[{name, files[]}]`; tars are `english.tar` plus `part-<timestamp>.tar`. `metadata/parquet/year=YYYY/metadata.parquet` (~1 MB/year), with columns title, petitioner, respondent, description, judge, author_judge, citation, case_id, cnr, decision_date, disposal_nature, court, available_languages, raw_html, path, nc_display, scraped_at, year. `path` is the PDF stem (`2023_10_1001_1009` ↔ `2023_10_1001_1009_EN.pdf`). English tars total 21,648 MB for 1950–2026. |
| AWS HC | `https://indian-high-court-judgments.s3.amazonaws.com`: `data/tar/year=Y/court=C/bench=B/` (`data.tar`, `part-*.tar`, `data.index.json`), `metadata/parquet/year=Y/court=C/bench=B/metadata.parquet`. Court codes such as `27_1` (Bombay), `7_26` (Delhi). Dedupe key (cnr, decision_date, order_number). **`raw_html` contains advocates' phone numbers and emails.** |
| Law Commission | `https://lawcommissionofindia.nic.in/law-commission-reports/` and `report_*` pages link report PDFs on `cdnbbsr.s3waas.gov.in`. |
| Local Python | pypdfium2 5.15.2 is already installed (a pdfplumber dependency); its API is `PdfDocument(bytes)` → `page.get_textpage().get_text_bounded()` and it is not thread-safe, so use processes. pyarrow 26 needs NumPy ≥ 2 (the venv has 1.26.4). beautifulsoup4 is not installed. |

**Changes from the roadmap (recorded in ADR-0005 in Task 11):**

| Roadmap says | This plan does | Why |
| --- | --- | --- |
| PDF text with pdfplumber | pypdfium2 | Several times faster on ~35k judgment PDFs, and already installed. pdfplumber goes when `ingest/pdf.py` is deleted (Task 6). |
| `DocumentStore` in `ingest/documents.py` | `DocumentRegistry` | `legal/store.py` already defines `DocumentStore` (the legal catalog). |
| `discover() -> list[SourceItem]`, `fetch(item) -> RawFile` | `discover(ctx)`, `fetch(ctx, item)`, plus `records(item, raw, retrieved_at)` | One tar archive holds hundreds of judgments, so a fetched file maps to many records. |
| MHA correspondence tables in T0 | The crosswalk source (WBJA primer) filed as T2, `doc_type="table"` | It is explanatory material (rule R1). The crosswalk seed itself is unchanged. |

## Global Constraints

- **Data location:** `BL_PATHS__DATA_DIR=D:/bharat-law/data` in the owner's `.env`. Tests never touch a real data
  directory; they use `tmp_path`. `PathSettings` gains `raw_dir = data_dir / "raw"`,
  `normalized_dir = data_dir / "normalized"` and `cache_dir = data_dir / "cache"`.
- **Raw files are immutable.** Never overwrite a file under `raw/`. Different content for the same name is stored
  as `<stem>@<sha256[:12]><suffix>`. Unfinished downloads live only under `raw/.partial/` and are never registered.
- **Polite fetching:** at least `BL_SOURCES__MIN_INTERVAL_S` (default 1.0 s) between requests to one host. Retry
  429, 5xx and transport errors at most `BL_SOURCES__MAX_RETRIES` (default 3) times with backoff 2, 4, 8 s, or the
  server's `Retry-After` when it is longer. Timeout `BL_SOURCES__TIMEOUT_S` (default 60 s).
- **User-Agent** default `research-crawler/1.0 (non-commercial legal research)`. It must not contain the project's
  name or anything that identifies the owner (privacy rule for requests to outside services).
- **Allowlisted HTTPS only.** Every URL is checked against the source registry's allowlist before any request.
- **Terms:** India Code, Gazette, MHA and Law Commission terms pages are read before their first bulk run
  (Tasks 6–8). If a page forbids automated download, stop that adapter and ask the owner.
- **PII:** `raw_html` from the AWS metadata is never read into memory, stored or logged. `DocumentRecord.extra`
  accepts only whitelisted keys.
- **Untrusted data:** downloaded files are data, never code. Tar archives are read member by member in memory and
  never extracted to disk. CLIs that read downloads run as `python -I -m ...`.
- **Fail loudly (R6):** a failed fetch or normalisation is a ledger row with a reason. The CLI prints it and exits
  1. "Needs OCR" and "manual download needed" are explicit statuses, never empty success.
- **Authority values:** `gazette` and `india_code` (T0, T1), `explanatory` (T2: Law Commission, Standing
  Committee, MHA, PIB, training material), `judgment` (T3, T4). Tier and authority must agree (spec §5.1 rules).
- **Licences:** T3/T4 records carry `licence="CC-BY-4.0"` and the dataset attribution. Government sources carry
  the publisher's terms as read in Tasks 6–8.
- **Settings and flags:** every tunable is a `Settings` field; new flags `BL_FLAGS__INGEST__STRIP_BOILERPLATE` and
  `BL_FLAGS__INGEST__OCR_FALLBACK` (both default `true`). Pipeline steps run inside `stage("source.fetch", ...)`
  and `stage("ingest.normalize", ...)`. One new counter `bl_ingest_documents_total{tier,stage,status}`.
- **Dependencies added:** `pypdfium2>=5.0`, `beautifulsoup4>=4.12`, `pyarrow>=17`, `numpy>=2`, `pyyaml>=6`;
  optional extra `ocr = ["pytesseract>=0.3.10", "pillow>=10"]`. `pdfplumber` is removed in Task 7, when
  `ingest/pdf.py` is deleted.
- UTF-8 everywhere; `ruff check src tests` and `mypy` stay clean; unit tests need no network.

## Review Focus

- **The disk fills mid-download.** A run checks free space before every fetch and stops with
  `InsufficientDiskSpace`. A half-written file stays in `raw/.partial/` and is never registered. Tests: Task 1
  `test_free_space_floor_raises`; Task 3 `test_disk_floor_stops_the_run_before_fetching` and
  `test_partial_download_is_never_registered`.
- **An interrupted run is restarted.** Nothing already fetched is fetched again, nothing is registered twice, and
  a half-downloaded file resumes with an HTTP Range request. Tests: Task 1
  `test_range_resume_appends_to_part_file`; Task 3 `test_rerun_skips_fetched_items`.
- **A scanned PDF has no text layer.** Its pages are flagged `needs_ocr` (or OCR'd when enabled), never
  registered as `ok` with empty text. Test: Task 4 `test_image_only_pdf_is_needs_ocr_not_ok`.
- **A site serves an HTML error page where a PDF should be.** It is rejected before reaching the raw store.
  Test: Task 1 `test_html_error_page_served_as_pdf_is_rejected`.
- **Citation near-misses.** "302" and "304" never merge; a section with no named Act ("Section 34 of the Act")
  and sections of unknown Acts are skipped rather than guessed. Tests: Task 5
  `test_near_miss_sections_stay_distinct` and `test_unnamed_or_unknown_acts_are_skipped`.

---

### Task 1: Settings, dependencies, source allowlist, polite HTTP client, raw store

**Files:**

- Modify: `pyproject.toml`, `src/bharat_law/core/config.py`, `src/bharat_law/core/flags.py`, `.env.example`
- Create: `src/bharat_law/sources/registry.py`, `src/bharat_law/sources/http.py`, `src/bharat_law/sources/raw.py`
- Test: `tests/unit/core/test_config.py` (add), `tests/unit/sources/test_registry.py`,
  `tests/unit/sources/test_http.py`, `tests/unit/sources/test_raw.py`

**Interfaces:**

- Consumes: `Settings`, `get_logger`, `stage`.
- Produces:
  - `class SourcesSettings(BaseModel)`: `user_agent: str`, `min_interval_s: float = 1.0`,
    `timeout_s: float = 60.0`, `max_retries: int = 3`, `min_free_gb: float = 10.0`,
    `http_cache_ttl_hours: float = 24.0`, `sc_year_from: int = 1950`, `sc_year_to: int | None = None`,
    `t4_courts: list[str] = []`, `t4_years: list[int] = []`. It becomes `Settings.sources`.
  - `class IngestSettings(BaseModel)`: `normalize_workers: int = 6`, `min_chars_per_page: int = 25`. It becomes
    `Settings.ingest`.
  - `PathSettings.raw_dir`, `.normalized_dir`, `.cache_dir` (properties).
  - `class IngestFlags(BaseModel)`: `strip_boilerplate: bool = True`, `ocr_fallback: bool = True`. It becomes
    `Flags.ingest`.
  - `sources/registry.py`: `DEFAULT_ALLOWED_HOSTS: frozenset[str]` (`indiacode.gov.in`, `egazette.gov.in`,
    `mha.gov.in`, `pib.gov.in`, `lawcommissionofindia.nic.in`, `cdnbbsr.s3waas.gov.in`, `sansad.in`,
    `wbja.nic.in`, `calcuttahighcourt.gov.in`, `indian-supreme-court-judgments.s3.amazonaws.com`,
    `indian-high-court-judgments.s3.amazonaws.com`); `class DisallowedSource(ValueError)`;
    `class SourceRegistry: __init__(self, allowed_hosts: frozenset[str] = DEFAULT_ALLOWED_HOSTS)`,
    `validate_url(url: str) -> None`. A host matches when it equals an allowed host or ends with `"." + host`.
  - `sources/http.py`: `class FetchError(RuntimeError)` (with `.url` and `.status: int | None`),
    `class UnexpectedContent(FetchError)`, `Kind = Literal["pdf", "html", "tar", "parquet", "json", "any"]`,
    `class PoliteClient` with
    `__init__(self, settings: SourcesSettings, registry: SourceRegistry, *, transport: httpx.BaseTransport | None = None, sleep: Callable[[float], None] = time.sleep, clock: Callable[[], float] = time.monotonic, json_cache_dir: Path | None = None)`,
    `get(url: str) -> httpx.Response`, `get_json(url: str) -> Any`,
    `download(url: str, dest: Path, *, kind: Kind = "any") -> int` (final file size in bytes), `close() -> None`; it is also a
    context manager.
  - `sources/raw.py`: `Tier = Literal["t0", "t1", "t2", "t3", "t4"]`,
    `@dataclass(frozen=True) class RawFile: relative: str; path: Path; sha256: str; size: int` (`relative` is
    POSIX and includes the tier, e.g. `t0/india_code/BNS/a2023-45.pdf`),
    `class RawStore: __init__(self, root: Path)` (kept as `.root`), `partial_path(key: str) -> Path` (`root/.partial/<sha256(key)[:16]>`),
    `adopt(tier: Tier, relative: str, source: Path) -> RawFile`, `put_bytes(tier: Tier, relative: str, data: bytes) -> RawFile`,
    `resolve(relative: str) -> Path`; `class InsufficientDiskSpace(RuntimeError)`;
    `ensure_free_space(path: Path, *, min_free_gb: float, needed_bytes: int = 0, disk_usage: Callable[[Path], Any] = shutil.disk_usage) -> None`.

- [ ] **Step 1: Add the dependencies and install**

`pyproject.toml`: add the five packages and the `ocr` extra from Global Constraints. Run
`pip install -e ".[dev]"`, then `pip check`.
Expected: install succeeds; `python -c "import numpy, pyarrow, bs4, pypdfium2, yaml; print(numpy.__version__)"`
prints `2.` followed by a minor version. `pip check` may list conflicts only for legacy-only packages
(streamlit, pydeck); record any other conflict as a ruling.

- [ ] **Step 2: Write the failing tests**

```python
# tests/unit/core/test_config.py (add)
def test_sources_and_ingest_defaults():
    s = Settings(_env_file=None)
    assert s.sources.min_interval_s == 1.0 and s.sources.max_retries == 3
    assert "bharat" not in s.sources.user_agent.lower()
    assert s.paths.raw_dir == s.paths.data_dir / "raw"
    assert s.paths.normalized_dir == s.paths.data_dir / "normalized"
    assert s.flags.ingest.ocr_fallback is True and s.ingest.min_chars_per_page == 25
```

```python
# tests/unit/sources/test_registry.py
@pytest.mark.parametrize("url", ["http://indiacode.gov.in/a.pdf", "https://example.com/a.pdf",
                                 "https://indiacode.gov.in.evil.com/a.pdf", "file:///etc/passwd"])
def test_rejects_plain_http_and_unlisted_hosts(url):
    with pytest.raises(DisallowedSource):
        SourceRegistry().validate_url(url)

def test_accepts_listed_hosts_and_subdomains():
    SourceRegistry().validate_url("https://indiacode.gov.in/server/api")
    SourceRegistry().validate_url("https://www.mha.gov.in/en/x.pdf")
```

```python
# tests/unit/sources/test_http.py — every test builds PoliteClient with httpx.MockTransport,
# fake sleep (appends to a list) and a fake clock (advanced by fake sleep).
def test_sends_configured_user_agent(): ...              # handler asserts request.headers["user-agent"] == settings.user_agent
def test_spaces_requests_to_the_same_host(): ...         # two GETs to indiacode.gov.in -> sleeps == [1.0]; a third to pib.gov.in adds no sleep
def test_retries_429_honouring_retry_after(): ...        # 429 with Retry-After: 7, then 200 -> 200 returned, 7 in sleeps
def test_gives_up_after_max_retries(): ...               # 503 x4 -> FetchError with .status == 503; handler called 4 times
def test_404_is_not_retried(): ...                       # 404 -> FetchError, 1 call
def test_html_error_page_served_as_pdf_is_rejected(tmp_path):
    # 200 with body b"<html><body>Service Unavailable</body></html>" and kind="pdf"
    # -> UnexpectedContent; neither dest nor dest.with_suffix(dest.suffix + ".part") exists afterwards
def test_range_resume_appends_to_part_file(tmp_path):
    # dest.part holds b"%PDF-"; handler asserts request.headers["range"] == "bytes=5-" and answers 206 with b"1.7 rest"
    # -> dest.read_bytes() == b"%PDF-1.7 rest"; download() returns 13
def test_server_ignoring_range_restarts_the_file(tmp_path):
    # dest.part holds b"%PDF-"; handler answers 200 with the full body b"%PDF-1.7 full" -> dest holds exactly that
def test_get_json_uses_the_disk_cache_within_ttl(tmp_path): ...   # second call makes no request
def test_disallowed_url_makes_no_request(): ...          # DisallowedSource raised, handler never called
```

```python
# tests/unit/sources/test_raw.py
def test_adopt_moves_file_in_and_hashes_it(tmp_path): ...        # RawFile.relative == "t0/a/b.pdf", sha256 matches, source gone
def test_same_content_twice_is_one_file(tmp_path): ...           # second adopt returns the same RawFile, no "@" file created
def test_different_content_never_overwrites(tmp_path):
    first = store.put_bytes("t0", "a/b.pdf", b"%PDF-one")
    second = store.put_bytes("t0", "a/b.pdf", b"%PDF-two")
    assert first.path.read_bytes() == b"%PDF-one"
    assert second.relative == f"t0/a/b@{hashlib.sha256(b'%PDF-two').hexdigest()[:12]}.pdf"
@pytest.mark.parametrize("relative", ["../x.pdf", "/abs.pdf", "a/../../x.pdf", "C:/x.pdf"])
def test_relative_paths_must_stay_inside_the_store(tmp_path, relative): ...   # ValueError
def test_free_space_floor_raises(tmp_path):
    usage = lambda p: (100 * 2**30, 95 * 2**30, 5 * 2**30)
    with pytest.raises(InsufficientDiskSpace, match="5.0 GB free"):
        ensure_free_space(tmp_path, min_free_gb=10, disk_usage=usage)
```

- [ ] **Step 3: Run to verify they fail**

Run: `pytest tests/unit/core/test_config.py tests/unit/sources -q`
Expected: the new tests fail with `ModuleNotFoundError` (`bharat_law.sources.registry`, `.http`, `.raw`) and
`AttributeError` (`sources`); `test_crosswalk_tables.py` still passes.

- [ ] **Step 4: Implement settings, flags, `registry.py`, `http.py`, `raw.py` as specified**

- `download` writes to `dest + ".part"` in 1 MiB chunks. When the `.part` file exists, it sends
  `Range: bytes=<size>-` and appends on 206 or truncates on 200. It checks the first bytes against `kind`
  (`%PDF-`; `ustar` at offset 257 for tar; `PAR1` for parquet) before renaming `.part` to `dest`. On a mismatch it
  deletes the `.part` file and raises `UnexpectedContent`.
- Backoff is `max(2 ** (attempt + 1), Retry-After seconds)`.
- `get_json` caches under `json_cache_dir / sha256(url).json`, with a stored timestamp, for
  `http_cache_ttl_hours`.
- `adopt` hashes the source file, then `os.replace`s it in (same volume, since `.partial/` is under the same
  root).
- `ensure_free_space` fails when `free - needed_bytes < min_free_gb * 2**30`. Its message names the free GB to
  one decimal.

- [ ] **Step 5: Run to verify they pass, then lint**

Run: `pytest tests/unit/core/test_config.py tests/unit/sources -q`, then `ruff check src tests` and `mypy`
Expected: all pass; ruff and mypy clean.

- [ ] **Step 6: Commit**

```bash
git add pyproject.toml .env.example src/bharat_law/core src/bharat_law/sources tests/unit
git commit -m "feat(sources): polite allowlisted HTTP client, immutable raw store, sources/ingest settings"
```

---

### Task 2: DocumentRecord, DocumentRegistry and the stage ledger

**Files:**

- Create: `src/bharat_law/ingest/documents.py`, `src/bharat_law/ingest/ledger.py`
- Test: `tests/unit/ingest/__init__.py`, `tests/unit/ingest/test_documents.py`, `tests/unit/ingest/test_ledger.py`

**Interfaces:**

- Consumes: `Tier` from `sources/raw.py`, `Settings.paths.state_dir`.
- Produces:
  - `Authority = Literal["gazette", "india_code", "explanatory", "judgment"]`;
    `DocType = Literal["act", "constitution", "notification", "report", "handbook", "faq", "press_release", "judgment", "table"]`;
    `ExtractionStatus = Literal["pending", "ok", "ocr", "needs_ocr", "partial", "failed"]`;
    `ALLOWED_EXTRA_KEYS: frozenset[str]` = {`item_uuid`, `handle`, `givenid`, `act_number`, `ministry`,
    `department`, `so_number`, `report_number`, `nc_display`, `cnr`, `disposal_nature`, `judge`,
    `author_judge`, `petitioner`, `respondent`, `bench`, `metadata`, `attribution`}.
  - `class DocumentRecord(BaseModel, frozen=True)` with fields: `doc_id: str`, `tier: Tier`,
    `authority: Authority`, `doc_type: DocType`, `domain: str`, `title: str`, `source_url: str` (https only),
    `publisher: str`, `licence: str`, `retrieved_at: datetime` (timezone-aware, normalised to UTC),
    `sha256: str` (64 lowercase hex), `language: str = "en"`, `raw_path: str`, `raw_member: str | None = None`,
    `publication_date: date | None = None`, `enactment_date: date | None = None`,
    `decision_date: date | None = None`, `consolidated_as_of: date | None = None`, `court: str | None = None`,
    `case_id: str | None = None`, `citation: str | None = None`, `text_path: str | None = None`,
    `extraction_status: ExtractionStatus = "pending"`, `page_count: int | None = None`,
    `cited_sections: tuple[str, ...] = ()`, `extra: dict[str, str] = {}`.
    Validators: tier ↔ authority (`t0`/`t1` → `gazette`|`india_code`; `t2` → `explanatory`;
    `t3`/`t4` → `judgment`); `extra` keys ⊆ `ALLOWED_EXTRA_KEYS`.
  - `class DocumentRegistry: __init__(self, path: Path)`, `upsert(record: DocumentRecord) -> Literal["new", "updated", "unchanged"]`,
    `get(doc_id: str) -> DocumentRecord | None`, `iter(*, tier: Tier | None = None, status: ExtractionStatus | None = None) -> Iterator[DocumentRecord]`,
    `versions(doc_id: str) -> list[tuple[str, datetime]]` (sha256, retrieved_at; oldest first),
    `counts() -> dict[str, dict[str, int]]` (tier → extraction_status → n),
    `set_normalized(doc_id: str, *, text_path: str | None, status: ExtractionStatus, page_count: int | None, cited_sections: tuple[str, ...] = ()) -> DocumentRecord`;
    `document_registry(settings: Settings) -> DocumentRegistry` opens `state_dir / "documents.sqlite3"`.
    Different `sha256` for a known `doc_id` → `"updated"`, a new row in `document_versions`, and normalisation
    fields reset to `pending`. The same `sha256` → `"unchanged"` (no write).
  - `Stage = Literal["fetch", "normalize"]`; `class StageLedger: __init__(self, path: Path)`,
    `mark(key: str, stage: Stage, status: Literal["ok", "failed", "skipped"], *, sha256: str | None = None, detail: str = "") -> None`,
    `status(key: str, stage: Stage) -> str | None`, `done(key: str, stage: Stage, sha256: str | None = None) -> bool`
    (status `ok` and, when given, the same sha256), `failures(stage: Stage) -> list[tuple[str, str]]`;
    `stage_ledger(settings: Settings) -> StageLedger` opens `state_dir / "ingest_ledger.sqlite3"`.

The name `DocumentRegistry` avoids a clash with the legal catalog's `legal/store.py:DocumentStore`.

- [ ] **Step 1: Write the failing tests**

```python
# tests/unit/ingest/test_documents.py — `_record(**overrides)` builds a valid T0 record
def test_rejects_plain_http_source_and_naive_time():
    with pytest.raises(ValidationError): _record(source_url="http://indiacode.gov.in/x.pdf")
    with pytest.raises(ValidationError): _record(retrieved_at=datetime(2026, 12, 21, 10, 0))

@pytest.mark.parametrize("tier,authority", [("t3", "india_code"), ("t2", "gazette"), ("t0", "judgment"), ("t1", "explanatory")])
def test_tier_and_authority_must_agree(tier, authority):
    with pytest.raises(ValidationError): _record(tier=tier, authority=authority)

def test_extra_rejects_unlisted_keys_including_raw_html():
    with pytest.raises(ValidationError): _record(extra={"raw_html": "<p>advocate +91 98...</p>"})

def test_registry_roundtrips_non_ascii_title(tmp_path):
    reg = DocumentRegistry(tmp_path / "d.sqlite3")
    reg.upsert(_record(title="Bharatiya Nyaya Sanhita, 2023 — consolidated"))
    assert reg.get("indiacode:BNS").title.endswith("— consolidated")

def test_new_content_adds_a_version_and_resets_normalisation(tmp_path):
    assert reg.upsert(_record(sha256="a" * 64)) == "new"
    reg.set_normalized("indiacode:BNS", text_path="t0/x.txt", status="ok", page_count=3)
    assert reg.upsert(_record(sha256="b" * 64)) == "updated"
    assert [v[0] for v in reg.versions("indiacode:BNS")] == ["a" * 64, "b" * 64]
    assert reg.get("indiacode:BNS").extraction_status == "pending"

def test_same_content_is_unchanged(tmp_path): ...       # second identical upsert returns "unchanged"
def test_counts_by_tier_and_status(tmp_path): ...       # {"t0": {"pending": 1}, "t3": {"ok": 2}}
```

```python
# tests/unit/ingest/test_ledger.py
def test_done_needs_ok_status_and_matching_sha(tmp_path):
    led = StageLedger(tmp_path / "l.sqlite3")
    led.mark("indiacode:BNS", "normalize", "ok", sha256="a" * 64)
    assert led.done("indiacode:BNS", "normalize", "a" * 64)
    assert not led.done("indiacode:BNS", "normalize", "b" * 64)
    assert not led.done("indiacode:BNS", "fetch")

def test_latest_mark_wins_and_failures_are_listed(tmp_path):
    led.mark("sc:2023:english.tar", "fetch", "failed", detail="FetchError 503")
    assert led.failures("fetch") == [("sc:2023:english.tar", "FetchError 503")]
    led.mark("sc:2023:english.tar", "fetch", "ok", sha256="c" * 64)
    assert led.failures("fetch") == []
```

- [ ] **Step 2: Run to verify they fail**

Run: `pytest tests/unit/ingest -q`
Expected: FAIL with `ModuleNotFoundError: bharat_law.ingest.documents`

- [ ] **Step 3: Implement `documents.py` and `ledger.py` as specified**

SQLite tables:

- `documents(doc_id PRIMARY KEY, tier, extraction_status, sha256, record_json, updated_at)`, with an index on
  `(tier, extraction_status)`;
- `document_versions(doc_id, sha256, retrieved_at, raw_path, PRIMARY KEY(doc_id, sha256))`;
- `stage_ledger(key, stage, status, sha256, detail, updated_at, PRIMARY KEY(key, stage))`.

Records are stored as `model_dump_json()`. Open a connection per call, like `CrosswalkStore`.

- [ ] **Step 4: Run to verify they pass**

Run: `pytest tests/unit/ingest -q`
Expected: all pass

- [ ] **Step 5: Commit**

```bash
git add src/bharat_law/ingest tests/unit/ingest
git commit -m "feat(ingest): DocumentRecord with provenance validation, versioned DocumentRegistry, stage ledger"
```

---

### Task 3: Adapter protocol, acquire runner and dataset report

**Files:**

- Create: `src/bharat_law/sources/base.py`, `src/bharat_law/ingest/acquire.py`, `src/bharat_law/ingest/report.py`
- Modify: `src/bharat_law/core/metrics.py`
- Test: `tests/unit/ingest/test_acquire.py`, `tests/unit/ingest/test_report.py`

**Interfaces:**

- Consumes: everything from Tasks 1–2.
- Produces:
  - `sources/base.py`:
    - `@dataclass(frozen=True) class SourceItem: key: str; url: str; tier: Tier; raw_relative: str; kind: Kind; meta: Mapping[str, Any] = {}; size_hint: int | None = None`;
    - `@dataclass(frozen=True) class Unavailable: key: str; tier: Tier; reason: str; manual: bool = False` (a
      document that discovery found but cannot fetch: no English PDF, or a manual download that is not there);
    - `@dataclass class AcquireContext: settings: Settings; client: PoliteClient; raw: RawStore`;
    - `class SourceLayoutChanged(RuntimeError)`;
    - `class SourceAdapter(Protocol)` with `name: str`, `tier: Tier`,
      `discover(ctx: AcquireContext) -> Iterable[SourceItem | Unavailable]`,
      `fetch(ctx: AcquireContext, item: SourceItem) -> RawFile`,
      `records(item: SourceItem, raw: RawFile, retrieved_at: datetime) -> list[DocumentRecord]`;
    - `class HttpAdapter` (a base class) whose `fetch` calls
      `ensure_free_space(raw.root, min_free_gb=..., needed_bytes=item.size_hint or 0)`, downloads
      `item.url` to `ctx.raw.partial_path(item.key)` with `kind=item.kind`, and then
      `ctx.raw.adopt(item.tier, item.raw_relative, partial)`.
  - `ingest/acquire.py`:
    - `@dataclass class AcquireReport: source: str; discovered: int = 0; fetched: int = 0; skipped: int = 0; failed: int = 0; manual_missing: int = 0; registered: int = 0; bytes: int = 0; stopped: str | None = None`;
    - `acquire(adapter: SourceAdapter, ctx: AcquireContext, registry: DocumentRegistry, ledger: StageLedger, *, limit: int | None = None, dry_run: bool = False) -> AcquireReport`;
    - `ADAPTERS: dict[str, Callable[[Settings], SourceAdapter]]` (filled by Tasks 6–9);
    - `main(argv: list[str] | None = None) -> int`, CLI
      `python -I -m bharat_law.ingest.acquire --source NAME [--limit N] [--dry-run]`. Exit codes: 0 clean,
      1 any `failed` or `stopped`, 2 only `manual_missing`.
  - `core/metrics.py`: `INGEST_DOCUMENTS = Counter("bl_ingest_documents_total", ..., ["tier", "stage", "status"])`.
  - `ingest/report.py`:
    - `@dataclass class TierSummary: tier: str; documents: int; by_status: dict[str, int]; by_doc_type: dict[str, int]; date_min: date | None; date_max: date | None; raw_bytes: int`;
    - `summarize(registry: DocumentRegistry, raw: RawStore) -> list[TierSummary]`;
    - `check_provenance(registry: DocumentRegistry, raw: RawStore) -> list[str]` (one problem string per
      document: missing raw file, size mismatch, empty publisher/licence);
    - `main(argv) -> int`, CLI `python -I -m bharat_law.ingest.report [--markdown] [--check-provenance]`;
      `--check-provenance` exits 1 when there are problems.

Runner rules:

- **Already fetched:** an item whose key is `ledger.done(key, "fetch")` is skipped, with no request.
- **Failed fetch:** `FetchError`, `UnexpectedContent` and `SourceLayoutChanged` raised inside `fetch` or
  `records` are ledgered as `failed`, with `f"{type(exc).__name__}: {exc}"`, and the run continues.
- **Out of disk:** `InsufficientDiskSpace` stops the whole run (`report.stopped = "disk"`).
- **Unavailable:** `Unavailable` items are ledgered `failed`, or `skipped` with detail "manual download
  needed" when `manual`.
- **Each fetch** runs in `with stage("source.fetch", source=adapter.name)` and increments `INGEST_DOCUMENTS`.

- [ ] **Step 1: Write the failing tests**

```python
# tests/unit/ingest/test_acquire.py — FakeAdapter(HttpAdapter) yields 3 SourceItems for
# https://indiacode.gov.in/f/{n}.pdf (+ optionally one Unavailable); MockTransport serves b"%PDF-1.7 n" and counts calls.
def test_acquire_fetches_and_registers_records(ctx, registry, ledger):
    report = acquire(FakeAdapter(), ctx, registry, ledger)
    assert (report.fetched, report.registered, report.failed) == (3, 3, 0)
    assert all(ledger.done(f"fake:{n}", "fetch") for n in range(3))

def test_rerun_skips_fetched_items(ctx, registry, ledger, calls):
    acquire(FakeAdapter(), ctx, registry, ledger); before = calls.count
    report = acquire(FakeAdapter(), ctx, registry, ledger)
    assert (report.fetched, report.skipped, calls.count) == (0, 3, before)

def test_failed_item_is_recorded_and_others_continue(...): ...   # item 1 answers 404 -> failed == 1, registered == 2,
                                                                  # ledger.failures("fetch")[0][1].startswith("FetchError")
def test_unavailable_manual_items_count_separately(...): ...      # Unavailable(manual=True) -> manual_missing == 1, ledger "skipped"
def test_dry_run_downloads_nothing(...): ...                      # discovered == 3, calls.count == 0, registry empty
def test_limit_stops_after_n_items(...): ...                      # limit=2 -> fetched == 2
def test_disk_floor_stops_the_run_before_fetching(...): ...       # disk_usage patched to 1 GB free -> stopped == "disk", calls.count == 0
def test_partial_download_is_never_registered(...):
    # transport streams 5 bytes then raises httpx.ReadError -> failed == 1, registry empty,
    # a .part file exists under raw/.partial/, nothing exists under raw/t0/
def test_acquire_counts_documents_in_prometheus(...): ...         # bl_ingest_documents_total{tier="t0",stage="fetch",status="ok"} rises by 3
def test_cli_exit_codes(monkeypatch, ...): ...                    # ADAPTERS patched: clean -> 0, one failure -> 1, only manual -> 2
```

```python
# tests/unit/ingest/test_report.py
def test_summary_counts_statuses_types_and_date_range(tmp_path): ...  # two t3 judgments 2019-01-02 and 2023-05-06 -> date_min/max
def test_check_provenance_flags_missing_raw_file(tmp_path): ...        # record whose raw_path does not exist -> one problem naming doc_id
def test_markdown_output_has_one_row_per_tier(tmp_path, capsys): ...
```

- [ ] **Step 2: Run to verify they fail**

Run: `pytest tests/unit/ingest/test_acquire.py tests/unit/ingest/test_report.py -q`
Expected: FAIL with `ModuleNotFoundError: bharat_law.sources.base`

- [ ] **Step 3: Implement `base.py`, `acquire.py`, `report.py` and the counter as specified**

`main` builds the context from `get_settings()`: `PoliteClient(settings.sources, SourceRegistry(), json_cache_dir=settings.paths.cache_dir / "http")`,
`RawStore(settings.paths.raw_dir)`, `document_registry(settings)`, `stage_ledger(settings)`. It calls
`configure_logging()` and prints the report as one JSON line, plus each failure (key and reason) on its own line.

- [ ] **Step 4: Run to verify they pass**

Run: `pytest tests/unit/ingest -q`
Expected: all pass

- [ ] **Step 5: Commit**

```bash
git add src/bharat_law/sources/base.py src/bharat_law/ingest src/bharat_law/core/metrics.py tests/unit/ingest
git commit -m "feat(ingest): source adapter protocol, resumable acquire runner, dataset report CLI"
```

---

### Task 4: Normalisation (PDF, HTML, tar members, boilerplate, page map, OCR flag)

**Files:**

- Create: `src/bharat_law/ingest/normalize.py`, `tests/helpers/__init__.py`, `tests/helpers/pdf.py`
- Test: `tests/unit/ingest/test_normalize.py`

**Interfaces:**

- Consumes: `DocumentRecord`, `DocumentRegistry`, `StageLedger`, `RawStore`, `Settings.ingest`, `Flags.ingest`.
- Produces:
  - `read_pdf_pages(data: bytes) -> list[str]` (pypdfium2, one string per page; it closes the document);
  - `strip_boilerplate(pages: list[str]) -> list[str]`;
  - `html_to_text(html: str) -> str`;
  - `@dataclass class NormalizedText: pages: list[str]; status: ExtractionStatus; ocr_pages: list[int]; empty_pages: list[int]`
    (page numbers are 1-based);
  - `normalize_pdf(data: bytes, settings: Settings) -> NormalizedText`;
  - `doc_filename(doc_id: str) -> str`, e.g. `indiacode:BNS` → `indiacode_BNS-<sha256(doc_id)[:8]>`;
  - `write_normalized(out_root: Path, record: DocumentRecord, text: NormalizedText) -> str`. It writes
    `<tier>/<doc_filename>.txt` (pages joined by `"\f"`) and `<tier>/<doc_filename>.pages.json`
    (`{"pages": [[start, end], ...], "ocr_pages": [...], "empty_pages": [...]}`, character offsets into the
    `.txt`), and returns the relative `.txt` path;
  - `normalize_document(record: DocumentRecord, raw: RawStore, settings: Settings) -> DocumentRecord` (reads
    `raw_path`, or `raw_member` inside a tar opened with `tarfile.open(..., "r:*")` and `extractfile()`; HTML
    and `.txt` are one page each);
  - `normalize_all(registry: DocumentRegistry, ledger: StageLedger, raw: RawStore, settings: Settings, *, tier: Tier | None = None, workers: int | None = None) -> dict[str, int]`
    (status → count). It groups pending documents by `raw_path`, so each archive is opened by one process
    (`ProcessPoolExecutor`). It skips `ledger.done(doc_id, "normalize", sha256)` and writes back with
    `set_normalized`;
  - CLI `python -I -m bharat_law.ingest.normalize [--tier t3] [--workers N]` (exit 1 when any document
    `failed`).
  - `tests/helpers/pdf.py`: `make_pdf(pages: list[str]) -> bytes` writes a minimal valid PDF by hand (Helvetica,
    one text line per `\n`). An empty string makes a page with no text layer.

Rules:

- **Boilerplate:** with `flags.ingest.strip_boilerplate`, remove a line from the first 3 or last 3 lines of a
  page when its digit-normalised form (`\d+` → `#`, whitespace collapsed) appears in that zone on at least 50%
  of pages. Documents with fewer than 3 pages are left alone.
- **Empty pages:** a page with fewer than `ingest.min_chars_per_page` non-space characters is empty. With
  `flags.ingest.ocr_fallback` and Tesseract importable and working, OCR it: render at 300 dpi with
  `page.render(scale=300 / 72).to_pil()` and run `pytesseract.image_to_string`, in `_ocr_page(pdf_page) -> str`.
  The page then counts in `ocr_pages`.
- **Status:** `ok` when nothing is empty or OCR'd; `ocr` when OCR filled every empty page; `partial` when some
  pages stay empty and some have text; `needs_ocr` when every page is empty; `failed` on a parse error (the
  ledger detail names the error type).

- [ ] **Step 1: Write the failing tests**

```python
# tests/unit/ingest/test_normalize.py
def test_reads_text_per_page():
    assert [p.strip() for p in read_pdf_pages(make_pdf(["Section 103", "Section 104"]))] == ["Section 103", "Section 104"]

def test_strips_repeated_headers_and_page_numbers():
    pages = [f"THE GAZETTE OF INDIA EXTRAORDINARY\nBody {n}\nPage {n} of 5" for n in range(1, 6)]
    assert strip_boilerplate(pages) == [f"Body {n}" for n in range(1, 6)]

def test_keeps_lines_that_repeat_on_few_pages():
    pages = ["Punishment for murder\nA", "B", "C", "Punishment for murder\nD", "E"]   # 2 of 5 pages = 40%
    assert strip_boilerplate(pages) == pages
def test_image_only_pdf_is_needs_ocr_not_ok(settings_no_ocr):
    result = normalize_pdf(make_pdf(["", ""]), settings_no_ocr)
    assert result.status == "needs_ocr" and result.empty_pages == [1, 2]

def test_some_empty_pages_mark_partial(settings_no_ocr): ...       # ["text " * 10, ""] -> "partial", empty_pages == [2]
def test_ocr_fills_empty_pages_when_enabled(monkeypatch, settings): # _ocr_page patched -> "OCR TEXT " * 5
    ...                                                             # -> status "ocr", ocr_pages == [2], "OCR TEXT" in pages[1]
def test_html_to_text_drops_scripts_navigation_and_footer(): ...    # script/style/nav/footer text absent; <p> blocks on separate lines
def test_page_map_offsets_point_at_each_page(tmp_path): ...         # text[start:end] == page text for every page in .pages.json
def test_reads_a_pdf_inside_a_tar_without_extracting(tmp_path):
    # tar built in memory holds member "../../escape_EN.pdf"; record.raw_member names it;
    # normalize_document returns status "ok" and no file named escape_EN.pdf exists anywhere under tmp_path
def test_normalize_all_resumes_and_skips_done(tmp_path): ...       # 3 docs; second run normalises 0; changed sha re-normalises 1
def test_doc_filename_is_safe_and_distinct():
    assert doc_filename("a:b") != doc_filename("a_b")
    assert re.fullmatch(r"[A-Za-z0-9._-]+", doc_filename("sc:2023/10:x"))
```

- [ ] **Step 2: Run to verify they fail**

Run: `pytest tests/unit/ingest/test_normalize.py -q`
Expected: FAIL with `ModuleNotFoundError: bharat_law.ingest.normalize`

- [ ] **Step 3: Implement `normalize.py` and `tests/helpers/pdf.py` as specified**

- [ ] **Step 4: Run to verify they pass**

Run: `pytest tests/unit/ingest/test_normalize.py -q`
Expected: all pass

- [ ] **Step 5: Commit**

```bash
git add src/bharat_law/ingest/normalize.py tests/helpers tests/unit/ingest/test_normalize.py
git commit -m "feat(ingest): pypdfium2/HTML normalisation with boilerplate stripping, page map and OCR flagging"
```

---

### Task 5: Citation extraction

**Files:**

- Create: `src/bharat_law/ingest/citations.py`, `tests/fixtures/citations/sentences.jsonl`
- Modify: `src/bharat_law/ingest/normalize.py` (fill `cited_sections` for `t3`/`t4` documents)
- Test: `tests/unit/ingest/test_citations.py`

**Interfaces:**

- Consumes: Act codes from `legal/acts.py` (`BNS`, `BNSS`, `BSA`, `IPC`, `CrPC`, `IEA`).
- Produces:
  - `ACT_ALIASES: dict[str, str]`: surface form (lower-case, dots and spaces normalised) → code. It covers
    `ipc`, `i.p.c.`, `indian penal code`, `penal code` → `IPC`; `crpc`, `cr.p.c.`, `code of criminal procedure` → `CrPC`;
    `evidence act`, `indian evidence act`, `iea` → `IEA`; `bns`, `bharatiya nyaya sanhita` → `BNS`;
    `bnss`, `bharatiya nagarik suraksha sanhita` → `BNSS`; `bsa`, `bharatiya sakshya adhiniyam` → `BSA`;
    `constitution`, `constitution of india` → `COI`.
  - `extract_cited_sections(text: str) -> list[str]`: unique anchors in first-seen order. Sections become
    `act:{CODE}:s{section}`, e.g. `act:IPC:s302`, `act:BNS:s103(1)`, `act:IEA:s65B` (`65-B` → `65B`). Articles
    become `act:COI:a{n}`.
  - `extract_case_citations(text: str) -> list[str]`, normalised: `AIR 1980 SC 898`, `(2014) 8 SCC 273`,
    `2023 INSC 600`, `[1973] 1 SCR 1`.

Rules:

- A section reference binds to the nearest Act alias after it in the same sentence, within 80 characters. When
  there is none, it binds to the nearest alias before it within 40 characters ("IPC Section 302"). Otherwise it
  is skipped.
- Lists and joins expand: "Sections 302/34", "302 and 34", "302, 307 and 34", "302 read with 34".
- Sub-sections stay attached: "103(1)".
- "of the Act", "of this Code", or a section of any Act not in `ACT_ALIASES` is skipped, never guessed.

- [ ] **Step 1: Write the fixture and the failing tests**

`sentences.jsonl` holds 50 lines of `{"text": ..., "expected": [...]}`. Write the sentences yourself in the
style of Indian judgments; do not copy them from judgments. The mix:

- 10 IPC (`u/s`, `Section`, `S.`, `Sec.`, slash lists, "read with");
- 8 CrPC (`Cr.P.C.`, `Code of Criminal Procedure`, `438`, `482`);
- 6 IEA (`65-B`, `27`, "Evidence Act");
- 10 BNS/BNSS/BSA, including sub-sections;
- 4 Constitution articles;
- 6 negatives (unknown Act, "Section 34 of the Act", a bare number, "section of society");
- 6 mixed sentences with two Acts.

```python
# tests/unit/ingest/test_citations.py
@pytest.mark.parametrize("text,expected", [
    ("convicted u/s 302 IPC", ["act:IPC:s302"]),
    ("charged under Sections 302/34 of the Indian Penal Code", ["act:IPC:s302", "act:IPC:s34"]),
    ("Section 302 read with Section 34 IPC", ["act:IPC:s302", "act:IPC:s34"]),
    ("the certificate under S. 65-B of the Evidence Act", ["act:IEA:s65B"]),
    ("punishable under Section 103(1) of the Bharatiya Nyaya Sanhita, 2023", ["act:BNS:s103(1)"]),
    ("bail under Section 438 Cr.P.C.", ["act:CrPC:s438"]),
    ("Article 21 of the Constitution", ["act:COI:a21"]),
])
def test_extracts_section_anchors(text, expected):
    assert extract_cited_sections(text) == expected

def test_near_miss_sections_stay_distinct():
    assert extract_cited_sections("Sections 302 and 304 IPC") == ["act:IPC:s302", "act:IPC:s304"]

@pytest.mark.parametrize("text", ["Section 34 of the Act applies", "under Section 138 of the Negotiable Instruments Act",
                                  "a section of society", "paragraph 302 of the report"])
def test_unnamed_or_unknown_acts_are_skipped(text):
    assert extract_cited_sections(text) == []

def test_case_citations_are_normalised():
    assert extract_case_citations("see AIR 1980 SC 898 and (2014) 8 SCC 273; also 2023 INSC 600") == [
        "AIR 1980 SC 898", "(2014) 8 SCC 273", "2023 INSC 600"]

def _scores() -> tuple[float, float]:
    tp = fp = fn = 0
    for case in _load_fixture():   # reads tests/fixtures/citations/sentences.jsonl as UTF-8
        got, want = set(extract_cited_sections(case["text"])), set(case["expected"])
        tp += len(got & want); fp += len(got - want); fn += len(want - got)
    return tp / (tp + fp), tp / (tp + fn)

def test_fixture_precision_is_at_least_095():
    precision, recall = _scores()
    assert precision >= 0.95 and recall >= 0.85, (precision, recall)   # recall floor; both go in the T3 card
```

- [ ] **Step 2: Run to verify they fail**

Run: `pytest tests/unit/ingest/test_citations.py -q`
Expected: FAIL with `ModuleNotFoundError: bharat_law.ingest.citations`

- [ ] **Step 3: Implement `citations.py`, and call it from `normalize_document` for `t3`/`t4`**

- [ ] **Step 4: Run to verify they pass, and print the measured precision and recall**

Run: `pytest tests/unit/ingest/test_citations.py -q`, then
`python -c "from tests.unit.ingest.test_citations import _scores; print(_scores())"` (precision, recall)
Expected: all pass; precision ≥ 0.95 printed (record both numbers for the T3 dataset card)

- [ ] **Step 5: Commit**

```bash
git add src/bharat_law/ingest tests/fixtures/citations tests/unit/ingest/test_citations.py
git commit -m "feat(ingest): extract cited sections and case citations from judgment text"
```

---

### Task 6: India Code client, manifests, the T0 adapter, and the catalog from the registry

**Files:**

- Create: `src/bharat_law/sources/india_code.py`, `src/bharat_law/sources/manifests.py`,
  `src/bharat_law/sources/t0.py`, `src/bharat_law/sources/manifests/t0_india_code.yaml`,
  `src/bharat_law/sources/manifests/t0_gazette.yaml`, `tests/fixtures/india_code/*.json`
- Modify: `src/bharat_law/legal/catalog_builder.py`, `src/bharat_law/ingest/normalize.py`,
  `src/bharat_law/ingest/acquire.py` (register `t0`), `pyproject.toml`
- Delete: `src/bharat_law/ingest/pdf.py`
- Test: `tests/unit/sources/test_india_code.py`, `tests/unit/sources/test_manifests.py`,
  `tests/unit/sources/test_t0.py`, `tests/unit/legal/test_crosswalk_timeline.py` (add)

**Interfaces:**

- Consumes: `PoliteClient`, `HttpAdapter`, `SourceItem`, `Unavailable`, `SourceLayoutChanged`,
  `DocumentRecord`, `DocumentRegistry`, `RawStore`, `read_pdf_pages`.
- Produces:
  - `india_code.py`:
    - `API = "https://indiacode.gov.in/server/api"`;
      `COLLECTIONS = {"acts": "69a0c1fb-…", "repeal_acts": "51639377-…", "constitution": "d5475e8d-…"}` (full
      UUIDs from the facts table);
    - `@dataclass(frozen=True) class Bitstream: uuid: str; name: str; size: int; bundle: str`;
    - `class IndiaCodeClient: __init__(self, client: PoliteClient)`,
      `verify_collection(uuid: str, expected_name: str) -> None` (raises `SourceLayoutChanged`),
      `iter_items(scope: str, query: str = "*") -> Iterator[dict]` (follows `page.totalPages`, size 100),
      `item(uuid: str) -> dict`, `bitstreams(item_uuid: str) -> list[Bitstream]`,
      `content_url(bitstream: Bitstream) -> str`;
    - `metadata_value(item: dict, key: str) -> str | None` (first value);
    - `pick_english_pdf(bitstreams: list[Bitstream]) -> Bitstream | None`: only `ORIGINAL` `.pdf`; drop names
      starting `hh` or containing `hindi`; one left → it; several → the one matching `^a?\d{4}-\d+\.pdf$`
      (case-insensitive) when exactly one does; otherwise `None`.
  - `manifests.py`:
    - `@dataclass(frozen=True) class ManifestEntry: slug: str; title: str; url: str | None; publisher: str; doc_type: DocType; authority: Authority; publication_date: date | None; kind: Kind = "pdf"; manual: bool = False; extra: dict[str, str] = {}`;
    - `load_manifest(path: Path, registry: SourceRegistry) -> list[ManifestEntry]` (URLs validated; `manual`
      entries may have no URL);
    - `class ManifestAdapter(HttpAdapter)`, constructed with `(name, tier, entries, doc_id_prefix)`. It yields
      a `SourceItem` per entry with a URL, and an `Unavailable(manual=True, reason=f"manual download needed: {title}")`
      per manual entry. A manual entry becomes a `SourceItem` once `raw/<tier>/manual/<slug>.pdf` exists; its
      `fetch` then adopts that file without a request.
  - `t0_india_code.yaml`: six entries `{code, item_uuid, title_prefix}`. IPC, CrPC, IEA and BSA use the UUIDs
    from the facts table; BNS and BNSS are resolved in Step 2.
  - `t0_gazette.yaml`: the Gazette publications of the three new Acts (25 December 2023) and the commencement
    notifications S.O. 850(E) (BNS), S.O. 848(E) (BNSS) and S.O. 849(E) (BSA), all dated 2024-02-23. Each has
    a checked egazette.gov.in URL or `manual: true`.
  - `t0.py`: `T0_ITEM_UUIDS: frozenset[str]` (read from `t0_india_code.yaml`, so T1 can skip them);
    `class T0Adapter(HttpAdapter)`, `name = "t0"`. It yields the six India Code items, verifying that each
    `dc.title` starts with `title_prefix` (otherwise `SourceLayoutChanged`), as `key=f"indiacode:{code}"` and
    `raw_relative=f"india_code/{code}/{pdf.name}"`. It then yields the Gazette manifest items as
    `doc_id=f"gazette:{slug}"`, `authority="gazette"`. Act records: `doc_id=f"indiacode:{code}"`,
    `authority="india_code"`, `doc_type="act"`, `domain="criminal"`, `consolidated_as_of=retrieved_at.date()`,
    `publisher="Legislative Department, Ministry of Law and Justice (India Code)"`, `licence` = the terms read
    in Step 1.
  - `normalize.py`: `read_pdf_pages_from_path(path: Path) -> list[str]`.
  - `build_catalog(data_dir, store, *, codes=None, on_progress=None, read_pages=read_pdf_pages_from_path, documents: DocumentRegistry | None = None, raw: RawStore | None = None)`:
    when `documents` has `indiacode:{act.code}`, it reads `raw.resolve(record.raw_path)` and sets the catalog
    document's `source_authority` to `india_code`. Otherwise it falls back to `data_dir / act.pdf_path`, as today.

- [ ] **Step 1: Read India Code's and the Gazette's terms; save response fixtures**

Open each site's terms/disclaimer and copyright pages (linked from the footer). Write what they say about
reuse and automated access, with links and today's date, into new "Terms" sections of `docs/data/t0.md` and
`docs/data/t1.md`.
Expected: neither forbids automated download for non-commercial research. **If one does, stop and ask the
owner.**
Then capture with `PoliteClient` one real search page (size 3), one item's metadata and one bundles response.
Cut them down to the fields used, and save them as
`tests/fixtures/india_code/{search_page.json,item.json,bundles.json}`.

- [ ] **Step 2: Resolve BNS and BNSS item UUIDs and the Gazette URLs**

Use `IndiaCodeClient.iter_items(COLLECTIONS["acts"], 'dc.title:("Bharatiya Nyaya Sanhita")')`, and the same for
"Bharatiya Nagarik Suraksha Sanhita". Pick the central item whose `dc.identifier.givenid` is `2023-45` or
`202346` respectively, and write both UUIDs into `t0_india_code.yaml`.
For each Gazette entry, find the PDF on egazette.gov.in and check it with a GET whose body starts with `%PDF-`.
Enter a URL only when it passes; otherwise set `manual: true` with the official title and S.O. number.
Expected: six UUIDs in the YAML; each Gazette entry has a checked URL or `manual: true`.

- [ ] **Step 3: Write the failing tests**

```python
# tests/unit/sources/test_india_code.py (MockTransport serving the fixtures)
def test_iterates_every_search_page(): ...                  # totalPages=2 -> items from both pages, 2 requests
def test_collection_name_mismatch_raises_layout_changed(): ...
@pytest.mark.parametrize("names,expected", [
    (["a2023-47.pdf", "hh202347.pdf"], "a2023-47.pdf"), (["A1860-45.pdf"], "A1860-45.pdf"),
    (["1974-2.pdf"], "1974-2.pdf"), (["hh202345.pdf"], None), (["x.pdf", "y.pdf"], None)])
def test_pick_english_pdf(names, expected): ...
```

```python
# tests/unit/sources/test_manifests.py
def test_manifest_rejects_unlisted_hosts(tmp_path): ...           # entry with https://example.com -> DisallowedSource
def test_manual_entry_without_file_is_unavailable(tmp_path): ...  # -> Unavailable(manual=True), reason starts "manual download needed"
def test_manual_entry_with_file_is_adopted_without_a_request(tmp_path): ...
def test_shipped_t0_manifests_load(): ...                         # six codes with UUIDs; S.O. 848(E), 849(E), 850(E) present
```

```python
# tests/unit/sources/test_t0.py
def test_title_prefix_mismatch_raises_layout_changed(): ...
def test_t0_act_records_are_india_code_criminal_acts(): ...   # doc_id "indiacode:IPC", authority "india_code", domain "criminal"
def test_gazette_records_have_gazette_authority(): ...
```

```python
# tests/unit/legal/test_crosswalk_timeline.py (add)
def test_build_catalog_prefers_the_registry_raw_file(tmp_path): ...  # registry has indiacode:BNS -> read_pages gets the raw path;
                                                                     # the document's source_authority == "india_code"
def test_build_catalog_falls_back_to_pdf_path(tmp_path): ...         # empty registry -> reads data_dir / act.pdf_path as before
```

- [ ] **Step 4: Run to verify they fail**

Run: `pytest tests/unit/sources tests/unit/legal/test_crosswalk_timeline.py -q`
Expected: the new tests FAIL (`ModuleNotFoundError: bharat_law.sources.india_code`; `build_catalog()` has no
`documents` argument); the existing tests still pass.

- [ ] **Step 5: Implement as specified; register `ADAPTERS["t0"]`; delete `ingest/pdf.py`; drop `pdfplumber`**

`catalog_builder`'s CLI opens `document_registry(settings)` and `RawStore(settings.paths.raw_dir)` and passes
them in.

- [ ] **Step 6: Run the tests, then acquire T0 and rebuild the catalog for real**

Run: `pytest -q`, then `python -I -m bharat_law.ingest.acquire --source t0`, then
`python -I -m bharat_law.legal.catalog_builder`
Expected: suite green. Acquire: 6 Acts fetched and registered; the Gazette entries are fetched or listed as
manual (exit 0 or 2). Catalog: BNS 358 sections, BNSS 531, BSA 170; IPC, CrPC and IEA each build at least their
numbered section count (511, 484, 167). If pypdfium2 text breaks the provision splitter, fix the splitter's
line-joining, and add a regression test for that layout before moving on.

- [ ] **Step 7: Commit**

```bash
git add src/bharat_law tests pyproject.toml docs/data
git commit -m "feat(sources): India Code client and T0 adapter for the six criminal Acts and Gazette instruments; catalog reads the registry"
```

---

### Task 7: T1 adapter (central Acts and the Constitution)

**Files:**

- Create: `src/bharat_law/sources/domains.py`, `src/bharat_law/sources/t1.py`
- Modify: `src/bharat_law/ingest/acquire.py` (register `t1`)
- Test: `tests/unit/sources/test_domains.py`, `tests/unit/sources/test_t1.py`

**Interfaces:**

- Consumes: `IndiaCodeClient`, `pick_english_pdf`, `metadata_value`, `COLLECTIONS`, `T0_ITEM_UUIDS`, the
  fixtures from Task 6.
- Produces:
  - `domains.py`: `DOMAINS: tuple[str, ...]` (`criminal`, `constitutional`, `civil_procedure`, `family`,
    `property`, `commercial`, `corporate`, `tax`, `labour`, `banking_finance`, `environment`,
    `intellectual_property`, `administrative`, `other`);
    `assign_domain(*, title: str, ministry: str | None, department: str | None) -> str`. A keyword map over the
    title is checked first, then a ministry/department map, then `other`.
  - `t1.py`: `class T1Adapter(HttpAdapter)`, `name = "t1"`. It verifies the Acts and Constitution collection
    names and iterates both. It skips items in `T0_ITEM_UUIDS` and, in Acts, items whose
    `dc.identifier.collection` is not `ACT`. It yields
    `SourceItem(key=f"indiacode:{uuid}", url=content_url(pdf), tier="t1", raw_relative=f"india_code/{uuid}/{pdf.name}", kind="pdf", meta={...})`,
    or `Unavailable(key, "t1", f"no unambiguous English PDF: {names}")`.
    `records` → `doc_id=f"indiacode:{uuid}"`, `authority="india_code"`, `doc_type="constitution"|"act"`,
    `domain=assign_domain(...)` (`constitutional` for the Constitution), `enactment_date` from
    `dc.date.enact_date`, `consolidated_as_of=retrieved_at.date()`, the T0 publisher and licence, and `extra`
    = `item_uuid`, `handle`, `givenid`, `act_number`, `ministry`, `department`.

- [ ] **Step 1: Write the failing tests**

```python
# tests/unit/sources/test_t1.py (MockTransport serving the Task 6 fixtures)
def test_t1_skips_t0_acts_and_section_items(): ...          # a page holding the BSA uuid and a SECTION item -> neither yielded
def test_t1_record_is_consolidated_india_code_text(): ...   # authority "india_code", consolidated_as_of == retrieved date, domain set
def test_item_without_english_pdf_is_unavailable(): ...     # bundles with only hh*.pdf -> Unavailable naming the file
```

```python
# tests/unit/sources/test_domains.py
@pytest.mark.parametrize("title,ministry,expected", [
    ("The Income-tax Act, 1961", "Ministry of Finance", "tax"),
    ("The Hindu Marriage Act, 1955", None, "family"),
    ("The Industrial Disputes Act, 1947", "Ministry of Labour and Employment", "labour"),
    ("The Narcotic Drugs and Psychotropic Substances Act, 1985", None, "criminal"),
    ("The Companies Act, 2013", "Ministry of Corporate Affairs", "corporate"),
    ("The Code of Civil Procedure, 1908", None, "civil_procedure"),
    ("The Environment (Protection) Act, 1986", None, "environment"),
    ("The Ancient Monuments Act, 1958", "Ministry of Culture", "other")])
def test_assign_domain(title, ministry, expected):
    assert assign_domain(title=title, ministry=ministry, department=None) == expected
```

- [ ] **Step 2: Run to verify they fail**

Run: `pytest tests/unit/sources/test_t1.py tests/unit/sources/test_domains.py -q`
Expected: FAIL with `ModuleNotFoundError: bharat_law.sources.domains`

- [ ] **Step 3: Implement `domains.py` and `t1.py`; register `ADAPTERS["t1"]`**

- [ ] **Step 4: Run to verify they pass, then dry-run against the live site**

Run: `pytest tests/unit/sources -q`, then `python -I -m bharat_law.ingest.acquire --source t1 --dry-run --limit 20`
Expected: tests pass; the dry run reports about 20 discovered, with at most a handful of `Unavailable` lines,
each naming a file.

- [ ] **Step 5: Commit**

```bash
git add src/bharat_law/sources src/bharat_law/ingest/acquire.py tests
git commit -m "feat(sources): T1 adapter for central Acts and the Constitution with domain assignment"
```

---

### Task 8: T2 adapter (Law Commission reports and the explanatory manifest)

**Files:**

- Create: `src/bharat_law/sources/t2.py`, `src/bharat_law/sources/manifests/t2_explanatory.yaml`,
  `tests/fixtures/lci/report_page.html`
- Modify: `src/bharat_law/ingest/acquire.py` (register `t2`)
- Test: `tests/unit/sources/test_t2.py`

**Interfaces:**

- Consumes: `ManifestAdapter`, `ManifestEntry`, `load_manifest` (Task 6); bs4 for the page parser.
- Produces:
  - `parse_lci_page(html: str, base_url: str) -> list[ManifestEntry]`: every link to a `.pdf` on an allowlisted
    host. `title` is the link text. `extra["report_number"]` comes from `Report No\.?\s*(\d+)` in the title or
    file name. `doc_type="report"`, `authority="explanatory"`, `publisher="Law Commission of India"`.
  - `class T2Adapter(HttpAdapter)`, `name = "t2"`. It crawls the index page
    `https://lawcommissionofindia.nic.in/law-commission-reports/` plus every `report_*` page linked from it, then
    yields the manifest entries. `doc_id` is `lci:report-{n}` when a number was found, otherwise
    `lci:{sha256(url)[:12]}`. Manifest entries use `t2:{slug}`.
  - `t2_explanatory.yaml`:
    - Standing Committee on Home Affairs reports on the three Bills (sansad.in);
    - MHA handbooks and FAQs on the new criminal laws (mha.gov.in);
    - PIB releases on the commencement (pib.gov.in, kind `html`);
    - the crosswalk source primer already at `raw/t0/crosswalk/wbja_primer_calcutta_hc_11707.pdf`
      (`slug: wbja-crosswalk-primer`, `doc_type: table`, manual with its existing file).

    Each URL is checked as in Task 6, Step 2, or marked manual.

- [ ] **Step 1: Read the Law Commission, Sansad, MHA and PIB terms; save one report page as a fixture**

Expected: no terms forbid non-commercial automated download (otherwise stop and ask). A cut-down real
`report_*` page is saved as `tests/fixtures/lci/report_page.html`.

- [ ] **Step 2: Write the failing tests**

```python
# tests/unit/sources/test_t2.py
def test_lci_parser_extracts_report_pdfs_with_numbers(): ...   # fixture -> entries all .pdf on cdnbbsr.s3waas.gov.in, report_number set where present
def test_lci_parser_ignores_offsite_and_non_pdf_links(): ...
def test_t2_records_are_explanatory(): ...                      # authority "explanatory", tier "t2"
def test_shipped_t2_manifest_loads(): ...                       # includes wbja-crosswalk-primer with doc_type "table"
```

- [ ] **Step 3: Run to verify they fail**

Run: `pytest tests/unit/sources/test_t2.py -q`
Expected: FAIL with `ModuleNotFoundError: bharat_law.sources.t2`

- [ ] **Step 4: Implement `t2.py` and the manifest; register `ADAPTERS["t2"]`**

- [ ] **Step 5: Run to verify they pass, then dry-run live**

Run: `pytest tests/unit/sources -q`, then `python -I -m bharat_law.ingest.acquire --source t2 --dry-run`
Expected: tests pass; the dry run discovers dozens of Law Commission reports plus the manifest entries.

- [ ] **Step 6: Commit**

```bash
git add src/bharat_law/sources src/bharat_law/ingest/acquire.py tests
git commit -m "feat(sources): T2 adapter for Law Commission reports and explanatory material"
```

---

### Task 9: T3 Supreme Court and T4 High Court adapters (AWS Open Data)

**Files:**

- Create: `src/bharat_law/sources/aws_open_data.py`, `src/bharat_law/sources/sc_aws.py`,
  `src/bharat_law/sources/hc_aws.py`, `tests/fixtures/aws/{english.index.v2.json,english.index.v1.json,list_objects.xml}`
- Modify: `src/bharat_law/ingest/acquire.py` (register `t3`, `t4`)
- Test: `tests/unit/sources/test_sc_aws.py`, `tests/unit/sources/test_hc_aws.py`

**Interfaces:**

- Consumes: `HttpAdapter`, `RawStore.put_bytes`, `PoliteClient.get_json`, pyarrow.
- Produces:
  - `aws_open_data.py`:
    - `METADATA_COLUMNS: tuple[str, ...]` = title, petitioner, respondent, judge, author_judge, citation,
      case_id, cnr, decision_date, disposal_nature, court, path, nc_display, year (never `raw_html` or
      `description`);
    - `read_metadata(path: Path, *, columns: tuple[str, ...] = METADATA_COLUMNS) -> list[dict[str, Any]]`
      (`pyarrow.parquet.read_table(path, columns=[c for c in columns if c in schema])`);
    - `parse_decision_date(value: Any) -> date | None` (accepts `date`, `datetime`, `"DD-MM-YYYY"`,
      `"YYYY-MM-DD"`, `"DD/MM/YYYY"`; anything else → `None`);
    - `list_objects(client: PoliteClient, bucket_url: str, prefix: str) -> list[tuple[str, int]]` and
      `list_prefixes(client, bucket_url, prefix) -> list[str]` (S3 `ListObjectsV2` XML with `delimiter=/`,
      following `NextContinuationToken`).
  - `sc_aws.py`:
    - `BUCKET = "https://indian-supreme-court-judgments.s3.amazonaws.com"`;
      `ATTRIBUTION = "Indian Supreme Court Judgments (AWS Open Data Registry), CC-BY-4.0"`;
    - `parse_index(payload: dict) -> list[tuple[str, list[str]]]` (part name, file names). The v2 format has
      `parts`; a payload without `parts` but with `files` is one part named `english.tar`. Anything else →
      `SourceLayoutChanged`;
    - `class SCAdapter(HttpAdapter)`, `name = "t3"`. `discover` only reads: for each year in
      `[sources.sc_year_from, sources.sc_year_to or today.year]` it gets the index JSON (a year whose index
      answers 404 is skipped with a log line) and yields one `SourceItem` per tar part:
      `key=f"sc:{year}:{part}"`, `raw_relative=f"sc/{year}/{part}"`, `kind="tar"`,
      `meta={"year": year, "files": [...]}`. So `--dry-run` downloads nothing.
    - `fetch` first stores the year's metadata parquet with `put_bytes("t3", f"sc/{year}/metadata.parquet", ...)`,
      once per year per run, and remembers the returned `RawFile`. The name may carry `@sha12`, because the
      bucket is refreshed every two months. Then it downloads the tar as `HttpAdapter.fetch` does;
    - `records` reads the remembered metadata, lists the tar's members, joins each `*_EN.pdf` stem to the
      metadata row whose `path` equals it, and returns per member: `doc_id=f"sc:{stem}"`, `case_id=stem`, `court="Supreme Court of India"`,
      `decision_date`, `citation` (`citation` or `nc_display`), `title`, `raw_member=member`,
      `licence="CC-BY-4.0"`, `extra` with `attribution`, `nc_display`, `cnr`, `disposal_nature`, `judge`,
      `author_judge`, `petitioner`, `respondent`. A member with no metadata row still becomes a record, with
      `extra["metadata"]="missing"`.
  - `hc_aws.py`:
    - `BUCKET = "https://indian-high-court-judgments.s3.amazonaws.com"`;
    - `class HCAdapter(HttpAdapter)`, `name = "t4"`, driven by `sources.t4_courts` × `sources.t4_years`;
      benches come from `list_prefixes`. It yields one tar part per bench:
      `key=f"hc:{court}:{bench}:{year}:{part}"`. Records: `doc_id=f"hc:{court}:{stem}"`, deduplicated on
      `(cnr, decision_date, order_number)`, with the same column whitelist. Phase 1 runs it with `--dry-run`
      only; an empty `t4_courts` discovers nothing.

- [ ] **Step 1: Check the bucket layout against the dataset READMEs and save fixtures**

Fetch `data/tar/year=2023/english/english.index.json` and one older year's index. Save cut-down copies as
the v2/v1 fixtures; if no year uses a v1 shape, write the v1 fixture by hand and note that. Save one
`list-type=2` listing for the HC bucket. Read both datasets' READMEs (vanga GitHub repositories) for the
licence and attribution wording.
Expected: the layout matches the facts table, or the differences are recorded as rulings before coding.

- [ ] **Step 2: Write the failing tests**

```python
# tests/unit/sources/test_sc_aws.py — the metadata parquet is built in the test with pyarrow and includes a
# raw_html column holding "Adv. X, +91 98765 43210, x@example.com"
def test_parse_index_v2_and_v1(): ...
def test_parse_index_rejects_unknown_layout(): ...                     # SourceLayoutChanged
@pytest.mark.parametrize("value,expected", [("05-09-2023", date(2023, 9, 5)), ("2023-09-05", date(2023, 9, 5)),
                                            ("05/09/2023", date(2023, 9, 5)), ("not a date", None), (None, None)])
def test_parse_decision_date(value, expected): ...
def test_records_join_tar_members_to_metadata(tmp_path): ...           # 2 members -> 2 records, doc_id "sc:2023_10_1001_1009", decision_date set
def test_member_without_metadata_is_kept_and_marked(tmp_path): ...     # extra["metadata"] == "missing"
def test_raw_html_never_leaves_the_parquet(tmp_path):
    records = SCAdapter(...).records(item, raw, now)
    dumped = "".join(r.model_dump_json() for r in records)
    assert "98765" not in dumped and "example.com" not in dumped
    assert "raw_html" not in METADATA_COLUMNS
def test_sc_records_carry_cc_by_attribution(tmp_path): ...             # licence "CC-BY-4.0", extra["attribution"] == ATTRIBUTION
```

```python
# tests/unit/sources/test_hc_aws.py
def test_list_objects_follows_continuation_tokens(): ...   # two XML pages -> keys from both, sizes as ints
def test_hc_records_deduplicate_on_cnr_date_order(tmp_path): ...
def test_hc_discovers_nothing_without_configured_courts(): ...
```

- [ ] **Step 3: Run to verify they fail**

Run: `pytest tests/unit/sources/test_sc_aws.py tests/unit/sources/test_hc_aws.py -q`
Expected: FAIL with `ModuleNotFoundError: bharat_law.sources.aws_open_data`

- [ ] **Step 4: Implement as specified; register `ADAPTERS["t3"]` and `ADAPTERS["t4"]`**

- [ ] **Step 5: Run to verify they pass, then a one-year live run**

Run: `pytest tests/unit/sources -q`. Then, with `BL_SOURCES__SC_YEAR_FROM=2023` and
`BL_SOURCES__SC_YEAR_TO=2023`, run `python -I -m bharat_law.ingest.acquire --source t3` followed by
`python -I -m bharat_law.ingest.normalize --tier t3`.
Expected: tests pass. About 854 records registered from about 400 MB of tars; normalisation is mostly `ok`,
with any `needs_ocr` counted. `python -I -m bharat_law.ingest.report --check-provenance` exits 0.

- [ ] **Step 6: Commit**

```bash
git add src/bharat_law/sources src/bharat_law/ingest/acquire.py tests
git commit -m "feat(sources): Supreme Court and High Court adapters over AWS Open Data, metadata without raw_html"
```

---

### Task 10: Port the change watch (official-source monitoring) and its routes

**Files:**

- Create: `src/bharat_law/sources/watch.py`, `src/bharat_law/sources/manifests/watch.yaml`,
  `src/bharat_law/api/routers/changes.py`
- Modify: `src/bharat_law/api/app.py`, `docs/architecture/api-reference.md`
- Test: `tests/unit/sources/test_watch.py` (ported from `legacy/tests/unit/test_change_watch.py`,
  `test_refresh.py`, `test_source_registry.py`), `tests/integration/test_changes_api.py`

**Interfaces:**

- Consumes: `PoliteClient`, `SourceRegistry`, `require_admin`, `get_app_settings`, `api/jobs.py`.
- Produces:
  - `watch.py`:
    - `fingerprint(content: bytes) -> str` (the legacy rule: strip script, style, hidden inputs, tags and
      ASP.NET session tokens, collapse whitespace, sha256);
    - `@dataclass(frozen=True) class WatchedSource: source_id: str; title: str; url: str; authority: Authority`;
    - `watched_sources(path: Path, registry: SourceRegistry) -> list[WatchedSource]`;
    - `class ChangeLog: __init__(self, path: Path)`, `record(...)`, `feed(limit: int = 50) -> list[ChangeEvent]`,
      `latest_by_source() -> dict[str, dict]`;
    - `check_sources(sources, *, client: PoliteClient, log: ChangeLog, on_progress=None) -> dict[str, int]`
      (`new`, `changed`, `unchanged`, `failed`);
    - `change_log(settings) -> ChangeLog` (`state_dir / "change_log.sqlite3"`).
  - `watch.yaml`: the India Code pages of BNS, BNSS and BSA; the MHA new-criminal-laws page; the Gazette
    search entry point; the PIB Ministry of Home Affairs release list. Each URL is checked live in Step 1.
  - Routes: `GET /changes?limit=` (public, 1–200), `GET /admin/sources` and `POST /admin/sources/check`
    (admin; the check runs as a job, as in legacy).

- [ ] **Step 1: Check each watch URL with `PoliteClient.get` and write `watch.yaml`**

Expected: every listed URL answers 200 over HTTPS on an allowlisted host.

- [ ] **Step 2: Port the legacy tests to the new interfaces and write the API test**

The ported tests keep every behaviour assertion from the three legacy files and change only imports, paths and
fetch fakes (a `MockTransport` instead of `urllib`).

```python
# tests/integration/test_changes_api.py
def test_changes_feed_is_public_and_bounded(client): ...           # 200, {"events": []}; limit=500 -> 422
def test_source_admin_routes_need_admin(client, researcher_headers): ...   # 403 for a researcher token
```

- [ ] **Step 3: Run to verify they fail**

Run: `pytest tests/unit/sources/test_watch.py tests/integration/test_changes_api.py -q`
Expected: FAIL with `ModuleNotFoundError: bharat_law.sources.watch`

- [ ] **Step 4: Implement `watch.py` and `routers/changes.py`; include the routers in `create_app`**

- [ ] **Step 5: Run to verify they pass, then the full suite**

Run: `pytest -q`, `ruff check src tests`, `mypy`
Expected: all green

- [ ] **Step 6: Commit**

```bash
git add src/bharat_law tests docs/architecture/api-reference.md
git commit -m "feat(sources): port the official-source change watch and its /changes and /admin/sources routes"
```

---

### Task 11: Phase exit (full runs, dataset cards, learn note, ADR-0005, docs)

**Files:**

- Create: `docs/data/t0.md`, `docs/data/t1.md` (extend), `docs/data/t2.md`, `docs/data/t3.md`, `docs/data/t4.md`,
  `docs/data/README.md`, `docs/learn/data-and-provenance.md`,
  `docs/decisions/0005-acquisition-contracts.md`, `docs/audits/2026-12-2X-phase-1.md` (use the real date)
- Modify: `docs/decisions/README.md`, `docs/architecture/overview.md`, `docs/architecture/data-contracts.md`,
  `docs/guides/development.md`, `docs/runbooks/first-run.md`, `docs/superpowers/plans/2026-12-21-revamp-roadmap.md`
  (cross-phase contract row: `DocumentRegistry`, the adapter signatures), `AGENTS.md` §5/§6,
  `memory/CURRENT_STATE.md`, `memory/changelog/<date>.md`

- [ ] **Step 1: Point the data directory at D: and run every tier in the background**

Set `BL_PATHS__DATA_DIR=D:/bharat-law/data` in `.env`, and move the existing `data/raw/t0/crosswalk/` file there
(the T2 manifest expects it). Then run, each in the background with its output in a log file under
`D:/bharat-law/logs/`:

1. `python -I -m bharat_law.ingest.acquire --source t0`
2. `--source t1`
3. `--source t2`
4. `--source t3` (all years: about 21.6 GB)
5. `python -I -m bharat_law.ingest.normalize`
6. `python -I -m bharat_law.ingest.acquire --source t4 --dry-run` with two candidate courts and three recent
   years. Record the discovered count and GB for Phase 3.

Expected: every run exits 0, or 2 with only manual entries. Each failure line is examined and either fixed
(re-run resumes) or recorded as a gap in the dataset card.

- [ ] **Step 2: Check provenance and produce the counts**

Run: `python -I -m bharat_law.ingest.report --check-provenance`, then `--markdown`
Expected: exit 0. The markdown table (documents, statuses, doc types, date range, GB per tier) goes into each
dataset card.

- [ ] **Step 3: Write the dataset cards**

Each card has these sections:

- source and URLs;
- authority and how it may be used (spec §5.1 rules);
- licence and attribution (CC-BY-4.0 wording for T3/T4);
- terms read, with the date;
- counts and date range from Step 2;
- extraction statuses (how many `needs_ocr`);
- gaps (manual entries, failed items, missing years);
- citation extractor precision and recall (T3);
- how to refresh.

- [ ] **Step 4: Write the learn note `docs/learn/data-and-provenance.md`**

It covers:

- why raw files are immutable and versioned by hash;
- the registry, ledger and resumable stages;
- polite crawling (spacing, Retry-After, Range resume);
- DSpace REST versus HTML scraping;
- reading tar members without extracting them;
- page maps and why anchors need them;
- OCR flagging versus silent emptiness;
- PII in third-party metadata;
- "things to try": re-run a stage, then corrupt a raw file and watch `--check-provenance` catch it.

- [ ] **Step 5: ADR-0005 and the derived docs**

ADR-0005 "Acquisition contracts" records:

- the raw store (immutable, `@sha12`);
- `DocumentRegistry` and its versions;
- the India Code REST API as the T0/T1 source, with IPC/CrPC/IEA from Repeal Acts;
- T0 = India Code consolidated text plus Gazette originals;
- pypdfium2 instead of pdfplumber (speed on ~35k judgment PDFs; same permissive licence class);
- the single `explanatory` authority, with the publisher distinguishing MHA, PIB and LCI;
- the crosswalk primer filed as T2 explanatory;
- data on D:.

Update the docs listed under Files: new settings and env vars, stores, commands, routes and the roadmap
contract row.

- [ ] **Step 6: Final checks**

Run: `pytest -q`, `pytest -m infra -q` (stack up), `ruff check src tests`, `mypy`, and a relative-link check of
`docs/` (as in Phase 0).
Expected: all green; no broken links.

- [ ] **Step 7: Audit, state, changelog, commit**

The audit answers:

- Are T0–T3 downloaded and normalised?
- Are the counts in the cards?
- Does every record have provenance (Step 2 output)?
- Is citation precision ≥ 0.95?
- Is anything stored that should not be (PII check: grep the registry for `@` and phone patterns in `extra`)?

```bash
git add docs memory AGENTS.md
git commit -m "docs: phase 1 dataset cards, data-and-provenance learn note, ADR-0005, audit"
```

---

## Phase exit criteria (from the roadmap)

- T0–T3 downloaded and normalised; T4 dry-run counts recorded.
- Counts, licences and gaps in `docs/data/t0.md` … `t4.md`.
- Every `DocumentRecord` has provenance: `report --check-provenance` exits 0.
- Citation extractor precision ≥ 0.95 on the 50-sentence fixture.
- `pytest`, ruff and mypy green; learn note, ADR-0005, audit, changelog and `CURRENT_STATE.md` written.
