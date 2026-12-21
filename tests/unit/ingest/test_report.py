from datetime import date

from bharat_law.ingest import report as report_module
from bharat_law.sources.raw import RawStore

from .conftest import make_record


def _judgment(doc_id, decided, raw_path):
    return make_record(doc_id, tier="t3", authority="judgment", doc_type="judgment", decision_date=decided,
                       raw_path=raw_path, raw_member=f"{doc_id}.pdf",
                       source_url="https://indian-supreme-court-judgments.s3.amazonaws.com/x.tar")


def test_summary_counts_statuses_types_and_date_range(tmp_path, registry):
    raw = RawStore(tmp_path / "raw")
    tar = raw.put_bytes("t3", "sc/2019.tar", b"x" * 100)
    registry.upsert(_judgment("sc:a", date(2019, 1, 2), tar.relative))
    registry.upsert(_judgment("sc:b", date(2023, 5, 6), tar.relative))
    registry.set_normalized("sc:a", text_path="t3/a.txt", status="ok", page_count=2)
    (summary,) = report_module.summarize(registry, raw)
    assert summary.tier == "t3" and summary.documents == 2
    assert summary.by_status == {"ok": 1, "pending": 1} and summary.by_doc_type == {"judgment": 2}
    assert (summary.date_min, summary.date_max) == (date(2019, 1, 2), date(2023, 5, 6))
    assert summary.raw_bytes == 100  # one archive, counted once


def test_check_provenance_flags_missing_raw_file(tmp_path, registry):
    raw = RawStore(tmp_path / "raw")
    good = raw.put_bytes("t0", "fake/ok.pdf", b"%PDF-ok")
    registry.upsert(make_record("ok", sha256=good.sha256, raw_path=good.relative))
    registry.upsert(make_record("gone", raw_path="t0/fake/missing.pdf"))
    problems = report_module.check_provenance(registry, raw)
    assert len(problems) == 1 and "gone" in problems[0]


def test_check_provenance_flags_changed_bytes_and_blank_licence(tmp_path, registry):
    raw = RawStore(tmp_path / "raw")
    good = raw.put_bytes("t0", "fake/ok.pdf", b"%PDF-ok")
    registry.upsert(make_record("tampered", sha256="b" * 64, raw_path=good.relative))
    registry.upsert(make_record("nolicence", sha256=good.sha256, raw_path=good.relative, licence=" "))
    problems = report_module.check_provenance(registry, raw)
    assert any("tampered" in p and "sha256" in p for p in problems)
    assert any("nolicence" in p and "licence" in p for p in problems)


def test_markdown_output_has_one_row_per_tier(tmp_path, registry, settings, monkeypatch, capsys):
    raw = RawStore(settings.paths.raw_dir)
    pdf = raw.put_bytes("t0", "fake/ok.pdf", b"%PDF-ok")
    registry.upsert(make_record("a", sha256=pdf.sha256, raw_path=pdf.relative))
    registry.upsert(_judgment("sc:a", date(2019, 1, 2), "t3/sc/none.tar"))
    monkeypatch.setattr(report_module, "get_settings", lambda: settings)
    assert report_module.main(["--markdown"]) == 0
    rows = [line for line in capsys.readouterr().out.splitlines() if line.startswith("| t")]
    assert [r.split("|")[1].strip() for r in rows] == ["t0", "t3"]
    assert report_module.main(["--check-provenance"]) == 1  # the t3 archive is missing
