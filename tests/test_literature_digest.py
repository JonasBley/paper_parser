"""Local unit tests for literature_digest (no network or model downloads)."""
from __future__ import annotations

import json
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import literature_digest as ld


def valid_payload(**overrides) -> dict:
    data = {
        "reasoning": "Focuses on teaching quantum mechanics concepts to undergraduates.",
        "needs_review": False,
        **{k: False for k in ld.BOOLEAN_FIELDS},
    }
    data["Educational Focus"] = True
    data["Quantum/Modern Curriculum"] = True
    data.update(overrides)
    return data


class ValidationTests(unittest.TestCase):
    def test_valid_classification(self):
        raw = json.dumps(valid_payload())
        parsed = ld.validate_classification(raw)
        self.assertTrue(parsed["Educational Focus"])
        self.assertTrue(parsed["Quantum/Modern Curriculum"])

    def test_strips_single_code_fence(self):
        raw = "```json\n" + json.dumps(valid_payload()) + "\n```"
        parsed = ld.validate_classification(raw)
        self.assertFalse(parsed["needs_review"])

    def test_rejects_contradictory_education_label(self):
        raw = json.dumps(valid_payload(**{"Educational Focus": False, "Workforce": True}))
        with self.assertRaises(ValueError):
            ld.validate_classification(raw)

    def test_rejects_non_bool_category(self):
        raw = json.dumps(valid_payload(**{"Review Paper": "false"}))
        with self.assertRaises(ValueError):
            ld.validate_classification(raw)

    def test_rejects_empty_reasoning(self):
        raw = json.dumps(valid_payload(reasoning="   "))
        with self.assertRaises(ValueError):
            ld.validate_classification(raw)

    def test_rejects_missing_field(self):
        payload = valid_payload()
        del payload["Workforce"]
        with self.assertRaises(ValueError):
            ld.validate_classification(json.dumps(payload))


class IdentifierAndRoutingTests(unittest.TestCase):
    def test_normalized_doi(self):
        self.assertEqual(ld.normalized_doi("https://doi.org/10.1103/PhysRevX.1.010101"), "10.1103/physrevx.1.010101")
        self.assertEqual(ld.normalized_doi("doi: 10.1038/s41586-024-00001-x"), "10.1038/s41586-024-00001-x")
        self.assertIsNone(ld.normalized_doi("not-a-doi"))

    def test_arxiv_id(self):
        self.assertEqual(ld.arxiv_id("https://arxiv.org/abs/2501.12345v2"), "2501.12345")
        self.assertEqual(ld.arxiv_id("quant-ph/0102034v1"), "quant-ph/0102034")
        self.assertIsNone(ld.arxiv_id("invalid"))

    def test_routing(self):
        ed_paper = {"evaluation": {"status": "classified", "labels": valid_payload()}}
        tech_labels = {k: False for k in ld.BOOLEAN_FIELDS}
        tech_labels["Experimental Advances"] = True
        tech_paper = {"evaluation": {"status": "classified", "labels": tech_labels}}
        other_paper = {"evaluation": {"status": "classified", "labels": {k: False for k in ld.BOOLEAN_FIELDS}}}
        review_paper = {"evaluation": {"status": "needs_review", "labels": valid_payload()}}
        self.assertEqual(ld.route(ed_paper), "education")
        self.assertEqual(ld.route(tech_paper), "technical")
        self.assertEqual(ld.route(other_paper), "other")
        self.assertEqual(ld.route(review_paper), "needs_review")


class ArchiveAndConfigTests(unittest.TestCase):
    def test_archive_upsert_and_doi_merge(self):
        with tempfile.TemporaryDirectory() as tmp:
            db = ld.Archive(Path(tmp) / "test.db")
            try:
                run_id = db.start_run({"mode": "backfill"})
                r1 = db.upsert({
                    "title": "Quantum teaching",
                    "abstract": "Preprint abstract text.",
                    "abstract_source": "arXiv",
                    "arxiv_id": "2501.00001",
                    "sources": ["arXiv"],
                    "publication_date": "2025-01-01",
                    "publication_date_source": "arXiv",
                }, run_id)
                r2 = db.upsert({
                    "title": "Quantum teaching",
                    "abstract": "Publisher abstract text.",
                    "abstract_source": "APS PRPER",
                    "arxiv_id": "2501.00001",
                    "doi": "10.1103/PhysRevPhysEducRes.21.010101",
                    "sources": ["APS PRPER"],
                    "publication_date": "2025-02-01",
                    "publication_date_source": "APS PRPER",
                }, run_id)
                self.assertEqual(r1, r2)
                papers = db.papers(run_id)
                self.assertEqual(len(papers), 1)
                self.assertEqual(papers[0]["abstract"], "Publisher abstract text.")
                self.assertEqual(sorted(papers[0]["sources"]), ["APS PRPER", "arXiv"])
            finally:
                db.close()

    def test_load_dotenv_respects_existing_env(self):
        with tempfile.TemporaryDirectory() as tmp:
            env_file = Path(tmp) / ".env"
            env_file.write_text("TEST_LD_A=from_file\nTEST_LD_B='quoted'\n", encoding="utf-8")
            with patch.dict(os.environ, {"TEST_LD_A": "from_shell"}, clear=False):
                os.environ.pop("TEST_LD_B", None)
                ld.load_dotenv(env_file)
                self.assertEqual(os.environ["TEST_LD_A"], "from_shell")
                self.assertEqual(os.environ["TEST_LD_B"], "quoted")
                os.environ.pop("TEST_LD_B", None)

    def test_classify_with_fake_ollama_response(self):
        class FakeResp:
            def json(self):
                return {"choices": [{"finish_reason": "stop", "message": {"content": json.dumps(valid_payload())}}]}

        class FakeHttp:
            requests = SimpleNamespace(exceptions=SimpleNamespace(RequestException=RuntimeError))

            def __init__(self):
                self.calls = []

            def request(self, method, url, **kwargs):
                self.calls.append((method, url, kwargs))
                return FakeResp()

        args = SimpleNamespace(
            llm_url="http://127.0.0.1:11434/v1/chat/completions",
            llm_model="qwen2.5:14b",
            llm_timeout=30.0,
            max_input_chars=20000,
            min_abstract_chars=50,
            json_mode=True,
            reasoning_effort="none",
        )
        paper = {
            "title": "Teaching qubits with polarization",
            "abstract": "We investigate undergraduate students' mental models of qubits using polarization states in an introductory course.",
            "source_categories": ["physics.ed-ph"],
        }
        http = FakeHttp()
        result = ld.classify(http, paper, args, "")
        self.assertEqual(result["status"], "classified")
        self.assertTrue(result["labels"]["Educational Focus"])
        self.assertEqual(http.calls[0][2]["json"]["response_format"], {"type": "json_object"})
        self.assertEqual(http.calls[0][2]["json"]["reasoning_effort"], "none")

    def test_last_archive_date_and_catch_up_windows(self):
        with tempfile.TemporaryDirectory() as tmp:
            db = ld.Archive(Path(tmp) / "test.db")
            try:
                self.assertIsNone(ld.last_archive_date(db))
                # Fallback to record publication_date + 1 day when no completed runs exist.
                rid = db.start_run({"mode": "backfill", "start": "2026-10-01T00:00:00+00:00", "end": "2026-10-05T00:00:00+00:00"})
                db.upsert({"title": "Paper", "sources": ["arXiv"], "publication_date": "2026-10-04"}, rid)
                self.assertEqual(ld.last_archive_date(db), ld.parse_time("2026-10-05T00:00:00+00:00"))

                # Complete run end takes precedence over records, while partial runs are ignored.
                db.conn.execute("UPDATE runs SET completed_at=?, health=? WHERE id=?",
                                ("2026-10-06T00:00:00+00:00", json.dumps({"arXiv": {"status": "complete"}}), rid))
                rid_partial = db.start_run({"mode": "backfill", "start": "2026-10-05T00:00:00+00:00", "end": "2026-10-12T00:00:00+00:00"})
                db.conn.execute("UPDATE runs SET completed_at=?, health=? WHERE id=?",
                                ("2026-10-13T00:00:00+00:00", json.dumps({"arXiv": {"status": "partial"}}), rid_partial))
                db.conn.commit()
                self.assertEqual(ld.last_archive_date(db), ld.parse_time("2026-10-05T00:00:00+00:00"))

                # Watermark advances the date further.
                db.conn.execute("INSERT INTO watermarks VALUES ('arXiv', '2026-10-08T00:00:00+00:00')")
                db.conn.commit()
                self.assertEqual(ld.last_archive_date(db), ld.parse_time("2026-10-08T00:00:00+00:00"))

                windows = ld.catch_up_windows(ld.parse_time("2026-10-08T00:00:00+00:00"),
                                              ld.parse_time("2026-11-05T00:00:00+00:00"), 12)
                self.assertEqual(
                    [(ld.iso(s)[:10], ld.iso(e)[:10]) for s, e in windows],
                    [("2026-10-08", "2026-10-20"), ("2026-10-20", "2026-11-01"), ("2026-11-01", "2026-11-05")],
                )
            finally:
                db.close()

    def test_ingest_arxiv_oai_filtering_and_pagination(self):
        page1 = b"""<?xml version="1.0" encoding="UTF-8"?>
        <OAI-PMH xmlns="http://www.openarchives.org/OAI/2.0/">
          <ListRecords>
            <record>
              <header><identifier>oai:arXiv.org:2610.00001</identifier><datestamp>2026-10-08</datestamp></header>
              <metadata><arXiv xmlns="http://arxiv.org/OAI/arXiv/">
                <id>2610.00001</id><created>2026-10-08</created>
                <authors><author><keyname>Doe</keyname><forenames>Jane</forenames></author></authors>
                <title>Quantum Ed Study</title><categories>physics.ed-ph quant-ph</categories>
                <doi>10.1103/PhysRevPhysEducRes.22.010101</doi>
                <abstract>Teaching quantum mechanics with visual models.</abstract>
              </arXiv></metadata>
            </record>
            <record>
              <header><identifier>oai:arXiv.org:2001.00002</identifier><datestamp>2026-10-08</datestamp></header>
              <metadata><arXiv xmlns="http://arxiv.org/OAI/arXiv/">
                <id>2001.00002</id><created>2020-01-05</created>
                <title>Old Updated Paper</title><categories>quant-ph</categories>
                <abstract>Old preprint updated in 2026.</abstract>
              </arXiv></metadata>
            </record>
            <record>
              <header status="deleted"><identifier>oai:arXiv.org:2610.00003</identifier><datestamp>2026-10-08</datestamp></header>
            </record>
            <resumptionToken>tok1</resumptionToken>
          </ListRecords>
        </OAI-PMH>"""
        page2 = b"""<?xml version="1.0" encoding="UTF-8"?>
        <OAI-PMH xmlns="http://www.openarchives.org/OAI/2.0/">
          <ListRecords>
            <record>
              <header><identifier>oai:arXiv.org:2610.00004</identifier><datestamp>2026-10-08</datestamp></header>
              <metadata><arXiv xmlns="http://arxiv.org/OAI/arXiv/">
                <id>2610.00004</id><created>2026-10-08</created>
                <title>Unrelated Optics</title><categories>physics.optics</categories>
                <abstract>Not in target categories.</abstract>
              </arXiv></metadata>
            </record>
            <resumptionToken/>
          </ListRecords>
        </OAI-PMH>"""
        empty = b"""<?xml version="1.0" encoding="UTF-8"?>
        <OAI-PMH xmlns="http://www.openarchives.org/OAI/2.0/">
          <error code="noRecordsMatch">No matching records</error>
        </OAI-PMH>"""

        class FakeHttp:
            def __init__(self):
                self.calls = []

            def arxiv_oai(self, params):
                self.calls.append(dict(params))
                if params.get("resumptionToken") == "tok1":
                    return SimpleNamespace(content=page2)
                if params.get("set") == "physics:quant-ph":
                    return SimpleNamespace(content=page1)
                return SimpleNamespace(content=empty)

        with tempfile.TemporaryDirectory() as tmp:
            db = ld.Archive(Path(tmp) / "test.db")
            try:
                rid = db.start_run({"mode": "backfill"})
                http = FakeHttp()
                health = ld.ingest_arxiv_oai(
                    http, db, rid,
                    ld.parse_time("2026-10-08T00:00:00+00:00"),
                    ld.parse_time("2026-10-09T00:00:00+00:00"),
                    monitor=False,
                )
                self.assertEqual(health["status"], "complete")
                self.assertEqual(health["saved"], 1)
                papers = db.papers(rid)
                self.assertEqual(len(papers), 1)
                self.assertEqual(papers[0]["arxiv_id"], "2610.00001")
                self.assertEqual(papers[0]["authors"], [{"name": "Jane Doe"}])
                self.assertEqual(papers[0]["doi"], "10.1103/physrevphyseducres.22.010101")
            finally:
                db.close()

    def test_ingest_arxiv_oai_omits_future_until_date(self):
        empty = b"""<?xml version="1.0" encoding="UTF-8"?>
        <OAI-PMH xmlns="http://www.openarchives.org/OAI/2.0/">
          <error code="noRecordsMatch">No matching records</error>
        </OAI-PMH>"""

        class FakeHttp:
            def __init__(self):
                self.calls = []

            def arxiv_oai(self, params):
                self.calls.append(dict(params))
                return SimpleNamespace(content=empty)

        with tempfile.TemporaryDirectory() as tmp:
            db = ld.Archive(Path(tmp) / "test.db")
            try:
                rid = db.start_run({"mode": "backfill"})
                http = FakeHttp()
                fixed_now = ld.parse_time("2026-12-10T06:00:00+00:00")
                with patch.object(ld, "now", return_value=fixed_now):
                    health = ld.ingest_arxiv_oai(
                        http, db, rid,
                        ld.parse_time("2026-11-25T00:00:00+00:00"),
                        ld.parse_time("2026-12-07T00:00:00+00:00"),
                        monitor=False,
                    )
                self.assertEqual(health["status"], "complete")
                self.assertTrue(http.calls)
                for call in http.calls:
                    self.assertNotIn("until", call)
            finally:
                db.close()

    def test_write_reports_routes_to_category_folders(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            config = {"mode": "backfill", "start": "2026-12-07T00:00:00+00:00", "end": "2026-12-10T00:00:00+00:00"}
            health = {"arXiv": {"status": "complete", "received": 1, "saved": 1}}
            papers = [{
                "id": "p1", "title": "Quantum Ed", "abstract": "Teaching qubits.", "sources": ["arXiv"],
                "authors": [{"name": "Jane Doe"}], "url": "https://arxiv.org/abs/2612.00001",
                "publication_date": "2026-12-08", "date_precision": "day", "change": "new",
                "evaluation": {"status": "classified", "labels": valid_payload(), "reasoning": "Edu.",
                               "education_score": 0.8, "technical_score": 0.2, "best_profile": "Quantum"},
                "evaluation_cached": False,
            }]
            ld.write_reports(papers, "run123", config, health, base)
            stem = "2026-12-07_to_2026-12-10_run123"
            self.assertTrue((base / "digest_education" / f"digest_education_{stem}.md").exists())
            self.assertTrue((base / "digest_technical" / f"digest_technical_{stem}.md").exists())
            self.assertTrue((base / "other_digests" / f"digest_other_{stem}.md").exists())
            self.assertTrue((base / "other_digests" / f"digest_skipped_{stem}.md").exists())
            self.assertTrue((base / "other_digests" / f"summary_{stem}.json").exists())
            self.assertTrue((base / "other_digests" / f"papers_{stem}.json").exists())
            self.assertTrue((base / "digest_failed" / f"digest_needs_review_{stem}.md").exists())
            self.assertTrue((base / "digest_failed" / f"digest_failed_{stem}.md").exists())

    def test_earliest_archive_date_and_resumable_run(self):
        with tempfile.TemporaryDirectory() as tmp:
            db = ld.Archive(Path(tmp) / "test.db")
            try:
                self.assertIsNone(ld.earliest_archive_date(db))
                rid1 = db.start_run({
                    "mode": "backfill", "start": "2026-09-24T00:00:00+00:00", "end": "2026-10-06T00:00:00+00:00",
                    "sources": "arxiv", "journals": list(ld.JOURNALS),
                })
                db.conn.execute("UPDATE runs SET completed_at=?, health=? WHERE id=?",
                                ("2026-10-06T12:00:00+00:00", json.dumps({"arXiv": {"status": "complete"}}), rid1))
                # An interrupted run for the preceding window whose retrieval completed should be auto-resumable,
                # while earliest_archive_date still points at 2026-09-24.
                rid2 = db.start_run({
                    "mode": "backfill", "start": "2026-09-12T00:00:00+00:00", "end": "2026-09-24T00:00:00+00:00",
                    "sources": "arxiv", "journals": list(ld.JOURNALS),
                })
                db.conn.execute("UPDATE runs SET health=? WHERE id=?",
                                (json.dumps({"arXiv": {"status": "complete"}}), rid2))
                db.conn.commit()

                earliest = ld.earliest_archive_date(db)
                self.assertEqual(earliest, ld.parse_time("2026-09-24T00:00:00+00:00"))
                args = SimpleNamespace(mode="backfill", sources="arxiv", journal=None)
                res = ld.find_resumable_run(db, earliest, args)
                self.assertIsNotNone(res)
                self.assertEqual(res[0], rid2)
                self.assertEqual(res[1], ld.parse_time("2026-09-12T00:00:00+00:00"))
                self.assertEqual(res[2], ld.parse_time("2026-09-24T00:00:00+00:00"))
            finally:
                db.close()

    def test_dig_back_steps_backward_resumes_and_continues_on_minor_eval_failure(self):
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "test.db"
            db = ld.Archive(db_path)
            try:
                rid_done = db.start_run({
                    "mode": "backfill", "start": "2026-09-24T00:00:00+00:00", "end": "2026-10-06T00:00:00+00:00",
                    "sources": "arxiv", "journals": list(ld.JOURNALS),
                })
                db.conn.execute("UPDATE runs SET completed_at=?, health=? WHERE id=?",
                                ("2026-10-06T12:00:00+00:00", json.dumps({"arXiv": {"status": "complete"}}), rid_done))
                rid_interrupted = db.start_run({
                    "mode": "backfill", "start": "2026-09-12T00:00:00+00:00", "end": "2026-09-24T00:00:00+00:00",
                    "sources": "arxiv", "journals": list(ld.JOURNALS),
                })
                db.conn.execute("UPDATE runs SET health=? WHERE id=?",
                                (json.dumps({"arXiv": {"status": "complete"}}), rid_interrupted))
                db.conn.commit()
            finally:
                db.close()

            seen_calls = []

            def fake_run_window(db_arg, ap, args, start=None, end=None, resume_run_id=None, stats_out=None):
                seen_calls.append((ld.iso(start)[:10], ld.iso(end)[:10], resume_run_id))
                if len(seen_calls) == 1:
                    # First chunk: resumed interrupted run with 1/100 failed eval (<5%) -> should continue
                    stats_out.update(run_id=resume_run_id, sources_complete=True, failed=1, total=100)
                    return 2
                # Second chunk: clean run
                stats_out.update(run_id="newrun", sources_complete=True, failed=0, total=50)
                return 0

            with patch.object(ld, "_run_window", side_effect=fake_run_window):
                rc = ld.main([
                    "--db", str(db_path),
                    "--output", tmp,
                    "--sources", "arxiv",
                    "--dig-back",
                    "--chunk-days", "12",
                    "--max-chunks", "2",
                ])
            self.assertEqual(rc, 0)
            self.assertEqual(seen_calls, [
                ("2026-09-12", "2026-09-24", rid_interrupted),
                ("2026-08-31", "2026-09-12", None),
            ])

    def test_dig_back_stops_on_high_eval_failure_and_leaves_run_resumable(self):
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "test.db"
            db = ld.Archive(db_path)
            try:
                rid_done = db.start_run({
                    "mode": "backfill", "start": "2026-09-24T00:00:00+00:00", "end": "2026-10-06T00:00:00+00:00",
                    "sources": "arxiv", "journals": list(ld.JOURNALS),
                })
                db.conn.execute(
                    "UPDATE runs SET completed_at=?, health=? WHERE id=?",
                    ("2026-10-06T12:00:00+00:00",
                     json.dumps({"arXiv": {"status": "complete"}, "Abstract enrichment": {"status": "partial"}}),
                     rid_done),
                )
                db.conn.commit()
            finally:
                db.close()

            created_id = []

            def fake_run_high_fail(db_arg, ap, args, start=None, end=None, resume_run_id=None, stats_out=None):
                rid = db_arg.start_run({
                    "mode": args.mode, "start": ld.iso(start), "end": ld.iso(end),
                    "sources": args.sources, "journals": args.journal or list(ld.JOURNALS),
                })
                db_arg.conn.execute(
                    "UPDATE runs SET completed_at=?, health=? WHERE id=?",
                    ("2026-12-11T00:00:00+00:00", json.dumps({"arXiv": {"status": "complete"}}), rid),
                )
                db_arg.conn.commit()
                created_id.append(rid)
                stats_out.update(run_id=rid, sources_complete=True, failed=10, total=100)
                return 2

            with patch.object(ld, "_run_window", side_effect=fake_run_high_fail):
                rc = ld.main(["--db", str(db_path), "--output", tmp, "--sources", "arxiv", "--dig-back", "--chunk-days", "12"])
            self.assertEqual(rc, 2)

            db = ld.Archive(db_path)
            try:
                # Partial optional abstract enrichment on rid_done did not hide 2026-09-24,
                # and high-failure chunk was left resumable instead of advancing earliest_archive_date.
                earliest = ld.earliest_archive_date(db)
                self.assertEqual(earliest, ld.parse_time("2026-09-24T00:00:00+00:00"))
                args = SimpleNamespace(mode="backfill", sources="arxiv", journal=None)
                res = ld.find_resumable_run(db, earliest, args)
                self.assertIsNotNone(res)
                self.assertEqual(res[0], created_id[0])
            finally:
                db.close()

    def test_dig_back_stops_on_incomplete_source_retrieval(self):
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "test.db"
            db = ld.Archive(db_path)
            try:
                rid_done = db.start_run({
                    "mode": "backfill", "start": "2026-09-24T00:00:00+00:00", "end": "2026-10-06T00:00:00+00:00",
                    "sources": "arxiv", "journals": list(ld.JOURNALS),
                })
                db.conn.execute("UPDATE runs SET completed_at=?, health=? WHERE id=?",
                                ("2026-10-06T12:00:00+00:00", json.dumps({"arXiv": {"status": "complete"}}), rid_done))
                db.conn.commit()
            finally:
                db.close()

            calls = []

            def fake_partial_source(db_arg, ap, args, start=None, end=None, resume_run_id=None, stats_out=None):
                calls.append((ld.iso(start)[:10], ld.iso(end)[:10]))
                stats_out.update(run_id="partialrun", sources_complete=False, failed=0, total=10)
                return 2

            with patch.object(ld, "_run_window", side_effect=fake_partial_source):
                rc = ld.main(["--db", str(db_path), "--output", tmp, "--sources", "arxiv", "--dig-back", "--max-chunks", "3"])
            self.assertEqual(rc, 2)
            self.assertEqual(calls, [("2026-09-12", "2026-09-24")])


if __name__ == "__main__":
    unittest.main()
