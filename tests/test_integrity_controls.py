import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from artifact_integrity import (
    ACCUMULATING_CSV_FILES,
    PROTOCOL_VERSION,
    REQUIRED_PUBLISHED_FILES,
    build_run_manifest,
    read_json_strict,
    validate_ledger_preservation,
    validate_status_markers,
    verify_run_manifest,
    write_ledger_baseline,
    write_json_strict,
)


def test_strict_json_converts_nonfinite_values_to_null(tmp_path):
    path = tmp_path / "report.json"
    write_json_strict(path, {"bad": float("nan"), "good": 1.5})
    assert json.loads(path.read_text()) == {"bad": None, "good": 1.5}
    assert read_json_strict(path)["bad"] is None


def test_strict_json_rejects_legacy_nan_token(tmp_path):
    path = tmp_path / "legacy.json"
    path.write_text('{"bad": NaN}', encoding="utf-8")
    with pytest.raises(ValueError):
        read_json_strict(path)


def test_backfill_uses_completed_exchange_session_gate():
    text = Path(".github/workflows/daily-backfill.yml").read_text(encoding="utf-8")
    assert "should_run = manual or settled" not in text
    assert "latest_completed_xnys_session" in text
    assert "completed != session_date" in text


def test_workflows_publish_dashboard_and_manifest():
    for workflow in ["tuesday-pipeline.yml", "daily-backfill.yml"]:
        text = Path(".github/workflows", workflow).read_text(encoding="utf-8")
        assert "sync_dashboard.py" in text
        assert "artifact_integrity.py" in text
        assert "artifacts_manifest.json" in text
        assert "gh workflow run pages.yml" in text
        assert "--strategy-option=ours" not in text


def test_backfill_process_propagates_failure_exit_code(tmp_path):
    script = Path("backfill_realized.py").resolve()
    result = subprocess.run(
        [sys.executable, str(script), "--session", "2026-12-21"],
        env={**os.environ, "PRICECALL_ROOT": str(tmp_path)},
        capture_output=True, text=True,
    )
    assert result.returncode == 1
    assert "prediction_log.csv is missing" in result.stdout
    assert "Part 3 summary regeneration failed after backfill" in script.read_text(encoding="utf-8")


def test_workflows_retry_pending_targets_and_reconcile_before_prospective_scoring():
    backfill = Path(".github/workflows/daily-backfill.yml").read_text(encoding="utf-8")
    production = Path(".github/workflows/tuesday-pipeline.yml").read_text(encoding="utf-8")
    assert "completed != session_date or bool(pending)" in backfill
    assert "if [ \"$result\" -eq 75 ]" in backfill
    assert "if: steps.backfill.outputs.ready == 'true'" in backfill
    assert production.index("Run pipeline") < production.index(
        "backfill_realized.py --close-source part0"
    ) < production.index("Evaluate fixed prospective paper cohort")


def test_production_gate_is_idempotent_by_completed_xnys_session():
    text = Path(".github/workflows/tuesday-pipeline.yml").read_text(encoding="utf-8")
    assert "session_date, completed, status = production_session_gate" in text
    assert "PRICECALL_RUN_DATE_ET={session_date}" in text
    assert 'if event == "workflow_dispatch"' not in text
    assert "|| github.event_name == 'workflow_dispatch'" not in text
    assert "if: steps.gate.outputs.run == 'true'" in text
    assert 'cron: "45 20 * * 1-5"' in text
    assert 'cron: "22 23 * * 1-5"' in text
    assert "Production gate: {status}" in text
    assert "ALREADY_COMPLETE" in text
    assert "GITHUB_STEP_SUMMARY" in text
    assert 'cron: "7 23 * * 1-5"' in Path(
        ".github/workflows/daily-backfill.yml"
    ).read_text(encoding="utf-8")


def test_workflows_use_locked_dependencies_and_retain_research_bundle():
    production = Path(".github/workflows/tuesday-pipeline.yml").read_text(encoding="utf-8")
    backfill = Path(".github/workflows/daily-backfill.yml").read_text(encoding="utf-8")
    ci = Path(".github/workflows/ci.yml").read_text(encoding="utf-8")
    verification = Path("verify_audit.sh").read_text(encoding="utf-8")
    assert "requirements-lock.txt" in production
    assert "requirements-lock.txt" in backfill
    assert "bash verify_audit.sh" in ci
    assert "requirements-ci-lock.txt" in verification
    assert "pip install --no-cache-dir -r requirements-lock.txt" in production
    assert "pip install --no-cache-dir -r requirements-lock.txt" in backfill
    assert "pip install --no-cache-dir -r requirements-ci-lock.txt" in verification
    assert 'cache: "pip"' not in production
    assert 'cache: "pip"' not in backfill
    assert "cache: pip" not in ci
    assert "actions/upload-artifact@ea165f8d65b6e75b540449e92b4886f43607fa02" in production
    assert "retention-days: 90" in production


def test_workflows_fail_closed_and_guard_accumulating_ledgers():
    for workflow in ("tuesday-pipeline.yml", "daily-backfill.yml"):
        text = Path(".github/workflows", workflow).read_text(encoding="utf-8")
        assert "starting fresh" not in text
        assert "--write-ledger-baseline" in text
        assert "--verify-ledger-baseline" in text
        assert "artifacts_part10_bot/trade_log.csv" in text


def test_research_branch_cannot_commit_artifacts_or_deploy_pages():
    for name, commit_step in (
        ("tuesday-pipeline.yml", "Commit and push artifacts"),
        ("daily-backfill.yml", "Commit and push backfill artifacts"),
    ):
        workflow = Path(".github/workflows", name).read_text(encoding="utf-8")
        for step in (commit_step, "Deploy the committed dashboard"):
            condition = workflow.split(f"- name: {step}", 1)[1].split("\n", 2)[1]
            assert "github.ref_name == 'main'" in condition


def test_repository_enforces_cross_platform_manifest_line_endings():
    attributes = Path(".gitattributes").read_text(encoding="utf-8")
    assert "* text=auto eol=lf" in attributes.splitlines()
    for pattern in ("*.parquet binary", "*.pkl binary", "*.pdf binary"):
        assert pattern in attributes.splitlines()


def test_ledger_baseline_detects_history_shrink(tmp_path):
    for rel in ACCUMULATING_CSV_FILES:
        path = tmp_path / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("Date,value\n2026-09-10,1\n2026-09-11,2\n", encoding="utf-8")
    baseline = tmp_path / "runner" / "ledger-baseline.json"
    write_ledger_baseline(tmp_path, baseline)
    assert validate_ledger_preservation(tmp_path, baseline) == []

    shrunk = tmp_path / "artifacts_part8" / "execution_cost_tape.csv"
    shrunk.write_text("Date,value\n2026-09-11,2\n", encoding="utf-8")
    failures = validate_ledger_preservation(tmp_path, baseline)

    assert failures == [
        "accumulating ledger shrank: artifacts_part8/execution_cost_tape.csv "
        "rows_before=2 rows_after=1"
    ]


def test_dashboard_snapshot_excludes_legacy_evidence(tmp_path):
    from sync_dashboard import build_snapshot

    sources = {
        "artifacts_part2_g532/predictions/part2_g532_summary.json": {
            "publish_mode": "FAIL_CLOSED_NEUTRAL", "final_pass": False,
            "part1_data_freshness_ok": False,
            "macro_point_in_time_ok": False,
            "historical_evidence_ok": False,
            "historical_brier_skill_causal": -0.01,
            "delong_overall_auc": {"auc": 0.51, "p_one_sided": 0.30},
            "distributional_diagnostics": {"conf_coverage": 0.89},
        },
        "artifacts_part3_v1/part3_summary.json": {
            "publish_mode": "FAIL_CLOSED_NEUTRAL", "deployment_mode": "DEFENSE_ONLY",
            "current_alpha_live_status": "SHADOW", "final_pass": False,
        },
        "artifacts_part9/live_attribution_report.json": {
            "evidence_cohort": PROTOCOL_VERSION, "n_live_realized": 0,
            "legacy_realized_rows": 28, "health_status": "IMMATURE",
        },
    }
    for rel, payload in sources.items():
        write_json_strict(tmp_path / rel, payload)
    snapshot = build_snapshot(tmp_path)
    assert snapshot["publish_mode"] == "FAIL_CLOSED_NEUTRAL"
    assert snapshot["data_freshness_ok"] is False
    assert snapshot["evidence"]["eligible_realized"] == 0
    assert snapshot["evidence"]["legacy_realized_excluded"] == 28
    assert snapshot["operator_validation"]["status"] == "NOT_VALIDATED"
    assert snapshot["metrics"]["backtest_auc_p_value"] == 0.30
    assert snapshot["prediction_interval"]["nominal_coverage"] == 0.90
    assert snapshot["prediction_interval"]["empirical_coverage"] == 0.89


def test_dashboard_marks_last_successful_pipeline_stale(tmp_path, monkeypatch):
    import sync_dashboard

    sources = {
        "artifacts_part2_g532/predictions/part2_g532_summary.json": {
            "publish_mode": "NORMAL",
            "final_pass": True,
            "part1_data_freshness_ok": True,
            "macro_point_in_time_ok": True,
            "historical_evidence_ok": True,
            "historical_brier_skill_causal": 0.01,
            "delong_overall_auc": {"auc": 0.55, "p_one_sided": 0.05},
        },
        "artifacts_part3_v1/part3_summary.json": {
            "publish_mode": "NORMAL",
            "deployment_mode": "NORMAL",
            "final_pass": True,
            "current_regime": "risk_on",
        },
        "artifacts_part9/live_attribution_report.json": {
            "evidence_cohort": PROTOCOL_VERSION,
            "n_live_realized": 60,
            "legacy_realized_rows": 28,
            "health_status": "HEALTHY",
        },
        "artifacts_part0/part0_meta.json": {
            "date_range": {"end": "2026-09-04"},
        },
        "artifacts_part1/part1_meta.json": {"asof_date": "2026-09-04"},
        "artifacts_part7/current_target_weights.json": {
            "Date": "2026-09-04",
            "regime_label": "risk_on",
        },
        "artifacts_part10_bot/pipeline_status.json": {
            "pipeline_run_date": "2026-09-04",
            "expected_completed_market_session": "2026-09-04",
        },
    }
    for rel, payload in sources.items():
        write_json_strict(tmp_path / rel, payload)
    monkeypatch.setattr(
        sync_dashboard,
        "latest_completed_xnys_session",
        lambda: __import__("pandas").Timestamp("2026-09-10"),
    )

    snapshot = sync_dashboard.build_snapshot(tmp_path)

    assert snapshot["governance_final_pass"] is True
    assert snapshot["final_pass"] is False
    assert snapshot["governance_publish_mode"] == "NORMAL"
    assert snapshot["publish_mode"] == "FAIL_CLOSED_STALE"
    assert snapshot["deployment_mode"] == "NO_ACTION_STALE"
    assert snapshot["source_data_freshness_ok"] is True
    assert snapshot["publication_freshness_ok"] is False
    assert snapshot["data_freshness_ok"] is False
    assert snapshot["lineage"]["prediction_tape_paused"] is True
    assert snapshot["lineage"]["publication_session_age"] == 3
    assert snapshot["operator_validation"]["status"] == "NOT_VALIDATED"
    assert "published production is 3 completed XNYS session(s) behind" in " ".join(
        snapshot["operator_validation"]["reasons"]
    )


def test_dashboard_html_sync_updates_ledger_and_binds_snapshot(tmp_path):
    import pandas as pd

    from sync_dashboard import sync_html

    (tmp_path / "artifacts_part3").mkdir()
    pd.DataFrame([{
        "target_date": "2026-09-03",
        "px_voo_call_1d": 100.0,
        "base_rate": 0.197,
        "model_protocol_version": PROTOCOL_VERSION,
        "evidence_eligible": 1,
    }]).to_csv(tmp_path / "artifacts_part3" / "prediction_log.csv", index=False)
    (tmp_path / "index.html").write_text(
        "<html><body><script>\nconst rows=[{\"old\":true}];\n"
        "const botRows=[{\"date\":\"legacy\"}];\n</script></body></html>",
        encoding="utf-8",
    )
    sync_html(tmp_path)
    html = (tmp_path / "index.html").read_text(encoding="utf-8")
    assert '"target_date":"2026-09-03"' in html
    assert '"base_rate":0.197' in html
    assert "const botRows=[];" in html
    assert 'id="pricecall-verified-snapshot"' in html
    assert "AUC p-value" in html
    assert "operator_validation.status" in html
    assert "Verified snapshot unavailable" in html


def test_dashboard_html_sync_writes_canonical_lf_bytes(tmp_path):
    import pandas as pd

    from sync_dashboard import sync_html

    (tmp_path / "artifacts_part3").mkdir()
    pd.DataFrame([{
        "target_date": "2026-09-03",
        "px_voo_call_1d": 100.0,
        "base_rate": 0.197,
        "model_protocol_version": PROTOCOL_VERSION,
        "evidence_eligible": 1,
    }]).to_csv(tmp_path / "artifacts_part3" / "prediction_log.csv", index=False)
    index = tmp_path / "index.html"
    index.write_bytes(
        b"<html>\r\n<body><script>\r\n"
        b"const rows=[];\r\nconst botRows=[];\r\n"
        b"</script></body></html>\r\n"
    )

    sync_html(tmp_path)

    content = index.read_bytes()
    assert b"\r\n" not in content
    assert content.endswith(b"\n")


def test_dashboard_date_parsing_accepts_mixed_formats_and_rejects_bad_values(tmp_path):
    import pandas as pd

    from sync_dashboard import _latest_record

    path = tmp_path / "signal_log.csv"
    pd.DataFrame([
        {"run_date": "2026-09-10 00:00:00", "p_tail": 0.30},
        {"run_date": "2026-09-11T00:00:00Z", "p_tail": 0.20},
    ]).to_csv(path, index=False)
    assert _latest_record(path, ("run_date",))["p_tail"] == pytest.approx(0.20)

    pd.DataFrame([{"run_date": "not-a-date", "p_tail": 0.10}]).to_csv(
        path,
        index=False,
    )
    with pytest.raises(ValueError, match="invalid run_date"):
        _latest_record(path, ("run_date",))


def test_dashboard_graphic_matches_tail_risk_decision_objective():
    html = Path("index.html").read_text(encoding="utf-8")

    assert "VOO versus IEF tail-risk decision pipeline" in html
    assert "r<sub>VOO</sub> − r<sub>IEF</sub> &lt; θ<sub>t</sub>" in html
    assert html.count("Price-call diagnostic") == 2
    assert "TAIL EDGE" not in html
    assert 'id="hero-tail-probability"' in html
    assert 'id="hero-gate-state"' in html
    assert "rows.map(r=>r.base_rate)" in html
    assert "rows.map(()=>0.207)" not in html
    assert "orbital" not in html
    assert "No verified paper-signal history is available." in html


def test_dashboard_html_sync_refuses_empty_prediction_ledger(tmp_path):
    from sync_dashboard import sync_html

    (tmp_path / "index.html").write_text(
        "<html><body><script>\nconst rows=[];\nconst botRows=[];\n</script></body></html>",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="prediction_log"):
        sync_html(tmp_path)


def test_pages_bundle_contains_every_local_reference(tmp_path, monkeypatch):
    from prepare_pages import prepare_site

    # This fixture exercises bundling only; source-integrity rejection is tested
    # separately with real manifest-verified repository artifacts.
    monkeypatch.setattr("prepare_pages._source_failures", lambda root: [])

    (tmp_path / "artifacts_dashboard").mkdir()
    (tmp_path / "artifacts_dashboard" / "dashboard_snapshot.json").write_text("{}", encoding="utf-8")
    (tmp_path / "artifacts_part10_bot").mkdir()
    for name in (
        "signal_log.csv", "portfolio_state.json", "performance_report.json",
        "pipeline_status.json", "pipeline_run_date.txt",
    ):
        (tmp_path / "artifacts_part10_bot" / name).write_text("{}", encoding="utf-8")
    (tmp_path / "artifacts_part9").mkdir()
    for name in ("backfill_status.json", "backfill_run_date.txt"):
        (tmp_path / "artifacts_part9" / name).write_text("{}", encoding="utf-8")
    (tmp_path / "index.html").write_text(
        "<a href='artifacts_part10_bot/signal_log.csv'>log</a>"
        "<script>fetch('artifacts_dashboard/dashboard_snapshot.json')</script>",
        encoding="utf-8",
    )
    site = tmp_path / "site"
    prepare_site(tmp_path, site, refresh_snapshot=False)
    assert (site / "artifacts_dashboard" / "dashboard_snapshot.json").is_file()
    assert (site / "artifacts_part10_bot" / "signal_log.csv").is_file()
    assert (site / "artifacts_part10_bot" / "pipeline_status.json").is_file()
    assert (site / "artifacts_part9" / "backfill_status.json").is_file()


def test_second_pass_governance_uses_rowwise_base_rate():
    text = Path("part2_predictor.py").read_text(encoding="utf-8")
    assert 'float(out.loc[i, "base_rate"]),' in text
    assert 'float(out.loc[i, "p_final_cal"]),\n            base_rate,' not in text


def test_pages_workflow_uses_verified_builder():
    text = Path(".github/workflows/pages.yml").read_text(encoding="utf-8")
    assert "python prepare_pages.py --root . --site _site" in text
    assert "workflow_dispatch:" in text
    assert "push:" not in text


def test_manifest_detects_a_post_generation_change(tmp_path):
    for rel in REQUIRED_PUBLISHED_FILES:
        path = tmp_path / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("{}", encoding="utf-8")
    write_json_strict(tmp_path / "artifacts_part10_bot/pipeline_status.json", {"protocol_version": PROTOCOL_VERSION})
    write_json_strict(tmp_path / "artifacts_manifest.json", build_run_manifest(tmp_path))
    assert verify_run_manifest(tmp_path) == []
    (tmp_path / "index.html").write_text("changed", encoding="utf-8")
    assert any("index.html" in failure for failure in verify_run_manifest(tmp_path))


def test_manifest_accepts_equivalent_crlf_checkout(tmp_path):
    paths = []
    for rel in REQUIRED_PUBLISHED_FILES:
        path = tmp_path / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"first\nsecond\n")
        paths.append(path)
    write_json_strict(tmp_path / "artifacts_part10_bot/pipeline_status.json", {"protocol_version": PROTOCOL_VERSION})
    write_json_strict(tmp_path / "artifacts_manifest.json", build_run_manifest(tmp_path))

    for path in paths:
        path.write_bytes(path.read_bytes().replace(b"\n", b"\r\n"))

    assert verify_run_manifest(tmp_path) == []


def test_strict_json_writer_emits_canonical_lf_bytes(tmp_path):
    path = tmp_path / "nested" / "artifact.json"

    write_json_strict(path, {"value": 1, "nested": {"ok": True}})

    content = path.read_bytes()
    assert b"\r\n" not in content
    assert content.endswith(b"\n")
    assert read_json_strict(path) == {"nested": {"ok": True}, "value": 1}


def test_manifest_build_preserves_metadata_when_published_files_are_unchanged(tmp_path):
    for rel in REQUIRED_PUBLISHED_FILES:
        path = tmp_path / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("stable\n", encoding="utf-8")
    write_json_strict(tmp_path / "artifacts_part10_bot/pipeline_status.json", {"protocol_version": PROTOCOL_VERSION})
    first = build_run_manifest(tmp_path)
    first["generated_at_utc"] = "2026-09-22T00:00:00+00:00"
    first["source_code_sha"] = "tested-code-sha"
    first["github_run_id"] = "12345"
    write_json_strict(tmp_path / "artifacts_manifest.json", first)

    assert build_run_manifest(tmp_path) == first


def test_manifest_reports_a_post_generation_deletion(tmp_path):
    for rel in REQUIRED_PUBLISHED_FILES:
        path = tmp_path / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("{}", encoding="utf-8")
    write_json_strict(tmp_path / "artifacts_part10_bot/pipeline_status.json", {"protocol_version": PROTOCOL_VERSION})
    write_json_strict(tmp_path / "artifacts_manifest.json", build_run_manifest(tmp_path))
    (tmp_path / "index.html").unlink()
    failures = verify_run_manifest(tmp_path)
    assert failures == ["published file is missing after manifest generation: index.html"]


def test_manifest_checks_published_v3_snapshot_before_first_v4_run(tmp_path):
    assert PROTOCOL_VERSION == "causal-integrity-v4"
    for rel in REQUIRED_PUBLISHED_FILES:
        path = tmp_path / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("{}", encoding="utf-8")
    write_json_strict(
        tmp_path / "artifacts_part10_bot/pipeline_status.json",
        {"protocol_version": "causal-integrity-v3"},
    )
    manifest = build_run_manifest(tmp_path)
    assert manifest["protocol_version"] == "causal-integrity-v3"
    write_json_strict(tmp_path / "artifacts_manifest.json", manifest)
    assert verify_run_manifest(tmp_path) == []


def test_manifest_directly_hashes_mutable_evidence_ledgers():
    required = set(REQUIRED_PUBLISHED_FILES)
    assert "artifacts_part2_g532/predictions/g532_final_consensus_tape.csv" in required
    assert "artifacts_part3/prediction_log.csv" in required
    assert "artifacts_part8/execution_cost_tape.csv" in required
    assert "artifacts_part10_bot/signal_log.csv" in required
    assert "artifacts_part10_bot/trade_log.csv" in required
    assert "artifacts_part10_bot/pipeline_run_date.txt" in required
    assert "artifacts_part9/backfill_run_date.txt" in required
    assert "artifacts_part9/backfill_status.json" in required


def test_status_records_must_match_date_markers(tmp_path):
    pipeline_dir = tmp_path / "artifacts_part10_bot"
    backfill_dir = tmp_path / "artifacts_part9"
    pipeline_dir.mkdir()
    backfill_dir.mkdir()
    (pipeline_dir / "pipeline_run_date.txt").write_text("2026-09-04\n", encoding="utf-8")
    (backfill_dir / "backfill_run_date.txt").write_text("2026-09-04\n", encoding="utf-8")
    common = {
        "protocol_version": PROTOCOL_VERSION,
        "result": "verified",
        "source_code_sha": "abc",
        "github_run_id": "123",
        "github_run_attempt": "1",
    }
    write_json_strict(pipeline_dir / "pipeline_status.json", {**common, "pipeline_run_date": "2026-09-04"})
    write_json_strict(backfill_dir / "backfill_status.json", {**common, "backfill_run_date": "2026-09-04"})
    assert validate_status_markers(tmp_path) == []
    write_json_strict(backfill_dir / "backfill_status.json", {**common, "backfill_run_date": "2026-09-03"})
    assert any("does not match" in failure for failure in validate_status_markers(tmp_path))


def test_current_html_has_no_pre_snapshot_performance_claims():
    html = Path("index.html").read_text(encoding="utf-8")
    assert "Committed artifact snapshot · August 25, 2026" not in html
    assert "<strong>25 / 60</strong>live evidence" not in html
    assert "<label>AUC p-value</label><strong>—</strong>" in html
    assert "<span class=\"kicker\">Operator validation</span>" in html
