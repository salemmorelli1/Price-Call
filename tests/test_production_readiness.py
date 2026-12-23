"""Regressions for the real September 30 close and ALFRED failures."""
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest

import point_in_time_macro as pit
import production_readiness as readiness


def releases(start):
    return pd.DataFrame({"date": [start], "realtime_start": [start], "value": [2.0]})


def test_last_alfred_window_valueerror_none_is_retried_without_losing_prior_chunks(monkeypatch):
    calls = []

    class Fred:
        def get_series_all_releases(self, series_id, realtime_start, realtime_end):
            calls.append((realtime_start, realtime_end))
            if realtime_start == "2024-09-09" and calls.count(calls[-1]) == 1:
                raise ValueError(None)  # Exact fredapi failure observed in run #370.
            return releases(realtime_start)

    monkeypatch.setattr(pit.time, "sleep", lambda _: None)
    frame = pit.get_series_releases_chunked(Fred(), "T10Y2Y", "2020-09-09", "2026-09-30")
    assert len(calls) == 3
    assert frame["value"].tolist() == [2.0, 2.0]
    assert frame.attrs["chunk_diagnostics"][-1]["attempts"] == 2
    assert frame.attrs["chunk_diagnostics"][-1]["status"] == "ok"


@pytest.mark.parametrize("error,retryable,attempts", [
    (TimeoutError("provider timeout"), True, 3),
    (ValueError(None), True, 3),
    (ValueError("api_key is not registered"), False, 1),
])
def test_request_failures_have_bounded_attempts_and_correct_classification(monkeypatch, error, retryable, attempts):
    calls = []

    class Fred:
        def get_series_all_releases(self, *args, **kwargs):
            calls.append(kwargs)
            raise error

    monkeypatch.setattr(pit.time, "sleep", lambda _: None)
    with pytest.raises(pit.AlfredCoverageError) as failure:
        pit.get_series_releases_chunked(Fred(), "T10Y2Y", "2024-09-09", "2026-09-30")
    assert len(calls) == attempts
    assert failure.value.retryable is retryable
    assert failure.value.diagnostics[0]["attempts"] == attempts
    assert failure.value.diagnostics[0]["status"] == "coverage_error"


def test_schema_failure_is_fatal_without_retry(monkeypatch):
    calls = []

    class Fred:
        def get_series_all_releases(self, *args, **kwargs):
            calls.append(kwargs)
            return pd.DataFrame({"date": ["2026-09-30"], "value": [3.0]})

    with pytest.raises(pit.AlfredCoverageError) as failure:
        pit.get_series_releases_chunked(Fred(), "T10Y2Y", "2024-09-09", "2026-09-30")
    assert len(calls) == 1
    assert failure.value.retryable is False


@pytest.mark.parametrize("hole_day,pending", [("2026-09-30", True), ("2026-09-29", False)])
def test_current_core_close_delay_is_pending_but_historical_hole_is_fatal(monkeypatch, hole_day, pending):
    import part0_data_infrastructure as part0

    sessions = pd.DatetimeIndex(["2026-09-28", "2026-09-29", "2026-09-30"], name="Date")
    columns = pd.MultiIndex.from_product([["VOO", "IEF"], ["Close", "Volume"]])
    bulk = pd.DataFrame([[100, 10, 90, 9], [101, 10, 91, 9], [102, 10, 92, 9]],
                        index=sessions, columns=columns, dtype=float)
    bulk.loc[hole_day, ("VOO", "Close")] = float("nan")
    monkeypatch.setattr(part0, "_business_day_calendar", lambda *args: sessions)
    monkeypatch.setattr(part0, "latest_completed_xnys_session", lambda: sessions[-1])
    monkeypatch.setattr(part0.yf, "download", lambda *args, **kwargs: bulk.copy())
    monkeypatch.setattr(part0.time, "sleep", lambda _: None)
    monkeypatch.setattr(part0, "_recover_verified_historical_core_closes", lambda *args: None)
    monkeypatch.setattr(part0, "_recover_verified_adjacent_backfilled_core_closes", lambda *args: None)
    cfg = part0.Part0Config(start="2026-09-28", end="2026-09-30",
                           equity_tickers=("VOO", "IEF"), vix_tickers=(), min_history_years=0.0)
    with pytest.raises(RuntimeError) as failure:
        part0.download_market_data(cfg)
    assert isinstance(failure.value, readiness.DataPendingError) is pending


@pytest.mark.parametrize("module", [pit, pytest.param("part0", id="part0")])
def test_pending_entrypoints_return_75_and_write_only_attempt_diagnostics(monkeypatch, tmp_path, module):
    if module == "part0":
        import part0_data_infrastructure as module
        operation = "download_market_data"
    else:
        operation = "rebuild_point_in_time_macro"
    sentinel = tmp_path / "artifacts_part10_bot/pipeline_run_date.txt"
    sentinel.parent.mkdir()
    sentinel.write_text("2026-09-29\n")
    monkeypatch.setenv("PRICECALL_ROOT", str(tmp_path))
    monkeypatch.delenv("PRICECALL_INPUT_STATUS_PATH", raising=False)

    def pending(*args):
        raise readiness.DataPendingError("provider still unavailable", stage="TEST", diagnostics={"attempts": 3})

    monkeypatch.setattr(module, operation, pending)
    assert module.main() == 75
    payload = json.loads((tmp_path / "artifacts_diagnostics/production_input_status.json").read_text())
    assert payload["status"] == "DATA_PENDING"
    assert sentinel.read_text() == "2026-09-29\n"


@pytest.mark.parametrize("pending_label", ["PART0", "PIT_MACRO"])
def test_runner_stops_before_training_after_pending_inputs(monkeypatch, pending_label):
    import run_tuesday_prediction as runner

    calls = []

    def run(cmd, *args, **kwargs):
        calls.append(Path(cmd[-1]).name)
        return 75 if calls[-1] == runner.CANONICAL_FILES[pending_label] else 0

    monkeypatch.setattr(runner, "run_subprocess", run)
    assert runner.run_direct_pipeline(Path.cwd()) == 75
    assert runner.CANONICAL_FILES["PART6"] not in calls
    assert runner.CANONICAL_FILES["PART3"] not in calls


def recovery_publication(tmp_path, monkeypatch, *, complete=False, eligible=0):
    from artifact_integrity import PROTOCOL_VERSION, write_json_strict

    day = "2026-09-30"
    write_json_strict(tmp_path / "artifacts_part0/part0_meta.json", {
        "market_data_asof": day, "historical_point_in_time_complete": complete,
    })
    write_json_strict(tmp_path / "artifacts_part1/part1_meta.json", {
        "expected_completed_market_session": day,
    })
    write_json_strict(tmp_path / "artifacts_part10_bot/pipeline_status.json", {
        "pipeline_run_date": day, "expected_completed_market_session": day, "market_data_asof": day,
        "result": "verified", "protocol_version": PROTOCOL_VERSION,
        "source_code_sha": "a" * 40, "github_run_id": "99887766554433221", "github_run_attempt": "2",
    })
    (tmp_path / "artifacts_part10_bot/pipeline_run_date.txt").write_text(day)
    path = tmp_path / "artifacts_part3/prediction_log.csv"
    path.parent.mkdir()
    pd.DataFrame([{
        "decision_date": "2026-09-30", "target_date": "2026-10-01",
        "model_protocol_version": PROTOCOL_VERSION, "evidence_eligible": eligible,
        "model_code_sha": "a" * 40, "pipeline_run_id": "99887766554433221.0", "pipeline_run_attempt": "2.0",
        "forecast_issued_at_utc": "2026-09-30T23:00:00Z",
    }]).to_csv(path, index=False)
    monkeypatch.setattr(readiness, "verify_run_manifest", lambda root: [])


@pytest.mark.parametrize("complete,eligible,now,retry", [
    (False, 0, "2026-10-01T03:00:00Z", True),
    (False, 0, "2026-10-01T20:00:00Z", False),
    (False, 1, "2026-10-01T03:00:00Z", False),
    (True, 0, "2026-10-01T03:00:00Z", False),  # Statistical rejection is not retraining permission.
])
def test_recovery_never_rewrites_eligible_or_closed_target_forecasts(tmp_path, monkeypatch, complete, eligible, now, retry):
    recovery_publication(tmp_path, monkeypatch, complete=complete, eligible=eligible)
    ledger = tmp_path / "artifacts_part3/prediction_log.csv"
    before = ledger.read_bytes()
    assert readiness.retry_incomplete_macro_session(tmp_path, "2026-09-30", now=now) is retry
    assert ledger.read_bytes() == before


def test_recovery_requires_verified_publication(tmp_path, monkeypatch):
    recovery_publication(tmp_path, monkeypatch)
    monkeypatch.setattr(readiness, "verify_run_manifest", lambda root: ["ledger hash differs"])
    with pytest.raises(RuntimeError, match="unverified publication"):
        readiness.retry_incomplete_macro_session(tmp_path, "2026-09-30", now="2026-10-01T03:00:00Z")


@pytest.mark.parametrize("damage", [
    "missing_row", "duplicate_row", "wrong_target", "wrong_run", "wrong_attempt",
    "wrong_code", "wrong_input_date", "unverified_status", "unknown_eligibility",
    "missing_issuance", "before_settlement", "late_issuance",
])
def test_gate_rejects_inconsistent_published_decision(tmp_path, monkeypatch, damage):
    # These cases simulate internally inconsistent files even after hashing.
    recovery_publication(tmp_path, monkeypatch, complete=(damage != "unknown_eligibility"))
    ledger = tmp_path / "artifacts_part3/prediction_log.csv"
    rows = pd.read_csv(ledger, dtype=str)
    fields = {
        "wrong_target": ("target_date", "2026-10-02"),
        "wrong_run": ("pipeline_run_id", "99887766554433220.0"),
        "wrong_attempt": ("pipeline_run_attempt", "1"),
        "wrong_code": ("model_code_sha", "b" * 40),
        "unknown_eligibility": ("evidence_eligible", ""),
        "missing_issuance": ("forecast_issued_at_utc", ""),
        "before_settlement": ("forecast_issued_at_utc", "2026-09-30T20:10:00Z"),
        "late_issuance": ("forecast_issued_at_utc", "2026-10-01T20:00:00Z"),
    }
    if damage in fields:
        column, value = fields[damage]
        rows.loc[0, column] = value
    elif damage == "missing_row":
        rows = rows.iloc[:0]
    elif damage == "duplicate_row":
        rows = pd.concat([rows, rows], ignore_index=True)
    elif damage == "wrong_input_date":
        (tmp_path / "artifacts_part1/part1_meta.json").write_text(
            '{"expected_completed_market_session":"2026-09-29"}'
        )
    elif damage == "unverified_status":
        path = tmp_path / "artifacts_part10_bot/pipeline_status.json"
        path.write_text(json.dumps({**json.loads(path.read_text()), "result": "pending"}))
    rows.to_csv(ledger, index=False)
    with pytest.raises((ValueError, RuntimeError), match="decision|target|differs|verified|ineligible|issuance"):
        readiness.production_session_gate(tmp_path, now="2026-10-01T03:00:00Z")


def test_gates_and_summary_on_committed_publication(tmp_path, monkeypatch):
    from artifact_integrity import REQUIRED_PUBLISHED_FILES, build_run_manifest, write_json_strict
    from market_calendar import _calendar, next_xnys_session

    workflow = Path(".github/workflows/tuesday-pipeline.yml").read_text()
    block = workflow.split('        id: gate\n', 1)[1].split("python - <<'PYEOF'\n", 1)[1]
    source = "\n".join(line[10:] for line in block.split("          PYEOF", 1)[0].splitlines())
    for rel in (*REQUIRED_PUBLISHED_FILES, "artifacts_manifest.json"):
        target = tmp_path / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(rel, target)
    # The live fixture can later contain a genuine incomplete-macro publication.
    # Exercise the completed branch deterministically on this private copy.
    meta_path = tmp_path / "artifacts_part0/part0_meta.json"
    meta = json.loads(meta_path.read_text())
    if meta.get("historical_point_in_time_complete") is False:
        write_json_strict(meta_path, {**meta, "historical_point_in_time_complete": True})
        write_json_strict(tmp_path / "artifacts_manifest.json", build_run_manifest(tmp_path))
    status = json.loads((tmp_path / "artifacts_part10_bot/pipeline_status.json").read_text())
    day = status["pipeline_run_date"]
    clock = pd.Timestamp(status["completed_at_utc"])
    next_clock = _calendar().session_close(next_xnys_session(day)) + pd.Timedelta(hours=1)
    assert readiness.production_session_gate(tmp_path, now=next_clock)[2] == "RUN"
    select = readiness.production_session_gate
    assert select(tmp_path, now=clock) == (day, day, "ALREADY_COMPLETE")
    monkeypatch.setattr(readiness, "production_session_gate", lambda root: select(root, now=clock))
    monkeypatch.chdir(tmp_path)
    for key in ("GITHUB_OUTPUT", "GITHUB_ENV", "GITHUB_STEP_SUMMARY"):
        monkeypatch.setenv(key, str(tmp_path / key))
    monkeypatch.setenv("GITHUB_SERVER_URL", "https://github.com")
    monkeypatch.setenv("GITHUB_REPOSITORY", "example/price-call")
    exec(compile(source, "<workflow session gate>", "exec"), {})
    url = f"https://github.com/example/price-call/actions/runs/{status['github_run_id']}/attempts/{status['github_run_attempt']}"
    assert url in (tmp_path / "GITHUB_STEP_SUMMARY").read_text()
    assert "run=false" in (tmp_path / "GITHUB_OUTPUT").read_text()
    assert not (tmp_path / "GITHUB_ENV").exists()

    marker = tmp_path / "artifacts_part10_bot/pipeline_run_date.txt"
    original = marker.read_bytes()
    marker.unlink()
    with pytest.raises(RuntimeError, match="missing"):
        select(tmp_path, now=clock)
    marker.write_text(_calendar().previous_session(pd.Timestamp(day)).date().isoformat())
    with pytest.raises(RuntimeError, match="manifest"):
        select(tmp_path, now=clock)
    marker.write_bytes(original)
    (tmp_path / "artifacts_part3/prediction_log.csv").unlink()
    with pytest.raises(RuntimeError, match="prediction_log"):
        select(tmp_path, now=clock)


@pytest.mark.parametrize("result,expected_exit,output", [(75, 0, "ready=false"), (1, 1, ""), (0, 0, "ready=true")])
def test_actual_production_shell_handles_pending_and_failure_distinctly(tmp_path, result, expected_exit, output):
    bash = shutil.which("bash")
    if not bash:
        pytest.skip("Git Bash or bash is required to execute the workflow shell")
    workflow = Path(".github/workflows/tuesday-pipeline.yml").read_text()
    step = workflow.split("      - name: Run pipeline\n", 1)[1].split("\n      - name:", 1)[0]
    script = "\n".join(line[10:] for line in step.split("        run: |\n", 1)[1].splitlines())
    (tmp_path / "run_tuesday_prediction.py").write_text(f"raise SystemExit({result})\n")
    status = tmp_path / "status.json"
    status.write_text(json.dumps({"stage": "PIT_MACRO", "reason": "incomplete retrieval"}))
    env = dict(os.environ, GITHUB_OUTPUT=(tmp_path / "output.txt").as_posix(),
               GITHUB_STEP_SUMMARY=(tmp_path / "summary.md").as_posix(),
               PRICECALL_INPUT_STATUS_PATH=status.as_posix())
    # Use the tested interpreter even when the caller's PATH lacks its venv.
    script = script.replace("python ", f'"{Path(sys.executable).as_posix()}" ')
    run = subprocess.run([bash, "-c", script], cwd=tmp_path, env=env, capture_output=True, text=True)
    assert run.returncode == expected_exit, run.stderr
    if output:
        assert output in (tmp_path / "output.txt").read_text()
    if result == 75:
        assert "DATA_PENDING" in (tmp_path / "summary.md").read_text()


def test_all_post_pipeline_mutations_require_ready_inputs():
    workflow = Path(".github/workflows/tuesday-pipeline.yml").read_text()
    for step in (
        "Reconcile prospective outcomes from verified Part 0 closes",
        "Evaluate fixed prospective paper cohort", "Record successful production session",
        "Synchronize dashboard", "Record provenance and validate strict JSON",
        "Commit and push artifacts", "Deploy the committed dashboard",
    ):
        condition = workflow.split(f"      - name: {step}\n", 1)[1].splitlines()[0]
        assert "steps.pipeline.outputs.ready == 'true'" in condition


@pytest.mark.parametrize("clock,session,status", [
    ("2026-12-03T20:59:59Z", "2026-12-02", "RUN"),
    ("2026-12-03T21:00:00Z", "2026-12-02", "AWAITING_SETTLEMENT"),
    ("2026-12-03T21:12:28Z", "2026-12-02", "AWAITING_SETTLEMENT"),  # failed run
    ("2026-12-03T21:19:59Z", "2026-12-02", "AWAITING_SETTLEMENT"),
    ("2026-12-03T21:20:00Z", "2026-12-03", "RUN"),
    ("2026-11-27T18:05:00Z", "2026-11-25", "AWAITING_SETTLEMENT"),  # early close
    ("2026-11-27T18:20:00Z", "2026-11-27", "RUN"),
    ("2026-12-05T17:00:00Z", "2026-12-04", "RUN"),  # Friday's target is Monday
])
def test_delayed_production_trigger_uses_actual_target_close(tmp_path, clock, session, status):
    assert readiness.production_session_gate(tmp_path, now=clock) == (session, "", status)
    assert not list(tmp_path.iterdir())


def test_completed_session_retry_requires_verified_incomplete_macro(tmp_path, monkeypatch):
    marker = tmp_path / "artifacts_part10_bot/pipeline_run_date.txt"
    marker.parent.mkdir()
    marker.write_text("2026-12-04")
    clock = pd.Timestamp("2026-12-05T17:00:00Z")
    for retry, expected in ((False, "ALREADY_COMPLETE"), (True, "RETRY_INCOMPLETE_MACRO")):
        def recover(root, day, *, now):
            assert root == tmp_path and day == "2026-12-04" and now == clock
            return retry
        monkeypatch.setattr(readiness, "retry_incomplete_macro_session", recover)
        assert readiness.production_session_gate(tmp_path, now=clock)[2] == expected
    assert marker.read_text() == "2026-12-04"


def test_completion_marker_cannot_advance_past_computed_inputs(tmp_path):
    for part, key in (("part0", "market_data_asof"), ("part1", "expected_completed_market_session")):
        path = tmp_path / f"artifacts_{part}/{part}_meta.json"
        path.parent.mkdir()
        path.write_text(json.dumps({key: "2026-12-02"}))
    assert readiness.verified_production_session(tmp_path, "2026-12-02") == "2026-12-02"
    with pytest.raises(ValueError, match="differs"):
        readiness.verified_production_session(tmp_path, "2026-12-03")


@pytest.mark.parametrize("clock,flag,status", [
    ("2026-12-03T21:12:28Z", "false", "AWAITING_SETTLEMENT"),
    ("2026-12-03T21:20:00Z", "true", "RUN"),
])
def test_workflow_exports_only_an_issuable_selected_session(tmp_path, monkeypatch, clock, flag, status):
    workflow = Path(".github/workflows/tuesday-pipeline.yml").read_text()
    block = workflow.split('        id: gate\n', 1)[1].split("python - <<'PYEOF'\n", 1)[1]
    source = "\n".join(line[10:] for line in block.split("          PYEOF", 1)[0].splitlines())
    select = readiness.production_session_gate
    monkeypatch.setattr(readiness, "production_session_gate", lambda root: select(root, now=clock))
    monkeypatch.chdir(tmp_path)
    for key in ("GITHUB_OUTPUT", "GITHUB_ENV", "GITHUB_STEP_SUMMARY"):
        monkeypatch.setenv(key, str(tmp_path / key))
    exec(compile(source, "<workflow session gate>", "exec"), {})
    assert (tmp_path / "GITHUB_OUTPUT").read_text().splitlines() == [f"run={flag}", f"status={status}"]
    if flag == "true":
        assert (tmp_path / "GITHUB_ENV").read_text().splitlines() == ["PRICECALL_RUN_DATE_ET=2026-12-03"]
    else:
        assert not (tmp_path / "GITHUB_ENV").exists()
        assert "No forecast issued" in (tmp_path / "GITHUB_STEP_SUMMARY").read_text()
