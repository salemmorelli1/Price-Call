"""Provider-lag and immutable-outcome regressions for prospective paper rows."""

import json
import sys
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pandas as pd
import pytest

from artifact_integrity import PROTOCOL_VERSION
from backfill_realized import (
    _part0_close_history,
    _verify_eligible_prices,
    pending_eligible_targets,
)


def _issued_row(**changes):
    row = {
        "decision_date": "2026-09-25",
        "target_date": "2026-09-28",
        "h_reb": 1,
        "px_voo_t": 710.79,
        "px_ief_t": 90.0,
        "px_voo_realized": np.nan,
        "px_ief_realized": np.nan,
        "realized_target_date": "",
        "model_protocol_version": PROTOCOL_VERSION,
        "evidence_eligible": 1,
    }
    return {**row, **changes}


def test_due_paper_outcome_remains_pending_even_when_backfill_marker_is_current():
    frame = pd.DataFrame([_issued_row()])
    end = pd.Timestamp("2026-09-28")
    assert pending_eligible_targets(frame, end) == [end]
    assert pending_eligible_targets(frame, pd.Timestamp("2026-09-25")) == []
    frame.loc[0, ["px_voo_realized", "px_ief_realized"]] = [703.61, 89.53]
    assert pending_eligible_targets(frame, end) == [end]  # Price pair lacks frozen anchors.
    frame.loc[0, ["px_voo_outcome_anchor", "px_ief_outcome_anchor"]] = [708.96698, 90.0]
    assert pending_eligible_targets(frame, end) == []
    frame.loc[0, "px_ief_realized"] = np.nan
    with pytest.raises(ValueError, match="partially realized"):
        pending_eligible_targets(frame, end)


def test_backfill_defers_without_writing_when_current_target_pair_is_absent(tmp_path, monkeypatch):
    import backfill_realized as backfill

    ledger = tmp_path / "artifacts_part3" / "prediction_log.csv"
    ledger.parent.mkdir()
    pd.DataFrame([_issued_row()]).to_csv(ledger, index=False)
    before = ledger.read_bytes()
    old_close = pd.DataFrame(
        {"VOO": [710.79], "IEF": [90.0]},
        index=pd.to_datetime(["2026-09-25"]),
    )
    monkeypatch.setattr(backfill, "PROJECT_DIR", tmp_path)
    monkeypatch.setattr(backfill, "PREDLOG_PATH", ledger)
    monkeypatch.setattr(backfill, "latest_completed_xnys_session", lambda: pd.Timestamp("2026-09-28"))
    monkeypatch.setattr(backfill, "_download_close_history", lambda start, end: old_close)

    assert backfill.main() == 75
    assert ledger.read_bytes() == before
    assert not (tmp_path / "artifacts_part9" / "backfill_run_date.txt").exists()
    # A successful status may never claim a date whose close pair is absent,
    # even when no current eligible paper target is due that day.
    pd.DataFrame([_issued_row(evidence_eligible=0)]).to_csv(ledger, index=False)
    before = ledger.read_bytes()
    assert backfill.main() == 75
    assert ledger.read_bytes() == before


@pytest.mark.parametrize("layout", ["field_first", "ticker_first", "flat"])
def test_yahoo_retries_for_exact_pair_in_one_download(monkeypatch, layout):
    import backfill_realized as backfill

    start, end, future = pd.to_datetime(["2026-12-21", "2026-12-22", "2026-12-23"])
    first = pd.DataFrame({"VOO": [100., 110., 120.], "IEF": [50., np.nan, 52.]},
                         index=[start, end, future])
    second = pd.DataFrame({"VOO": [99., 109., 119.], "IEF": [49., 51., 52.]},
                          index=[start, end, future])
    for frame in (first, second):
        if layout == "field_first":
            frame.columns = pd.MultiIndex.from_product([["Close"], frame.columns])
        elif layout == "ticker_first":
            frame.columns = pd.MultiIndex.from_product([frame.columns, ["Close"]])
    download = Mock(side_effect=[first, second])
    monkeypatch.setattr(backfill.yf, "download", download)
    monkeypatch.setattr(backfill.yf, "set_tz_cache_location", lambda path: None)
    monkeypatch.setattr("time.sleep", lambda seconds: None)
    actual = backfill._download_close_history(start, end)
    assert list(actual.index) == [start, end]
    assert actual.to_dict("list") == {"VOO": [99., 109.], "IEF": [49., 51.]}
    assert download.call_count == 2
    assert all(call.kwargs["end"] == future.date().isoformat() for call in download.call_args_list)


def test_yahoo_retry_exhaustion_preserves_pending_or_download_failure(tmp_path, monkeypatch):
    import backfill_realized as backfill

    start, end = pd.to_datetime(["2026-09-25", "2026-09-28"])
    ledger = tmp_path / "artifacts_part3/prediction_log.csv"
    ledger.parent.mkdir()
    pd.DataFrame([_issued_row()]).to_csv(ledger, index=False)
    before = ledger.read_bytes()
    monkeypatch.setattr(backfill, "PROJECT_DIR", tmp_path)
    monkeypatch.setattr(backfill, "PREDLOG_PATH", ledger)
    monkeypatch.setattr(backfill, "latest_completed_xnys_session", lambda: end)
    monkeypatch.setattr(backfill.yf, "set_tz_cache_location", lambda path: None)
    monkeypatch.setattr("time.sleep", lambda seconds: None)
    # Neither response has a valid pair for the target, even taken together.
    a = pd.DataFrame({"VOO": [100., 110.], "IEF": [50., np.nan]}, index=[start, end])
    b = pd.DataFrame({"VOO": [99., np.inf], "IEF": [49., 51.]}, index=[start, end])
    download = Mock(side_effect=[a, b, TimeoutError("timed out")])
    monkeypatch.setattr(backfill.yf, "download", download)
    assert backfill.main() == 75
    assert download.call_count == 3
    assert ledger.read_bytes() == before
    assert not (tmp_path / "artifacts_part9/backfill_run_date.txt").exists()
    download = Mock(side_effect=TimeoutError("timed out"))
    monkeypatch.setattr(backfill.yf, "download", download)
    with pytest.raises(RuntimeError, match="after 3 attempts"):
        backfill.main()
    assert download.call_count == 3
    assert ledger.read_bytes() == before


def test_backfill_gate_download_and_marker_share_one_session_across_settlement(tmp_path, monkeypatch):
    import backfill_realized as backfill
    import market_calendar

    workflow = Path(".github/workflows/daily-backfill.yml").read_text()

    def run_python_step(name):
        step = workflow.split(f"      - name: {name}\n", 1)[1]
        body = step.split("python - <<'PYEOF'\n", 1)[1].split("          PYEOF", 1)[0]
        exec(compile("\n".join(line[10:] for line in body.splitlines()), name, "exec"), {})

    ledger = tmp_path / "artifacts_part3/prediction_log.csv"
    ledger.parent.mkdir()
    pd.DataFrame([_issued_row(evidence_eligible=0)]).to_csv(ledger, index=False)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("GITHUB_OUTPUT", str(tmp_path / "output"))
    monkeypatch.setenv("GITHUB_ENV", str(tmp_path / "env"))
    selected = pd.Timestamp("2026-12-21")
    later = pd.Timestamp("2026-12-22")
    monkeypatch.setattr(market_calendar, "latest_completed_xnys_session", lambda: selected)
    run_python_step("Check for an unprocessed completed XNYS session")
    assert (tmp_path / "output").read_text().splitlines() == ["run=true", "status=RUN"]
    key, day = (tmp_path / "env").read_text().strip().split("=")
    assert (key, day) == ("PRICECALL_RUN_DATE_ET", "2026-12-21")
    monkeypatch.setenv(key, day)
    monkeypatch.setattr(market_calendar, "latest_completed_xnys_session", lambda: later)
    monkeypatch.setattr(backfill, "latest_completed_xnys_session", lambda: later)
    monkeypatch.setattr(backfill, "PROJECT_DIR", tmp_path)
    monkeypatch.setattr(backfill, "PREDLOG_PATH", ledger)
    summary = tmp_path / "artifacts_part3_v1/part3_summary.json"
    summary.parent.mkdir()
    summary.write_text('{"live_realized_dates": 0}', encoding="utf-8")
    (tmp_path / "part9_live_attribution.py").write_text(
        "class Part9Config: pass\ndef generate_live_report(config): return {'n_live_realized': 0}\n",
        encoding="utf-8",
    )
    monkeypatch.setitem(sys.modules, "part9_live_attribution", sys.modules.get("part9_live_attribution"))
    closed = pd.DataFrame({"VOO": [100.], "IEF": [50.]}, index=[selected])
    download = Mock(return_value=closed)
    monkeypatch.setattr(backfill, "_download_close_history", download)
    assert 'python backfill_realized.py --session "$PRICECALL_RUN_DATE_ET"' in workflow
    assert backfill.main(session=day) == 0
    assert download.call_args.args[1] == selected
    run_python_step("Record successful backfill date")
    assert (tmp_path / "artifacts_part9/backfill_run_date.txt").read_text().strip() == day
    # A same-day marker with no verified publication cannot authorize a skip.
    monkeypatch.setattr(market_calendar, "latest_completed_xnys_session", lambda: selected)
    with pytest.raises(RuntimeError, match="unverified publication"):
        run_python_step("Check for an unprocessed completed XNYS session")
    for invalid in ("2026-12-23", "2026-12-20", "2026-12-21T00:00:00"):
        with pytest.raises(ValueError, match="settled XNYS"):
            backfill.main(session=invalid)
    assert download.call_count == 1


def test_production_close_source_requires_observed_exact_pair(tmp_path, monkeypatch):
    folder = tmp_path / "artifacts_part0"
    folder.mkdir()
    days = pd.to_datetime(["2026-09-25", "2026-09-28"])
    close = pd.DataFrame({"VOO": [710.79, 703.61], "IEF": [90.0, 89.53]}, index=days)
    mask = pd.DataFrame({"VOO": [1, 1], "IEF": [1, 0]}, index=days)
    monkeypatch.setattr(pd, "read_parquet", lambda path: (
        close.copy() if path.name == "close_prices.parquet" else mask.copy()
    ))
    metadata = {
        "market_data_asof": "2026-09-28",
        "latest_completed_market_session": "2026-09-28",
        "market_values_are_raw_observations": True,
        "last_raw_observation_by_ticker": {"VOO": "2026-09-28", "IEF": "2026-09-28"},
    }
    (folder / "part0_meta.json").write_text(json.dumps(metadata), encoding="utf-8")
    with pytest.raises(RuntimeError, match="not observed"):
        _part0_close_history(tmp_path, days[-1])
    mask.loc[days[-1], "IEF"] = 1
    observed = _part0_close_history(tmp_path, days[-1])
    assert observed.loc[days[-1]].to_dict() == {"VOO": 703.61, "IEF": 89.53}


def test_eligible_realization_freezes_original_outcome_across_adjusted_history_revision():
    decision, target = pd.Timestamp("2026-09-25"), pd.Timestamp("2026-09-28")
    close = pd.DataFrame(
        {"VOO": [708.96698, 703.61], "IEF": [90.0, 89.53]},
        index=pd.DatetimeIndex([decision, target]),
    )
    row = pd.Series(_issued_row(
        px_voo_realized=703.60999, px_voo_outcome_anchor=708.96698,
        px_ief_realized=89.53,
        px_ief_outcome_anchor=90.0,
        realized_target_date="2026-09-28",
    ))
    assert _verify_eligible_prices(row, close, decision, target, (700.0, 89.0)) == (
        (703.60999, 89.53), (708.96698, 90.0),
    )
    new = pd.Series(_issued_row())
    assert _verify_eligible_prices(new, close, decision, target, (703.61, 89.53)) == (
        (703.61, 89.53), (708.96698, 90.0),
    )
    # The prior September 24 paper outcome was frozen before the history changed.
    earlier = pd.Series(_issued_row(
        decision_date="2026-09-24", target_date="2026-09-25", px_voo_t=706.98999,
        px_ief_t=89.690002,
        px_voo_realized=710.79, px_ief_realized=90.0, realized_target_date="2026-09-25",
    ))
    assert _verify_eligible_prices(
        earlier, close, pd.Timestamp("2026-09-24"), decision, (708.96698, 90.0),
        successor=pd.Series(_issued_row()),
    ) == ((710.79, 90.0), (706.98999, 89.690002))
    with pytest.raises(RuntimeError, match="corroborating next-session issuance"):
        _verify_eligible_prices(
            earlier, close, pd.Timestamp("2026-09-24"), decision, (708.96698, 90.0)
        )
    with pytest.raises(RuntimeError, match="partially recorded outcome anchor"):
        _verify_eligible_prices(
            pd.Series(_issued_row(px_voo_outcome_anchor=708.96698)), close, decision, target, (703.61, 89.53)
        )


def test_production_reconciles_due_outcome_before_publishing_cohort(tmp_path, monkeypatch):
    import backfill_realized as backfill

    ledger = tmp_path / "artifacts_part3" / "prediction_log.csv"
    ledger.parent.mkdir()
    pd.DataFrame([
        _issued_row(
            decision_date="2026-09-24", target_date="2026-09-25",
            px_voo_t=706.98999, px_ief_t=89.690002,
            px_voo_realized=710.79, px_ief_realized=90.0,
            realized_target_date="2026-09-25",
        ),
        _issued_row(px_voo_call_1d=704.0, px_ief_call_1d=89.5),
    ]).to_csv(ledger, index=False)
    summary = tmp_path / "artifacts_part3_v1" / "part3_summary.json"
    summary.parent.mkdir()
    summary.write_text('{"live_realized_dates": 0}', encoding="utf-8")
    # Part 9's full model inputs are outside this isolated integration fixture.
    (tmp_path / "part9_live_attribution.py").write_text(
        "class Part9Config:\n    pass\n"
        "def generate_live_report(config):\n"
        "    return {'n_live_realized': 2}\n",
        encoding="utf-8",
    )
    close = pd.DataFrame(
        {"VOO": [705.176758, 708.96698, 703.61], "IEF": [89.690002, 90.0, 89.53]},
        index=pd.to_datetime(["2026-09-24", "2026-09-25", "2026-09-28"]),
    )
    monkeypatch.setattr(backfill, "PROJECT_DIR", tmp_path)
    monkeypatch.setattr(backfill, "PREDLOG_PATH", ledger)
    monkeypatch.setattr(backfill, "latest_completed_xnys_session", lambda: pd.Timestamp("2026-09-29"))
    observed = Mock(return_value=close)
    monkeypatch.setattr(backfill, "_part0_close_history", observed)

    original_part9 = sys.modules.get("part9_live_attribution")
    try:
        result = backfill.main(close_source="part0", session="2026-09-28")
    finally:
        if original_part9 is None:
            sys.modules.pop("part9_live_attribution", None)
        else:
            sys.modules["part9_live_attribution"] = original_part9
    assert result == 0
    observed.assert_called_once_with(tmp_path, pd.Timestamp("2026-09-28"))
    frozen, realized = list(pd.read_csv(ledger).itertuples(index=False))
    assert frozen.px_voo_realized == 710.79
    assert frozen.px_voo_outcome_anchor == 706.98999
    assert frozen.px_ief_outcome_anchor == 89.690002
    assert realized.realized_target_date == "2026-09-28"
    assert realized.px_voo_realized == 703.61
    assert realized.px_ief_realized == 89.53
    assert realized.px_voo_outcome_anchor == 708.96698
    assert realized.px_ief_outcome_anchor == 90.0
    comparable_voo = 703.61 * (710.79 / 708.96698)
    for ticker, actual, call in (("voo", comparable_voo, 704.0), ("ief", 89.53, 89.5)):
        assert getattr(realized, f"{ticker}_err") == pytest.approx(actual - call)
        assert getattr(realized, f"{ticker}_abs_err") == pytest.approx(abs(actual - call))
        assert getattr(realized, f"{ticker}_ape") == pytest.approx(abs(actual - call) / actual)
    assert json.loads(summary.read_text())["live_realized_dates"] == 2



def test_report_scores_each_decision_on_its_own_price_scale():
    from report.reproduce_report_figures import score_prices

    frame = pd.DataFrame({
        "px_voo_t": [100.0, 80.0], "px_ief_t": [50.0, 60.0],
        "px_voo_realized": [54.0, 81.0], "px_ief_realized": [26.0, 61.0],
        "px_voo_call_1d": [107.0, 79.0], "px_ief_call_1d": [51.0, 62.0],
        "px_voo_outcome_anchor": [50.0, np.nan], "px_ief_outcome_anchor": [25.0, np.nan],
    })
    for rows in (frame, frame.iloc[::-1]):
        result, metrics = score_prices(rows)
        assert result.loc[0, "voo_comparable"] == 108.0
        assert metrics["VOO"]["mae"] == 1.5
        assert metrics["IEF"]["mae"] == 1.0
        assert metrics["direction_hit_rate"] == 0.5
        assert metrics["realized_without_outcome_anchors"] == 1
