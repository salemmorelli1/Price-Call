"""Input availability is separate from statistical approval and completion."""
from __future__ import annotations

import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from artifact_integrity import (
    PROTOCOL_VERSION,
    current_evidence_mask,
    read_json_strict,
    validate_status_markers,
    verify_run_manifest,
    write_json_strict,
)
from market_calendar import (
    DEFAULT_SETTLEMENT_DELAY_MINUTES,
    _calendar,
    latest_completed_xnys_session,
    next_xnys_session,
)


DATA_PENDING_EXIT_CODE = 75


class DataPendingError(RuntimeError):
    """A required provider input is temporarily unavailable after retries."""

    def __init__(self, message: str, *, stage: str, diagnostics: dict[str, Any]) -> None:
        super().__init__(message)
        self.stage = stage
        self.diagnostics = diagnostics


def record_data_pending(error: DataPendingError, root: Path) -> int:
    """Write attempt diagnostics only; leave published ledgers/markers alone."""
    path = Path(os.environ.get(
        "PRICECALL_INPUT_STATUS_PATH",
        str(root / "artifacts_diagnostics/production_input_status.json"),
    ))
    write_json_strict(path, {
        "status": "DATA_PENDING",
        "stage": error.stage,
        "reason": str(error),
        "recorded_at_utc": datetime.now(timezone.utc).isoformat(),
        "source_code_sha": os.environ.get("PRICECALL_CODE_SHA") or os.environ.get("GITHUB_SHA"),
        "github_run_id": os.environ.get("GITHUB_RUN_ID"),
        "github_run_attempt": os.environ.get("GITHUB_RUN_ATTEMPT"),
        "diagnostics": error.diagnostics,
    })
    print(f"[{error.stage}] DATA_PENDING: {error}")
    print("No forecast or production completion marker may be published for this attempt.")
    return DATA_PENDING_EXIT_CODE


def verify_published_bundle(root: Path) -> None:
    """Require the published checksums and both pairs of completion records to agree."""
    failures = verify_run_manifest(root)
    if not failures:
        failures = validate_status_markers(root)
    if failures:
        raise RuntimeError("Cannot use an unverified publication: " + "; ".join(failures))


def _verified_published_decision(root: Path, session_date: str) -> pd.DataFrame:
    """Match the committed status and model inputs to the actual ledger row."""
    verify_published_bundle(root)
    verified_production_session(root, session_date)
    status = read_json_strict(root / "artifacts_part10_bot/pipeline_status.json")
    if any(status.get(key) != session_date for key in (
        "pipeline_run_date", "market_data_asof", "expected_completed_market_session",
    )):
        raise RuntimeError("Published pipeline status disagrees with the completed session")

    # Read identifiers as text. Earlier CSV round trips serialized GitHub IDs
    # with a trailing .0; binary floating-point can lose digits in longer IDs.
    frame = pd.read_csv(root / "artifacts_part3/prediction_log.csv", dtype=str)
    required = {
        "decision_date", "target_date", "model_protocol_version", "evidence_eligible",
        "model_code_sha", "pipeline_run_id", "pipeline_run_attempt",
    }
    if missing := required.difference(frame.columns):
        raise RuntimeError(f"Published prediction ledger lacks {sorted(missing)}")
    dates = pd.to_datetime(frame["decision_date"], errors="raise", format="mixed").dt.normalize()
    day = pd.Timestamp(session_date)
    protocol = status["protocol_version"]
    rows = frame.loc[dates.eq(day) & frame["model_protocol_version"].eq(protocol)]
    if dates.max() != day or len(rows) != 1:
        raise RuntimeError("Completion requires exactly one matching latest decision in the prediction ledger")
    row = rows.iloc[0]
    for column, key in (("pipeline_run_id", "github_run_id"), ("pipeline_run_attempt", "github_run_attempt")):
        if str(row[column]).removesuffix(".0") != str(status[key]):
            raise RuntimeError(f"Published forecast {column} differs from pipeline status")
    if row["model_code_sha"] != status["source_code_sha"]:
        raise RuntimeError("Published forecast model_code_sha differs from pipeline status")
    target = next_xnys_session(session_date)
    if pd.Timestamp(row["target_date"]).normalize() != target:
        raise RuntimeError("Published forecast target differs from the frozen H=1 definition")
    if protocol == PROTOCOL_VERSION:
        issued = pd.Timestamp(row.get("forecast_issued_at_utc"))
        if pd.isna(issued) or issued.tzinfo is None:
            raise RuntimeError("Published forecast lacks a timezone-aware issuance time")
        calendar = _calendar()
        settled = calendar.session_close(day) + pd.Timedelta(minutes=DEFAULT_SETTLEMENT_DELAY_MINUTES)
        if not settled <= issued < calendar.session_close(target):
            raise RuntimeError("Published forecast issuance falls outside its decision-to-target window")
    return rows


def retry_incomplete_macro_session(
    root: Path, session_date: str, *, now: object | None = None,
) -> bool:
    """Verify the published forecast before deciding whether recovery is allowed."""
    rows = _verified_published_decision(root, session_date)
    meta = read_json_strict(root / "artifacts_part0/part0_meta.json")
    if (meta.get("historical_point_in_time_complete") is not False
            or rows.iloc[0]["model_protocol_version"] != PROTOCOL_VERSION
            or current_evidence_mask(rows).any()):
        return False
    if pd.to_numeric(rows.iloc[0]["evidence_eligible"], errors="coerce") != 0:
        raise RuntimeError("Macro recovery requires an explicitly ineligible forecast")
    issued = pd.Timestamp.now(tz="UTC") if now is None else pd.Timestamp(now)
    if issued.tzinfo is None:
        raise ValueError("Recovery time must be timezone-aware")
    return bool(issued.tz_convert("UTC") < _calendar().session_close(next_xnys_session(session_date)))


def production_session_gate(root: Path, *, now=None) -> tuple[str, str, str]:
    """Select an issuable session using one instant for close and settlement."""
    instant = pd.Timestamp.now(tz="UTC") if now is None else pd.Timestamp(now)
    if instant.tzinfo is None:
        raise ValueError("The production gate requires a timezone-aware clock")
    session = latest_completed_xnys_session(instant)
    day = session.date().isoformat()
    marker = root / "artifacts_part10_bot/pipeline_run_date.txt"
    completed = marker.read_text(encoding="utf-8").strip() if marker.exists() else ""
    if completed and (pd.Timestamp(completed).date().isoformat() != completed or completed > day):
        raise ValueError(f"Invalid or future production completion marker: {completed!r}")

    # Between close and close+20m the old decision's target is already over,
    # but today's session cannot supply settled inputs yet. Never train it.
    if instant >= _calendar().session_close(next_xnys_session(session)):
        return day, completed, "AWAITING_SETTLEMENT"
    if completed != day:
        # A lost or stale marker in an existing checkout must not authorize a
        # second issuance. A genuinely empty checkout has no prior publication.
        if any(path.exists() for path in (
            marker, root / "artifacts_manifest.json", root / "artifacts_part10_bot/pipeline_status.json",
            root / "artifacts_part3/prediction_log.csv",
        )):
            verify_published_bundle(root)
        return day, completed, "RUN"
    retry = retry_incomplete_macro_session(root, day, now=instant)
    return day, completed, "RETRY_INCOMPLETE_MACRO" if retry else "ALREADY_COMPLETE"


def verified_production_session(root: Path, selected: str) -> str:
    """A writer must mark the session it processed, even across a clock boundary."""
    p0 = read_json_strict(root / "artifacts_part0/part0_meta.json")
    p1 = read_json_strict(root / "artifacts_part1/part1_meta.json")
    if not selected or not (selected == p0.get("market_data_asof")
                            == p1.get("expected_completed_market_session")):
        raise ValueError("Selected production session differs from verified market/model inputs")
    return selected
