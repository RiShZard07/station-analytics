import json
import subprocess
import sys
from datetime import date

import pandas as pd
import pytest

from station_analytics.alerts import build_alerts, calibration_status, load_instruments, run_alerts
from station_analytics.specs import REFERENCE_DATA_DIR
from conftest import ROOT

AS_OF = date(2026, 4, 4)


def instrument(days_until_due: int) -> pd.DataFrame:
    # Certified 100 days before as_of with an interval that lands the due date at as_of + days_until_due.
    return pd.DataFrame([{"instrument_id": "INST-X", "station": "STA-01", "serial": "S", "model": "M",
                          "last_certified": date(2025, 12, 25), "interval_days": 100 + days_until_due, "service_vendor": "v"}])


@pytest.mark.parametrize("days, status", [(-1, "overdue"), (0, "due_soon"), (30, "due_soon"), (31, "ok")])
def test_calibration_status_boundaries(days, status):
    out = calibration_status(instrument(days), AS_OF, due_within_days=30)
    assert out.loc[0, "status"] == status and out.loc[0, "days_until_due"] == days


def test_build_alerts_severity_kinds_and_actions():
    status = calibration_status(pd.concat([instrument(-5), instrument(10).assign(instrument_id="INST-Y", station="STA-08")]), AS_OF)
    drift = pd.DataFrame([
        {"station_key": "STA-01", "metric": "luminance_nits", "pattern": "drift", "change_day": 50, "magnitude_sigma": 12.0, "slope_per_day": 0.5, "flagged": True},
        {"station_key": "STA-08", "metric": "mtf_50", "pattern": "shift", "change_day": 60, "magnitude_sigma": 7.0, "slope_per_day": 0.0, "flagged": True},
        {"station_key": "STA-02", "metric": "mtf_50", "pattern": "stable", "change_day": None, "magnitude_sigma": 0.3, "slope_per_day": 0.0, "flagged": False},
    ])
    alerts = build_alerts(status, drift)
    assert [(a.severity, a.kind) for a in alerts] == [("critical", "calibration_overdue"), ("critical", "shift"),
                                                      ("warning", "drift"), ("warning", "calibration_due_soon")]
    drift_alert = next(a for a in alerts if a.kind == "drift")
    assert "overdue for calibration" in drift_alert.recommended_action and "day 50" in drift_alert.message
    assert all(a.recommended_action for a in alerts)


REGISTER_HEADER = "instrument_id,station,serial,model,last_certified,interval_days,service_vendor"


def write_register(tmp_path, *rows: str, header: str = REGISTER_HEADER):
    path = tmp_path / "instruments.csv"
    path.write_text("\n".join([header, *rows]) + "\n")
    return path


def test_load_instruments_parses_dates_and_whole_day_intervals(tmp_path):
    frame = load_instruments(write_register(tmp_path, "INST-01,STA-01,S1,M,2025-06-15,365,v", "INST-02,STA-02,S2,M,2025-04-20,180,v"))
    assert list(frame["last_certified"]) == [date(2025, 6, 15), date(2025, 4, 20)]
    assert list(frame["interval_days"]) == [365, 180] and frame["interval_days"].dtype.kind == "i"


def test_load_instruments_keeps_extra_columns(tmp_path):
    path = write_register(tmp_path, "INST-01,STA-01,S1,M,2025-06-15,365,v,moved to bench 3", header=REGISTER_HEADER + ",notes")
    assert load_instruments(path).loc[0, "notes"] == "moved to bench 3"


@pytest.mark.parametrize("rows, header, fragment", [
    (["INST-01,STA-01,S1,M,2025-06-15,v"], "instrument_id,station,serial,model,last_certified,service_vendor", "missing column(s) interval_days"),
    (["INST-01,STA-01,S1,M,2025-06-15,365,v", "INST-01,STA-02,S2,M,2025-06-15,365,v"], REGISTER_HEADER, "duplicated: INST-01"),
    (["INST-01,STA-01,S1,M,2025-06-15,365,v", "INST-02,STA-02,S2,M,2025-13-45,365,v"], REGISTER_HEADER, "row 2 (INST-02) has last_certified '2025-13-45'"),
    (["INST-01,STA-01,S1,M,,365,v"], REGISTER_HEADER, "row 1 (INST-01) has last_certified blank"),
    (["INST-01,STA-01,S1,M,2025-06-15,365.5,v"], REGISTER_HEADER, "interval_days '365.5'"),
    (["INST-01,STA-01,S1,M,2025-06-15,0,v"], REGISTER_HEADER, "interval_days '0'"),
    (["INST-01,STA-01,S1,M,2025-06-15,one year,v"], REGISTER_HEADER, "interval_days 'one year'"),
    (["INST-01,STA-01,S1,M,2025-06-15,,v"], REGISTER_HEADER, "interval_days blank"),
])
def test_load_instruments_rejects_broken_register(tmp_path, rows, header, fragment):
    with pytest.raises(ValueError, match=r"instruments\.csv") as info:
        load_instruments(write_register(tmp_path, *rows, header=header))
    assert fragment in str(info.value)


def test_alerts_command_reports_broken_register_without_traceback(demo_dir, tmp_path):
    register = write_register(tmp_path, "INST-01,STA-01,S1,M,2025-06-15,0,v")
    cmd = [sys.executable, "-m", "station_analytics", "alerts", "--analysis", str(demo_dir / "analysis"),
           "--instruments", str(register), "--out", str(tmp_path / "alerts.json")]
    result = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, timeout=120)
    assert result.returncode == 2 and "Traceback" not in result.stderr
    assert "row 1 (INST-01) has interval_days '0'" in result.stderr and not (tmp_path / "alerts.json").exists()


def test_reference_register_as_of_last_measurement(demo_dir):
    status = calibration_status(load_instruments(REFERENCE_DATA_DIR / "instruments.csv"), AS_OF)
    assert status["status"].value_counts().to_dict() == {"ok": 8, "overdue": 2, "due_soon": 2}
    payload = json.loads((demo_dir / "alerts.json").read_text())
    assert payload["synthetic"] is True and payload["delivery"].startswith("none")
    assert {a["kind"] for a in payload["alerts"]} >= {"drift", "shift", "calibration_overdue"}


def test_run_alerts_respects_explicit_as_of(demo_dir, tmp_path):
    payload = run_alerts(REFERENCE_DATA_DIR / "instruments.csv", demo_dir / "analysis", tmp_path / "a.json", as_of=date(2027, 1, 1))
    assert payload["instrument_status"] == {"overdue": 12} and payload["counts"]["critical"] >= 12
