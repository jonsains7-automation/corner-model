"""Tests for fixture parsing.

No network: every test feeds `parse_fixtures` bytes directly, so these run
offline and can't be broken by the fixtures horizon rolling over.
"""

import pandas as pd
import pytest

from src.fixtures import parse_fixtures

HEADER = "Div,Date,Time,HomeTeam,AwayTeam,Referee"
ROWS = [
    "E1,09/10/2026,20:00,West Ham,QPR,J Smith",
    "E3,10/10/2026,15:00,York,Northampton,A Jones",
]


def _csv(header: str = HEADER, rows: list[str] | None = None) -> bytes:
    body = "\n".join([header] + (rows if rows is not None else ROWS)) + "\n"
    return body.encode("utf-8")


def test_parses_basic_fixtures():
    df = parse_fixtures(_csv())
    assert len(df) == 2
    assert list(df["Div"]) == ["E1", "E3"]
    assert df.loc[0, "kickoff"] == pd.Timestamp("2026-10-09 20:00")


def test_strips_utf8_bom_from_first_header():
    """The live feed ships a UTF-8 BOM on its first column header. Decoded as
    anything but utf-8-sig that turns `Div` into `\\ufeffDiv`, and every
    reference to it fails with a KeyError -- which is how this was first found.
    """
    df = parse_fixtures(b"\xef\xbb\xbf" + _csv())
    assert df.columns[0] == "Div"
    assert "Div" in df.columns


def test_dates_are_day_first():
    """10/09 must be 10 September, not 9 October -- the source is d/m/Y, and
    reading it month-first silently shifts fixtures by weeks."""
    df = parse_fixtures(_csv(rows=["E1,10/09/2026,15:00,York,Barnet,R Ref"]))
    assert df.loc[0, "kickoff"] == pd.Timestamp("2026-09-10 15:00")


def test_missing_column_fails_loudly():
    """No silent fallback: a feed that drops a column should raise, not return
    a half-built frame (claude.md -- fail loudly on unexpected data shapes)."""
    with pytest.raises(RuntimeError, match="missing expected columns"):
        parse_fixtures(_csv(header="Div,Date,HomeTeam,AwayTeam,Referee",
                            rows=["E1,09/10/2026,West Ham,QPR,J Smith"]))


def test_missing_time_defaults_rather_than_dropping_fixture():
    """A blank kick-off time is common when a match hasn't been scheduled to
    the hour yet. It should still appear, dated, not vanish."""
    df = parse_fixtures(_csv(rows=["E1,09/10/2026,,West Ham,QPR,J Smith"]))
    assert len(df) == 1
    assert df.loc[0, "kickoff"] == pd.Timestamp("2026-10-09 00:00")


def test_unparseable_date_raises():
    with pytest.raises(RuntimeError, match="unparseable fixture kickoff"):
        parse_fixtures(_csv(rows=["E1,not-a-date,15:00,West Ham,QPR,J Smith"]))
