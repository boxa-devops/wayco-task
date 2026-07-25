from __future__ import annotations

from datetime import date

from app.domain.sol import ClaimType, SolStatusLevel, sol_status

TODAY = date(2026, 7, 25)


def test_state_years_govern_the_deadline() -> None:
    """NY's 3-year period is not TX's 2 -- the table is the whole point."""
    ny = sol_status(date(2025, 1, 10), "NY", TODAY)
    tx = sol_status(date(2025, 1, 10), "tx", TODAY)

    assert ny.deadline == date(2028, 1, 10)
    assert tx.deadline == date(2027, 1, 10)
    assert ny.level is SolStatusLevel.OK
    assert "sol_ok" in ny.reason_codes


def test_thresholds_and_expiry() -> None:
    # 2y CA deadline lands 30 days out -> CRITICAL
    assert sol_status(date(2024, 8, 24), "CA", TODAY).level is SolStatusLevel.CRITICAL
    # ...120 days out -> WARNING
    assert sol_status(date(2024, 11, 22), "CA", TODAY).level is SolStatusLevel.WARNING
    # one day past -> EXPIRED, with the runway negative
    expired = sol_status(date(2024, 7, 24), "CA", TODAY)
    assert expired.is_expired
    assert expired.days_remaining == -1
    assert expired.reason_codes == ["sol_expired"]
    # the deadline day itself is still filable
    assert sol_status(date(2024, 7, 25), "CA", TODAY).level is SolStatusLevel.CRITICAL


def test_unknown_state_or_date_never_guesses() -> None:
    no_state = sol_status(date(2025, 1, 10), "WY", TODAY)
    assert no_state.level is SolStatusLevel.UNKNOWN
    assert no_state.deadline is None
    assert no_state.reason_codes == ["sol_state_unknown"]

    assert sol_status(None, "CA", TODAY).reason_codes == ["sol_dol_unknown"]


def test_leap_day_falls_back_to_feb_28() -> None:
    assert sol_status(date(2024, 2, 29), "CA", TODAY).deadline == date(2026, 2, 28)


def test_government_defendant_swaps_in_the_notice_period() -> None:
    """A 6-month CA notice deadline expires while the 2-year SOL looks fine."""
    status = sol_status(date(2026, 1, 5), "CA", TODAY, defendant_is_government=True)
    assert status.deadline == date(2026, 7, 4)
    assert status.is_expired
    assert "sol_govt_notice_deadline" in status.reason_codes


def test_wrongful_death_uses_its_own_period() -> None:
    dol = date(2025, 1, 10)
    assert sol_status(dol, "NY", TODAY).deadline == date(2028, 1, 10)
    assert sol_status(
        dol, "NY", TODAY, claim_type=ClaimType.WRONGFUL_DEATH
    ).deadline == date(2027, 1, 10)
