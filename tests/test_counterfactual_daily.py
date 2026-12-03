"""`generate counterfactual_daily`: daily and monthly window means (CLIMATE-46, section 3).

Every test builds a tiny daily history under ``tmp_path`` with production's layout and
encoding. The window is 1987-1988, so it holds one leap year.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import xarray as xr
from click.testing import CliRunner

from climate_data import constants as cdc
from climate_data import generate
from climate_data.data import ClimateData, save_xarray
from climate_data.generate import counterfactual

WINDOW = "1987-1988"
YEARS = ["1987", "1988"]
LATITUDE = np.array([0.15, 0.05])
LONGITUDE = np.array([10.05, 10.15, 10.25])
SHAPE = (len(LATITUDE), len(LONGITUDE))
SCALED = {"scale_factor": 0.01, "add_offset": 0.0}
FEB_28 = 59  # day_of_year of Feb 28 in a 365-day calendar
MAR_1 = 60


def dates(year: str) -> pd.DatetimeIndex:
    return pd.date_range(f"{year}-01-01", f"{year}-12-31", freq="D")


def write_daily(root: Path, variable: str, year: str, values: np.ndarray) -> Path:
    """Write one year of a daily variable as production stores it (scaled int16)."""
    ds = xr.Dataset(
        {"value": (("date", "latitude", "longitude"), values.astype("float64"))},
        coords={"date": dates(year), "latitude": LATITUDE, "longitude": LONGITUDE},
    )
    path = ClimateData(root).daily_results_path("historical", variable, year)
    path.parent.mkdir(parents=True, exist_ok=True)
    save_xarray(ds, path, SCALED)
    return path


def by_date(year: str, value_of: dict[str, float], default: float) -> np.ndarray:
    """A year of daily values: `default` everywhere, `value_of[MM-DD]` on the named days."""
    values = np.full((len(dates(year)), *SHAPE), default)
    for i, day in enumerate(dates(year)):
        key = day.strftime("%m-%d")
        if key in value_of:
            values[i] = value_of[key]
    return values


def build(
    history: Path, out: Path, variable: str = "mean_temperature"
) -> tuple[xr.Dataset, xr.Dataset]:
    daily_path, monthly_path = counterfactual.counterfactual_daily_main(
        variable, WINDOW, history, out
    )
    return xr.open_dataset(daily_path), xr.open_dataset(monthly_path)


@pytest.fixture
def roots(tmp_path: Path) -> tuple[Path, Path]:
    history = tmp_path / "history"
    out = tmp_path / "out"
    history.mkdir()
    out.mkdir()
    return history, out


# --- the variables and the calendar --------------------------------------------------


def test_the_variables_are_the_seven_daily_histories() -> None:
    assert sorted(cdc.COUNTERFACTUAL_DAILY_VARIABLES) == [
        "max_temperature",
        "mean_temperature",
        "min_temperature",
        "relative_humidity",
        "sea_surface_temperature",
        "total_precipitation",
        "wind_speed",
    ]


def test_the_calendar_has_365_slots_and_folds_feb_29_into_feb_28() -> None:
    slot_of, months, days = counterfactual.calendar_slots()

    assert len(months) == len(days) == 365  # noqa: PLR2004
    assert slot_of[(1, 1)] == 0
    assert slot_of[(12, 31)] == 364  # noqa: PLR2004
    assert slot_of[(2, 29)] == slot_of[(2, 28)] == FEB_28 - 1
    assert slot_of[(3, 1)] == MAR_1 - 1


# --- the daily product ---------------------------------------------------------------


def test_each_slot_is_the_mean_of_that_calendar_day(roots: tuple[Path, Path]) -> None:
    history, out = roots
    write_daily(
        history,
        "mean_temperature",
        "1987",
        by_date("1987", {"03-01": 10.0, "07-04": 30.0}, 0.0),
    )
    write_daily(
        history,
        "mean_temperature",
        "1988",
        by_date("1988", {"03-01": 12.0, "07-04": 20.0}, 0.0),
    )

    daily, _ = build(history, out)

    value = daily["value"]
    assert value.dims == ("day_of_year", "latitude", "longitude")
    np.testing.assert_array_equal(daily["day_of_year"], np.arange(1, 366))
    # Mar 1 lines up by calendar day, not day of year (Mar 1 1988 is day 61).
    np.testing.assert_allclose(value.sel(day_of_year=MAR_1), 11.0)
    jul_4 = 185  # 181 days in January-June, then the 4th
    np.testing.assert_allclose(value.sel(day_of_year=jul_4), 25.0)
    np.testing.assert_allclose(value.sel(day_of_year=MAR_1 + 1), 0.0)


def test_feb_29_is_folded_into_feb_28(roots: tuple[Path, Path]) -> None:
    history, out = roots
    write_daily(
        history, "mean_temperature", "1987", by_date("1987", {"02-28": 1.0}, 0.0)
    )
    write_daily(
        history,
        "mean_temperature",
        "1988",
        by_date("1988", {"02-28": 2.0, "02-29": 6.0}, 0.0),
    )

    daily, _ = build(history, out)

    # (1 + 2 + 6) / 3 days
    np.testing.assert_allclose(daily["value"].sel(day_of_year=FEB_28), 3.0)
    assert int(daily["month"].sel(day_of_year=FEB_28)) == 2  # noqa: PLR2004
    assert int(daily["day"].sel(day_of_year=FEB_28)) == 28  # noqa: PLR2004


def test_a_daily_slot_is_nan_where_any_of_its_days_is_nan(
    roots: tuple[Path, Path],
) -> None:
    history, out = roots
    values = by_date("1988", {}, 5.0)
    values[59, 0, 1] = np.nan  # 1988-02-29
    write_daily(history, "mean_temperature", "1987", by_date("1987", {}, 5.0))
    write_daily(history, "mean_temperature", "1988", values)

    daily, _ = build(history, out)

    result = daily["value"].to_numpy()
    assert np.isnan(result[FEB_28 - 1, 0, 1])
    assert np.isnan(result).sum() == 1


# --- the monthly product -------------------------------------------------------------


def test_monthly_is_the_mean_of_each_years_calendar_month_means(
    roots: tuple[Path, Path],
) -> None:
    history, out = roots
    # February 1987: 28 days at 0 except one at 28 -> 1.0. February 1988: 29 days, one at 29 -> 1.0.
    write_daily(
        history, "mean_temperature", "1987", by_date("1987", {"02-10": 28.0}, 0.0)
    )
    write_daily(
        history,
        "mean_temperature",
        "1988",
        by_date("1988", {"02-10": 29.0, "12-01": 62.0}, 0.0),
    )

    _, monthly = build(history, out)

    value = monthly["value"]
    assert value.dims == ("month", "latitude", "longitude")
    np.testing.assert_array_equal(monthly["month"], np.arange(1, 13))
    np.testing.assert_allclose(value.sel(month=2), 1.0)
    # December 1988: 62 / 31 = 2.0; December 1987: 0. Mean 1.0.
    np.testing.assert_allclose(value.sel(month=12), 1.0)
    np.testing.assert_allclose(value.sel(month=7), 0.0)


def test_a_monthly_value_is_nan_where_any_day_of_that_month_is_nan(
    roots: tuple[Path, Path],
) -> None:
    history, out = roots
    values = by_date("1987", {}, 5.0)
    values[100, 1, 2] = np.nan  # in April
    write_daily(history, "mean_temperature", "1987", values)
    write_daily(history, "mean_temperature", "1988", by_date("1988", {}, 5.0))

    _, monthly = build(history, out)

    result = monthly["value"].to_numpy()
    assert np.isnan(result[3, 1, 2])
    assert np.isnan(result).sum() == 1


# --- encoding, attributes, paths -----------------------------------------------------


def test_a_scaled_source_keeps_its_int16_encoding(roots: tuple[Path, Path]) -> None:
    history, out = roots
    for year in YEARS:
        write_daily(history, "relative_humidity", year, by_date(year, {}, 50.0))

    daily, monthly = build(history, out, "relative_humidity")

    for ds in (daily, monthly):
        assert ds["value"].encoding["dtype"] == np.dtype("int16")
        assert ds["value"].encoding["scale_factor"] == SCALED["scale_factor"]


def test_precipitation_is_written_as_float32(roots: tuple[Path, Path]) -> None:
    history, out = roots
    write_daily(
        history, "total_precipitation", "1987", by_date("1987", {"06-01": 1.0}, 0.0)
    )
    write_daily(history, "total_precipitation", "1988", by_date("1988", {}, 0.0))

    daily, monthly = build(history, out, "total_precipitation")

    for ds in (daily, monthly):
        assert ds["value"].encoding["dtype"] == np.dtype("float32")
    june_1 = 152
    np.testing.assert_allclose(daily["value"].sel(day_of_year=june_1), np.float32(0.5))
    np.testing.assert_allclose(
        monthly["value"].sel(month=6), np.float32(1.0 / 30.0 / 2.0), rtol=1e-6
    )


def test_the_outputs_go_to_layout_a_with_their_attributes(
    roots: tuple[Path, Path],
) -> None:
    history, out = roots
    for year in YEARS:
        write_daily(history, "wind_speed", year, by_date(year, {}, 3.0))

    daily_path, monthly_path = counterfactual.counterfactual_daily_main(
        "wind_speed", WINDOW, history, out
    )

    layout = ClimateData(out, read_only=True)
    assert daily_path == layout.counterfactual_path("daily", "wind_speed", WINDOW)
    assert monthly_path == layout.counterfactual_path("monthly", "wind_speed", WINDOW)
    for path in (daily_path, monthly_path):
        attrs = xr.open_dataset(path).attrs
        assert attrs["window"] == WINDOW
        assert attrs["n_years"] == len(YEARS)
        assert attrs["source"] == str(
            ClimateData(history, read_only=True).daily_results
            / "historical"
            / "wind_speed"
        )
    assert (
        "Feb 29 folded into Feb 28" in xr.open_dataset(daily_path).attrs["description"]
    )


# --- refusals ------------------------------------------------------------------------


def test_a_missing_year_raises_before_anything_is_written(
    roots: tuple[Path, Path],
) -> None:
    history, out = roots
    write_daily(history, "mean_temperature", "1987", by_date("1987", {}, 1.0))

    with pytest.raises(FileNotFoundError, match="1988"):
        counterfactual.counterfactual_daily_main(
            "mean_temperature", WINDOW, history, out
        )
    assert not list(out.rglob("*.nc"))


def test_a_year_with_missing_days_raises(roots: tuple[Path, Path]) -> None:
    history, out = roots
    write_daily(history, "mean_temperature", "1987", by_date("1987", {}, 1.0))
    short = xr.Dataset(
        {"value": (("date", "latitude", "longitude"), np.ones((300, *SHAPE)))},
        coords={
            "date": dates("1988")[:300],
            "latitude": LATITUDE,
            "longitude": LONGITUDE,
        },
    )
    path = ClimateData(history).daily_results_path(
        "historical", "mean_temperature", "1988"
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    save_xarray(short, path, SCALED)

    with pytest.raises(ValueError, match="days"):
        counterfactual.counterfactual_daily_main(
            "mean_temperature", WINDOW, history, out
        )
    assert not list(out.rglob("*.nc"))


def test_a_year_on_another_grid_raises(roots: tuple[Path, Path]) -> None:
    history, out = roots
    write_daily(history, "mean_temperature", "1987", by_date("1987", {}, 1.0))
    shifted = xr.Dataset(
        {"value": (("date", "latitude", "longitude"), by_date("1988", {}, 1.0))},
        coords={
            "date": dates("1988"),
            "latitude": LATITUDE,
            "longitude": LONGITUDE - 0.1,
        },
    )
    path = ClimateData(history).daily_results_path(
        "historical", "mean_temperature", "1988"
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    save_xarray(shifted, path, SCALED)

    with pytest.raises(ValueError, match="grid"):
        counterfactual.counterfactual_daily_main(
            "mean_temperature", WINDOW, history, out
        )


@pytest.mark.parametrize("product", ["daily", "monthly"])
def test_an_existing_output_is_not_replaced(
    roots: tuple[Path, Path], product: str
) -> None:
    history, out = roots
    for year in YEARS:
        write_daily(history, "mean_temperature", year, by_date(year, {}, 1.0))
    existing = ClimateData(out, read_only=True).counterfactual_path(
        product, "mean_temperature", WINDOW
    )
    existing.parent.mkdir(parents=True)
    existing.write_text("an earlier build")

    with pytest.raises(FileExistsError, match="Refusing"):
        counterfactual.counterfactual_daily_main(
            "mean_temperature", WINDOW, history, out
        )
    assert existing.read_text() == "an earlier build"
    assert len(list(out.rglob("*.nc"))) == 1


# --- the runner and its registration -------------------------------------------------


def test_the_step_is_registered_in_both_clis() -> None:
    assert (
        generate.RUNNERS["counterfactual_daily"] is counterfactual.counterfactual_daily
    )
    assert (
        generate.TASK_RUNNERS["counterfactual_daily"]
        is counterfactual.counterfactual_daily_task
    )


def test_the_job_list_skips_variables_with_both_outputs(
    roots: tuple[Path, Path],
) -> None:
    _, out = roots
    layout = ClimateData(out, read_only=True)
    for product in ("daily", "monthly"):
        built = layout.counterfactual_path(product, "wind_speed", WINDOW)
        built.parent.mkdir(parents=True)
        built.write_text("built")
    half = layout.counterfactual_path("daily", "mean_temperature", WINDOW)
    half.parent.mkdir(parents=True)
    half.write_text("built")

    to_run, complete = counterfactual.counterfactual_daily_jobs(
        ["mean_temperature", "wind_speed", "min_temperature"], WINDOW, out
    )

    # A half-built variable is run, and then refuses: the half is left for billg to look at.
    assert to_run == ["mean_temperature", "min_temperature"]
    assert complete == ["wind_speed"]


def test_the_runner_dry_run_lists_one_task_per_variable(
    roots: tuple[Path, Path],
) -> None:
    history, out = roots

    result = CliRunner().invoke(
        counterfactual.counterfactual_daily,
        [
            "--window",
            WINDOW,
            "--climate-data-dir",
            str(history),
            "--output-dir",
            str(out),
            "--dry-run",
        ],
    )

    assert result.exit_code == 0, result.output
    assert "7 tasks to do" in result.output
    assert "Would submit 7 jobs" in result.output
