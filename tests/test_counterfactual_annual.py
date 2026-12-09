"""`generate counterfactual_annual`: the window mean of the annual history (CLIMATE-46, section 2).

Every test builds a tiny history under ``tmp_path`` with the production file layout and
encodings, so nothing touches shared storage.
"""

from pathlib import Path

import numpy as np
import pytest
import xarray as xr
from click.testing import CliRunner

from climate_data import constants as cdc
from climate_data import generate
from climate_data.data import ClimateData, save_xarray
from climate_data.generate import counterfactual, scenario_annual

WINDOW = "1985-1987"
YEARS = ["1985", "1986", "1987"]
LATITUDE = np.array([0.15, 0.05])
LONGITUDE = np.array([10.05, 10.15, 10.25])
SHAPE = (len(LATITUDE), len(LONGITUDE))
# Production's encodings: scaled int16 for means, plain int16 for counts.
SCALED = {"scale_factor": 0.01, "add_offset": 0.0}
COUNT: dict[str, float] = {}


def write_annual(
    root: Path,
    measure: str,
    year: str,
    values: np.ndarray,
    encoding: dict[str, float],
) -> Path:
    """Write one yearly layer as `generate scenario_annual` does."""
    cdata = ClimateData(root)
    ds = xr.Dataset(
        {
            "value": (
                ("year", "latitude", "longitude"),
                values[np.newaxis].astype("float64"),
            )
        },
        coords={"year": [int(year)], "latitude": LATITUDE, "longitude": LONGITUDE},
    )
    path = cdata.raw_annual_results_path("historical", measure, year, "era5")
    path.parent.mkdir(parents=True, exist_ok=True)
    save_xarray(ds, path, encoding)
    return path


def write_daily(root: Path, year: str, values: np.ndarray) -> Path:
    """Write one year of daily ``mean_temperature`` as production stores it."""
    cdata = ClimateData(root)
    dates = xr.date_range(
        f"{year}-01-01", periods=values.shape[0], freq="D", use_cftime=False
    )
    ds = xr.Dataset(
        {"value": (("date", "latitude", "longitude"), values.astype("float64"))},
        coords={"date": dates, "latitude": LATITUDE, "longitude": LONGITUDE},
    )
    path = cdata.daily_results_path("historical", "mean_temperature", year)
    path.parent.mkdir(parents=True, exist_ok=True)
    save_xarray(ds, path, SCALED)
    return path


def output_path(root: Path, measure: str, window: str = WINDOW) -> Path:
    return ClimateData(root, read_only=True).counterfactual_path(
        "annual", measure, window
    )


@pytest.fixture
def roots(tmp_path: Path) -> tuple[Path, Path]:
    history = tmp_path / "history"
    out = tmp_path / "out"
    history.mkdir()
    out.mkdir()
    return history, out


# --- the measures --------------------------------------------------------------------


def test_the_measures_are_the_ten_aggregation_measures_and_the_eight_other_thresholds() -> (
    None
):
    measures = cdc.COUNTERFACTUAL_ANNUAL_MEASURES

    assert len(measures) == len(cdc.AGGREGATION_MEASURES) + 8
    assert measures[:10] == cdc.AGGREGATION_MEASURES
    others = []
    for threshold in [24, 25, 26, 27, 28, 29, 31, 32]:
        others.append(f"days_over_{threshold}C")
    assert measures[10:] == others


@pytest.mark.parametrize(
    ("measure", "threshold"),
    [
        ("days_over_24C", 24),
        ("days_over_30C", 30),
        ("mean_temperature", None),
        ("days_over_C", None),
    ],
)
def test_days_over_threshold_is_read_from_the_measure_name(
    measure: str, threshold: int | None
) -> None:
    assert counterfactual.days_over_threshold(measure) == threshold


# --- the mean ------------------------------------------------------------------------


def test_scaled_source_mean_keeps_the_scaled_int16_encoding(
    roots: tuple[Path, Path],
) -> None:
    history, out = roots
    for i, year in enumerate(YEARS):
        write_annual(
            history, "mean_temperature", year, np.full(SHAPE, 20.0 + i), SCALED
        )

    path = counterfactual.counterfactual_annual_main(
        "mean_temperature", WINDOW, history, out
    )

    assert path == output_path(out, "mean_temperature")
    result = xr.open_dataset(path)
    assert result["value"].encoding["dtype"] == np.dtype("int16")
    assert result["value"].encoding["scale_factor"] == SCALED["scale_factor"]
    np.testing.assert_allclose(result["value"].to_numpy(), np.full(SHAPE, 21.0))


def test_unscaled_count_mean_is_float32_and_keeps_its_fraction(
    roots: tuple[Path, Path],
) -> None:
    history, out = roots
    for year, days in zip(YEARS, [10.0, 10.0, 11.0], strict=True):
        write_annual(history, "days_over_30C", year, np.full(SHAPE, days), COUNT)

    path = counterfactual.counterfactual_annual_main(
        "days_over_30C", WINDOW, history, out
    )

    result = xr.open_dataset(path)
    assert result["value"].encoding["dtype"] == np.dtype("float32")
    np.testing.assert_allclose(result["value"].to_numpy(), np.float32(31.0 / 3.0))


def test_the_mean_is_nan_where_any_year_is_nan(roots: tuple[Path, Path]) -> None:
    history, out = roots
    for year in YEARS:
        values = np.full(SHAPE, 5.0)
        if year == "1986":
            values[0, 1] = np.nan
        write_annual(history, "wind_speed", year, values, SCALED)

    path = counterfactual.counterfactual_annual_main("wind_speed", WINDOW, history, out)

    result = xr.open_dataset(path)["value"].to_numpy()
    assert np.isnan(result[0, 1])
    assert np.isnan(result).sum() == 1


def test_the_output_is_one_layer_on_the_source_grid(roots: tuple[Path, Path]) -> None:
    history, out = roots
    for year in YEARS:
        write_annual(history, "relative_humidity", year, np.full(SHAPE, 50.0), SCALED)

    path = counterfactual.counterfactual_annual_main(
        "relative_humidity", WINDOW, history, out
    )

    result = xr.open_dataset(path)
    assert result["value"].dims == ("latitude", "longitude")
    np.testing.assert_array_equal(result["latitude"], LATITUDE)
    np.testing.assert_array_equal(result["longitude"], LONGITUDE)


def test_the_attributes_record_the_window_and_the_source(
    roots: tuple[Path, Path],
) -> None:
    history, out = roots
    for year in YEARS:
        write_annual(history, "mean_temperature", year, np.full(SHAPE, 20.0), SCALED)

    path = counterfactual.counterfactual_annual_main(
        "mean_temperature", WINDOW, history, out
    )

    attrs = xr.open_dataset(path).attrs
    assert attrs["window"] == WINDOW
    assert attrs["n_years"] == len(YEARS)
    assert attrs["source"] == str(
        ClimateData(history, read_only=True).raw_annual_results
        / "historical"
        / "mean_temperature"
    )
    assert attrs["days_over_recomputed_years"] == ""


def test_a_missing_year_raises(roots: tuple[Path, Path]) -> None:
    history, out = roots
    for year in YEARS[:2]:
        write_annual(history, "mean_temperature", year, np.full(SHAPE, 20.0), SCALED)

    with pytest.raises(FileNotFoundError, match="1987"):
        counterfactual.counterfactual_annual_main(
            "mean_temperature", WINDOW, history, out
        )
    assert not output_path(out, "mean_temperature").exists()


def test_an_existing_output_is_not_replaced(roots: tuple[Path, Path]) -> None:
    history, out = roots
    for year in YEARS:
        write_annual(history, "mean_temperature", year, np.full(SHAPE, 20.0), SCALED)
    existing = output_path(out, "mean_temperature")
    existing.parent.mkdir(parents=True)
    existing.write_text("an earlier build")

    with pytest.raises(FileExistsError, match="Refusing"):
        counterfactual.counterfactual_annual_main(
            "mean_temperature", WINDOW, history, out
        )
    assert existing.read_text() == "an earlier build"


def test_the_history_root_is_not_written_to(roots: tuple[Path, Path]) -> None:
    history, out = roots
    for year in YEARS:
        write_annual(history, "mean_temperature", year, np.full(SHAPE, 20.0), SCALED)
    before = sorted(history.rglob("*"))

    counterfactual.counterfactual_annual_main("mean_temperature", WINDOW, history, out)

    assert sorted(history.rglob("*")) == before


# --- days_over from the daily history ------------------------------------------------


def daily_with_hot_days(
    hot_days: int, hot: float = 25.0, cool: float = 20.0
) -> np.ndarray:
    values = np.full((365, *SHAPE), cool)
    values[:hot_days] = hot
    return values


def test_a_recomputed_layer_equals_the_scenario_annual_transform(
    roots: tuple[Path, Path],
) -> None:
    history, _ = roots
    path = write_daily(history, "1985", daily_with_hot_days(12))

    layer = counterfactual.days_over_layer_from_daily(
        ClimateData(history, read_only=True), 24, "1985"
    )

    expected = scenario_annual.days_over_transform(24)(xr.open_dataset(path))
    np.testing.assert_array_equal(
        layer.to_numpy(), expected["value"].isel(year=0).to_numpy()
    )
    np.testing.assert_array_equal(layer.to_numpy(), np.full(SHAPE, 12.0))


def test_scenario_annual_builds_its_days_over_measure_with_the_shared_transform() -> (
    None
):
    transform = scenario_annual.TRANSFORM_MAP["days_over_30C"]
    shared = scenario_annual.days_over_transform(30)

    assert transform.source_variables == shared.source_variables == ["mean_temperature"]
    assert len(transform.transform_funcs) == len(shared.transform_funcs)


def test_days_over_from_daily_replaces_the_named_years_only(
    roots: tuple[Path, Path],
) -> None:
    history, out = roots
    # 1985's stored layer is wrong (the CLIMATE-51 shift); its daily file is right.
    write_annual(history, "days_over_24C", "1985", np.full(SHAPE, 99.0), COUNT)
    write_daily(history, "1985", daily_with_hot_days(12))
    # 1986 and 1987 have no daily file, so they can only be read.
    write_annual(history, "days_over_24C", "1986", np.full(SHAPE, 15.0), COUNT)
    write_annual(history, "days_over_24C", "1987", np.full(SHAPE, 18.0), COUNT)

    path = counterfactual.counterfactual_annual_main(
        "days_over_24C",
        WINDOW,
        history,
        out,
        days_over_from_daily="1985-1985",
    )

    result = xr.open_dataset(path)
    np.testing.assert_allclose(result["value"].to_numpy(), np.float32(15.0))
    assert result.attrs["days_over_recomputed_years"] == "1985"


def test_days_over_from_daily_is_empty_by_default(roots: tuple[Path, Path]) -> None:
    history, out = roots
    for year in YEARS:
        write_annual(history, "days_over_24C", year, np.full(SHAPE, 6.0), COUNT)

    path = counterfactual.counterfactual_annual_main(
        "days_over_24C", WINDOW, history, out
    )

    np.testing.assert_allclose(xr.open_dataset(path)["value"].to_numpy(), 6.0)


def test_days_over_from_daily_leaves_other_measures_alone(
    roots: tuple[Path, Path],
) -> None:
    history, out = roots
    for year in YEARS:
        write_annual(history, "mean_temperature", year, np.full(SHAPE, 20.0), SCALED)

    path = counterfactual.counterfactual_annual_main(
        "mean_temperature",
        WINDOW,
        history,
        out,
        days_over_from_daily="1985-1986",
    )

    result = xr.open_dataset(path)
    np.testing.assert_allclose(result["value"].to_numpy(), 20.0)
    assert result.attrs["days_over_recomputed_years"] == ""


def test_days_over_from_daily_must_lie_inside_the_window(
    roots: tuple[Path, Path],
) -> None:
    history, out = roots

    with pytest.raises(ValueError, match="outside the window"):
        counterfactual.counterfactual_annual_main(
            "days_over_24C",
            WINDOW,
            history,
            out,
            days_over_from_daily="1984-1985",
        )


# --- the runner and its registration -------------------------------------------------


def test_the_step_is_registered_in_both_clis() -> None:
    assert (
        generate.RUNNERS["counterfactual_annual"]
        is counterfactual.counterfactual_annual
    )
    assert (
        generate.TASK_RUNNERS["counterfactual_annual"]
        is counterfactual.counterfactual_annual_task
    )


def test_the_job_list_skips_measures_already_built(roots: tuple[Path, Path]) -> None:
    _, out = roots
    built = output_path(out, "wind_speed")
    built.parent.mkdir(parents=True)
    built.write_text("built")

    to_run, complete = counterfactual.counterfactual_annual_jobs(
        ["mean_temperature", "wind_speed"], WINDOW, out
    )

    assert to_run == ["mean_temperature"]
    assert complete == ["wind_speed"]


def test_the_runner_dry_run_lists_one_task_per_measure(
    roots: tuple[Path, Path],
) -> None:
    # --target-variable defaults to ALL: every counterfactual measure.
    history, out = roots

    result = CliRunner().invoke(
        counterfactual.counterfactual_annual,
        [
            "--window",
            WINDOW,
            "--climate-data-dir",
            str(history),
            "--output-dir",
            str(out),
            "--days-over-from-daily",
            "1985-1985",
            "--dry-run",
        ],
    )

    assert result.exit_code == 0, result.output
    assert "18 tasks to do" in result.output
    assert "Would submit 18 jobs" in result.output
    assert "--days-over-from-daily 1985-1985" in result.output


def test_the_runner_leaves_out_an_empty_days_over_option(
    roots: tuple[Path, Path],
) -> None:
    # An empty value would render a bare `--days-over-from-daily` on every task's command
    # line, which click rejects (the failure scenario_annual's --anomaly-cap note describes).
    history, out = roots

    result = CliRunner().invoke(
        counterfactual.counterfactual_annual,
        [
            "-t",
            "mean_temperature",
            "--climate-data-dir",
            str(history),
            "--output-dir",
            str(out),
            "--dry-run",
        ],
    )

    assert result.exit_code == 0, result.output
    assert "--days-over-from-daily" not in result.output
    assert f"--window {cdc.COUNTERFACTUAL_WINDOW}" in result.output
