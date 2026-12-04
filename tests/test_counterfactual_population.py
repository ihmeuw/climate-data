"""`aggregate counterfactual_population`: population-weighted means (CLIMATE-46, section 5).

The per-block weight table is CLIMATE-45's ``build_block_weight_table``, tested in
``test_weight_table.py``. Here it is replaced by a stub that returns fixed tables, so these
tests cover what the step adds: summing blocks, the weighted means, the "no population"
rows and the outputs. The gridded means are on the full global 0.1° grid, because the
weight table numbers cells on it.
"""

from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
import xarray as xr
from click.testing import CliRunner
from shapely.geometry import box

from climate_data import aggregate
from climate_data import constants as cdc
from climate_data.aggregate import counterfactual
from climate_data.data import ClimateData, PopulationModelData, save_xarray
from climate_data.special.weight_table import (
    GLOBAL_LATITUDE,
    GLOBAL_LONGITUDE,
    WEIGHT_TABLE_COLUMNS,
)

WINDOW = "1985-1995"
MEASURES = ["mean_temperature", "days_over_30C"]
NLON = len(GLOBAL_LONGITUDE)
RUN = "2026_05_16"

# LSAE-style ids: 1 global, 10 an admin0, 11 an admin1, then admin2 units (level 3).
ADMIN0 = 10
ADMIN1 = 11
SPLIT = 1001  # populated in two blocks
SINGLE = 1002  # one cell, one block
EMPTY = 1003  # no populated pixel


def cell(row: int, col: int) -> int:
    return row * NLON + col


def grid_values(offset: float = 0.0) -> np.ndarray:
    """A distinct value per cell: 10 * row + column (+ offset)."""
    rows, cols = np.indices((len(GLOBAL_LATITUDE), NLON))
    return (10.0 * rows + cols + offset).astype(np.float32)


def value_at(row: int, col: int, offset: float = 0.0) -> float:
    return 10.0 * row + col + offset


def write_grid(
    root: Path,
    measure: str,
    values: np.ndarray,
    latitude: np.ndarray = GLOBAL_LATITUDE,
) -> None:
    ds = xr.Dataset(
        {"value": (("latitude", "longitude"), values)},
        coords={"latitude": latitude, "longitude": GLOBAL_LONGITUDE},
    )
    path = ClimateData(root, read_only=True).counterfactual_path(
        "annual", measure, WINDOW
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    save_xarray(ds, path, {"dtype": "float32", "_FillValue": np.float32(np.nan)})


def lsae_hierarchy() -> pd.DataFrame:
    rows = [
        (1, 1, "1", 0, 0, "Global", "G"),
        (ADMIN0, 1, f"1,{ADMIN0}", 1, 0, "Country", "CTY"),
        (ADMIN1, ADMIN0, f"1,{ADMIN0},{ADMIN1}", 2, 0, "Province", "CTY_1"),
    ]
    for location_id, name in [(SPLIT, "Split"), (SINGLE, "Single"), (EMPTY, "Empty")]:
        path = f"1,{ADMIN0},{ADMIN1},{location_id}"
        rows.append((location_id, ADMIN1, path, 3, 1, name, f"CTY_1_{location_id}"))
    return pd.DataFrame(
        rows,
        columns=[
            "location_id",
            "parent_id",
            "path_to_top_parent",
            "level",
            "most_detailed",
            "location_name",
            "ihme_loc_id",
        ],
    )


# Block tables, as build_block_weight_table returns them. SPLIT has 100 and 300 people in
# block A and 600 in block B; SINGLE has 50. ADMIN1 is not a target and must be dropped.
BLOCK_ROWS = {
    "A": [
        (SPLIT, cell(100, 200), 100.0),
        (SPLIT, cell(100, 201), 300.0),
        (SINGLE, cell(500, 3000), 50.0),
        (ADMIN1, cell(100, 200), 7.0),
    ],
    "B": [(SPLIT, cell(101, 200), 600.0)],
    "C": [],
}


class Calls:
    def __init__(self) -> None:
        self.args: list[tuple[str, str, list[int]]] = []


@pytest.fixture
def calls(monkeypatch: pytest.MonkeyPatch) -> Calls:
    record = Calls()

    def fake_blocks(_root: str | Path) -> list[str]:
        return sorted(BLOCK_ROWS)

    def fake_table(
        block_key: str, hierarchy: str, years: list[int], _pm: PopulationModelData
    ) -> pd.DataFrame:
        record.args.append((block_key, hierarchy, years))
        location_ids = []
        cells = []
        population = []
        for location_id, cell_id, people in BLOCK_ROWS[block_key]:
            location_ids.append(location_id)
            cells.append(cell_id)
            population.append(people)
        return pd.DataFrame(
            {
                "year_id": np.full(len(cells), years[0], dtype=np.int16),
                "location_id": np.array(location_ids, dtype=np.int32),
                "cell": np.array(cells, dtype=np.int32),
                "population": np.array(population, dtype=np.float64),
            }
        )[WEIGHT_TABLE_COLUMNS]

    monkeypatch.setattr(counterfactual, "frame_block_keys", fake_blocks)
    monkeypatch.setattr(counterfactual, "build_block_weight_table", fake_table)
    return record


@pytest.fixture
def roots(tmp_path: Path) -> dict[str, Path]:
    paths = {
        "climate": tmp_path / "climate",
        "population": tmp_path / "population",
        "gbd_inputs": tmp_path / "staged",
        "out": tmp_path / "out",
    }
    for path in paths.values():
        path.mkdir()
    write_grid(paths["climate"], "mean_temperature", grid_values())
    write_grid(paths["climate"], "days_over_30C", grid_values(100.0))
    lsae_hierarchy().to_parquet(paths["gbd_inputs"] / "hierarchy_lsae_1579.parquet")
    shapes = gpd.GeoDataFrame(
        {"location_id": [SPLIT]}, geometry=[box(0, 0, 1, 1)], crs="EPSG:4326"
    )
    shapes.to_parquet(paths["gbd_inputs"] / "shapes_lsae_1579_a2.parquet")
    (paths["population"] / "results" / RUN).mkdir(parents=True)
    (paths["population"] / "results" / "current").symlink_to(RUN)
    return paths


def run(roots: dict[str, Path], workers: int = 1) -> dict[str, Path]:
    return counterfactual.counterfactual_population_main(
        "lsae_1579",
        WINDOW,
        roots["climate"],
        roots["population"],
        roots["out"],
        gbd_inputs_dir=roots["gbd_inputs"],
        measures=MEASURES,
        workers=workers,
    )


def row(
    result: pd.DataFrame, location_id: int, measure: str = "mean_temperature"
) -> pd.Series:
    match = result.loc[
        (result.location_id == location_id) & (result.measure == measure)
    ]
    assert len(match) == 1
    return match.iloc[0]


# --- the means ------------------------------------------------------------------------


def test_a_location_split_across_blocks_is_weighted_by_its_whole_population(
    roots: dict[str, Path], calls: Calls
) -> None:
    result = pd.read_parquet(run(roots)["parquet"])

    expected = (
        100 * value_at(100, 200) + 300 * value_at(100, 201) + 600 * value_at(101, 200)
    ) / 1000
    got = row(result, SPLIT)
    assert got.value == pytest.approx(expected)
    assert got.population == pytest.approx(1000.0)
    assert got.method == "population"
    assert got.data_coverage == pytest.approx(1.0)


def test_every_measure_reads_its_own_grid(roots: dict[str, Path], calls: Calls) -> None:
    result = pd.read_parquet(run(roots)["parquet"])

    assert row(result, SINGLE, "days_over_30C").value == pytest.approx(
        value_at(500, 3000, 100.0)
    )


def test_a_target_with_no_population_gets_nan(
    roots: dict[str, Path], calls: Calls
) -> None:
    result = pd.read_parquet(run(roots)["parquet"])

    for measure in MEASURES:
        got = row(result, EMPTY, measure)
        assert np.isnan(got.value)
        assert np.isnan(got.population)
        assert got.method == "no population"


def test_only_targets_are_reported_and_weighted(
    roots: dict[str, Path], calls: Calls
) -> None:
    paths = run(roots)
    result = pd.read_parquet(paths["parquet"])
    weights = pd.read_parquet(paths["weights"])

    assert sorted(result.location_id.unique()) == [SPLIT, SINGLE, EMPTY]
    assert len(result) == 3 * len(MEASURES)
    assert ADMIN1 not in set(weights.location_id)


def test_the_weights_file_holds_population_per_location_and_cell(
    roots: dict[str, Path], calls: Calls
) -> None:
    weights = pd.read_parquet(run(roots)["weights"])

    assert list(weights.columns) == ["location_id", "cell", "population"]
    assert weights.population.sum() == pytest.approx(1050.0)
    assert len(weights) == 4  # noqa: PLR2004


def test_every_block_is_built_for_2020_with_the_location_set(
    roots: dict[str, Path], calls: Calls
) -> None:
    run(roots)

    assert sorted(calls.args) == [
        ("A", "lsae_1579", [2020]),
        ("B", "lsae_1579", [2020]),
        ("C", "lsae_1579", [2020]),
    ]


def test_a_pool_of_workers_gives_the_same_result(
    roots: dict[str, Path], calls: Calls, tmp_path: Path
) -> None:
    serial = pd.read_parquet(run(roots)["parquet"])
    roots_pool = {**roots, "out": tmp_path / "out_pool"}
    pooled = pd.read_parquet(run(roots_pool, workers=2)["parquet"])

    pd.testing.assert_frame_equal(serial, pooled)


def test_the_outputs_and_their_columns(roots: dict[str, Path], calls: Calls) -> None:
    paths = run(roots)
    result = pd.read_parquet(paths["parquet"])

    assert paths["parquet"] == (
        roots["out"]
        / "results/counterfactual-aggregates/1985-1995/lsae_1579/population"
        / "counterfactual_1985-1995_annual_lsae_1579_population.parquet"
    )
    assert paths["csv"].exists()
    assert list(result.columns) == [
        "window",
        "location_id",
        "location_name",
        "ihme_loc_id",
        "level",
        "parent_id",
        "parent_name",
        "admin0_id",
        "admin0_name",
        "admin1_id",
        "admin1_name",
        "measure",
        "value",
        "data_coverage",
        "method",
        "population",
        "population_year",
        "weighting",
    ]
    got = row(result, SINGLE)
    assert got.population_year == "2020q1"
    assert got.weighting == f"population (population-model {RUN}, 2020q1, 100 m)"
    assert got.admin1_id == ADMIN1


# --- refusals ---------------------------------------------------------------------------


def test_existing_outputs_are_not_replaced(
    roots: dict[str, Path], calls: Calls
) -> None:
    run(roots)

    with pytest.raises(FileExistsError, match="Refusing to replace"):
        run(roots)


def test_gbd_2025_is_refused_for_now(roots: dict[str, Path], calls: Calls) -> None:
    with pytest.raises(ValueError, match="No population weighting for gbd_2025"):
        counterfactual.counterfactual_population_main(
            "gbd_2025", WINDOW, roots["climate"], roots["population"], roots["out"]
        )
    assert calls.args == []


def test_a_grid_that_is_not_the_weight_tables_raises(
    roots: dict[str, Path], calls: Calls
) -> None:
    flipped = GLOBAL_LATITUDE[::-1]
    for measure in MEASURES:
        path = ClimateData(roots["climate"], read_only=True).counterfactual_path(
            "annual", measure, WINDOW
        )
        path.unlink()
        write_grid(roots["climate"], measure, grid_values(), latitude=flipped)

    with pytest.raises(ValueError, match="global 0.1° grid"):
        run(roots)
    assert calls.args == []


# --- the runner and its registration -------------------------------------------------


def test_the_step_is_registered_in_both_clis() -> None:
    assert (
        aggregate.RUNNERS["counterfactual_population"]
        is counterfactual.counterfactual_population
    )
    assert (
        aggregate.TASK_RUNNERS["counterfactual_population"]
        is counterfactual.counterfactual_population_task
    )


def test_the_population_location_set_is_lsae_1579_in_2020() -> None:
    assert cdc.COUNTERFACTUAL_POPULATION_LOCATION_SETS == ["lsae_1579"]
    assert cdc.COUNTERFACTUAL_POPULATION_YEAR == 2020  # noqa: PLR2004


def test_the_task_rejects_gbd_2025(roots: dict[str, Path]) -> None:
    result = CliRunner().invoke(
        counterfactual.counterfactual_population_task,
        ["--location-set", "gbd_2025", "--output-dir", str(roots["out"])],
    )

    assert result.exit_code != 0
    assert "gbd_2025" in result.output


def test_the_runner_dry_run_passes_the_gbd_inputs_dir(roots: dict[str, Path]) -> None:
    result = CliRunner().invoke(
        counterfactual.counterfactual_population,
        [
            "--climate-data-dir",
            str(roots["climate"]),
            "--population-model-dir",
            str(roots["population"]),
            "--gbd-inputs-dir",
            str(roots["gbd_inputs"]),
            "--output-dir",
            str(roots["out"]),
            "--dry-run",
        ],
    )

    assert result.exit_code == 0, result.output
    assert "1 tasks to do" in result.output
    assert "--location-set lsae_1579" in result.output
    assert f"--gbd-inputs-dir {roots['gbd_inputs']}" in result.output


def test_the_runner_skips_a_location_set_already_built(
    roots: dict[str, Path], calls: Calls
) -> None:
    run(roots)

    to_run, complete = counterfactual.counterfactual_population_jobs(
        ["lsae_1579"], WINDOW, roots["out"]
    )

    assert to_run == []
    assert complete == ["lsae_1579"]


# --- cold-review fixes (03Dec2026) ---------------------------------------------------


def test_a_populated_target_with_no_climate_data_is_labelled_no_data(
    roots: dict[str, Path], calls: Calls
) -> None:
    with_nan = grid_values()
    with_nan[500, 3000] = np.nan  # SINGLE's only cell
    path = ClimateData(roots["climate"], read_only=True).counterfactual_path(
        "annual", "mean_temperature", WINDOW
    )
    path.unlink()
    write_grid(roots["climate"], "mean_temperature", with_nan)

    result = pd.read_parquet(run(roots)["parquet"])

    single = row(result, SINGLE)
    assert np.isnan(single.value)
    assert single.population == pytest.approx(50.0)
    assert single.method == "no data"
    assert row(result, SINGLE, "days_over_30C").method == "population"


def test_a_failed_write_leaves_no_parquet(
    roots: dict[str, Path], calls: Calls, monkeypatch: pytest.MonkeyPatch
) -> None:
    def fail(*_args: object, **_kwargs: object) -> None:
        msg = "disk full"
        raise OSError(msg)

    monkeypatch.setattr(pd.DataFrame, "to_csv", fail)

    with pytest.raises(OSError, match="disk full"):
        run(roots)

    paths = counterfactual.population_output_paths(roots["out"], "lsae_1579", WINDOW)
    assert not paths["parquet"].exists()
    assert list(paths["parquet"].parent.glob("*.tmp")) == []


def test_the_runner_reruns_a_location_set_missing_an_output(
    roots: dict[str, Path], calls: Calls
) -> None:
    run(roots)
    counterfactual.population_output_paths(roots["out"], "lsae_1579", WINDOW)[
        "weights"
    ].unlink()

    to_run, complete = counterfactual.counterfactual_population_jobs(
        ["lsae_1579"], WINDOW, roots["out"]
    )

    assert to_run == ["lsae_1579"]
    assert complete == []
