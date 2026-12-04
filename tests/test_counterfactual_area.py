"""`aggregate counterfactual_area`: area-weighted location means (CLIMATE-46, section 4).

Every test builds a tiny 0.1° grid of gridded counterfactual means, a hierarchy and a shapes
file under ``tmp_path``. The grid sits at 60°N, where cos(latitude) changes by about 0.3%
per 0.1°, so the weighting is visible.
"""

from pathlib import Path

import click
import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
import xarray as xr
from click.testing import CliRunner
from shapely.geometry import Polygon, box

from climate_data import aggregate
from climate_data import constants as cdc
from climate_data.aggregate import counterfactual
from climate_data.data import ClimateData, PopulationModelData, save_xarray

WINDOW = "1985-1995"
# Cell centres: 4 rows from 60.35 down to 60.05, 5 columns from 10.05 to 10.45.
LATITUDE = np.round(np.arange(60.35, 60.0, -0.1), 2)
LONGITUDE = np.round(np.arange(10.05, 10.5, 0.1), 2)
SHAPE = (len(LATITUDE), len(LONGITUDE))
MEASURES = ["mean_temperature", "days_over_30C"]
SCALED = {"scale_factor": 0.01, "add_offset": 0.0}


def grid_values(offset: float = 0.0) -> np.ndarray:
    """A distinct value per cell: 10 * row + column (+ offset)."""
    rows, cols = np.indices(SHAPE)
    return 10.0 * rows + cols + offset


def write_grid(root: Path, measure: str, values: np.ndarray) -> Path:
    ds = xr.Dataset(
        {"value": (("latitude", "longitude"), values)},
        coords={"latitude": LATITUDE, "longitude": LONGITUDE},
    )
    path = ClimateData(root, read_only=True).counterfactual_path(
        "annual", measure, WINDOW
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    save_xarray(ds, path, {"dtype": "float32", "_FillValue": np.float32(np.nan)})
    return path


def cell_box(row: int, col: int) -> Polygon:
    """The exact outline of one 0.1° cell."""
    west = LONGITUDE[col] - 0.05
    north = LATITUDE[row] + 0.05
    return box(west, north - 0.1, west + 0.1, north)


def cos_weighted(rows_values: list[tuple[int, float]]) -> float:
    """Expected area-weighted mean over whole cells: (row, value) pairs, 10 subcell rows each."""
    total_w = 0.0
    total_wv = 0.0
    for row, value in rows_values:
        north = LATITUDE[row] + 0.05
        sub_lat = north - 0.01 * (np.arange(10) + 0.5)
        w = float(np.cos(np.deg2rad(sub_lat)).sum()) * 10  # 10 subcell columns per cell
        total_w += w
        total_wv += w * value
    return total_wv / total_w


# Location ids. GBD-style: 1 global, 10 a country (parent of everything), then most-detailed units.
WHOLE = 101  # two whole cells, rows 0 and 3 of column 0
TINY = 102  # smaller than a 0.01° subcell, inside cell (1, 2)
TWIN_A = 103  # identical to TWIN_B: one overwrites the other in the joint rasterisation
TWIN_B = 104
COAST = 105  # cell (2, 4), whose value is NaN in mean_temperature
NO_SHAPE = 106  # most-detailed, no polygon; its parent 20 has one
PARENT = 20


def gbd_hierarchy() -> pd.DataFrame:
    rows = [
        (1, 1, "1", 0, 0, "Global", "G"),
        (10, 1, "1,10", 1, 0, "Country", "CTY"),
        (WHOLE, 10, f"1,10,{WHOLE}", 2, 1, "Whole", "CTY_1"),
        (TINY, 10, f"1,10,{TINY}", 2, 1, "Tiny", "CTY_2"),
        (TWIN_A, 10, f"1,10,{TWIN_A}", 2, 1, "Twin A", "CTY_3"),
        (TWIN_B, 10, f"1,10,{TWIN_B}", 2, 1, "Twin B", "CTY_4"),
        (COAST, 10, f"1,10,{COAST}", 2, 1, "Coast", "CTY_5"),
        (PARENT, 10, f"1,10,{PARENT}", 2, 0, "Parent", "CTY_6"),
        (NO_SHAPE, PARENT, f"1,10,{PARENT},{NO_SHAPE}", 3, 1, "No shape", "CTY_6_1"),
    ]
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


def gbd_shapes() -> gpd.GeoDataFrame:
    tiny_west = LONGITUDE[2] - 0.0302
    tiny_north = LATITUDE[1] + 0.0198
    twin = cell_box(1, 4)
    shapes = [
        (WHOLE, cell_box(0, 0).union(cell_box(3, 0))),
        (TINY, box(tiny_west, tiny_north - 0.002, tiny_west + 0.002, tiny_north)),
        (TWIN_A, twin),
        (TWIN_B, twin),
        (COAST, cell_box(2, 4)),
        # The parent covers cells (3, 2) and (3, 3); not a most-detailed target itself.
        (PARENT, cell_box(3, 2).union(cell_box(3, 3))),
    ]
    ids = []
    geometries = []
    for location_id, geometry in shapes:
        ids.append(location_id)
        geometries.append(geometry)
    return gpd.GeoDataFrame({"location_id": ids}, geometry=geometries, crs="EPSG:4326")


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
    gbd_hierarchy().to_parquet(paths["gbd_inputs"] / "hierarchy_gbd_2025.parquet")
    gbd_shapes().to_parquet(paths["gbd_inputs"] / "shapes_gbd_2025.parquet")
    return paths


def run(roots: dict[str, Path], location_set: str = "gbd_2025") -> pd.DataFrame:
    paths = counterfactual.counterfactual_area_main(
        location_set,
        WINDOW,
        roots["climate"],
        roots["population"],
        roots["out"],
        gbd_inputs_dir=roots["gbd_inputs"],
        measures=MEASURES,
    )
    return pd.read_parquet(paths["parquet"])


def row(
    result: pd.DataFrame, location_id: int, measure: str = "mean_temperature"
) -> pd.Series:
    match = result.loc[
        (result.location_id == location_id) & (result.measure == measure)
    ]
    assert len(match) == 1
    return match.iloc[0]


# --- the data layer ------------------------------------------------------------------


def test_raw_hierarchy_keeps_the_split_children(tmp_path: Path) -> None:
    gbd_inputs = tmp_path / "admin-inputs" / "raking" / "gbd-inputs"
    gbd_inputs.mkdir(parents=True)
    hierarchy = gbd_hierarchy()
    # A child of 4619 (North West England), which load_subset_hierarchy drops.
    utla = pd.DataFrame(
        [[999, 4619, "1,4619,999", 3, 1, "A UTLA", "GBR_999"]],
        columns=hierarchy.columns,
    )
    hierarchy = pd.concat([hierarchy, utla], ignore_index=True)
    hierarchy.to_parquet(gbd_inputs / "hierarchy_gbd_2025.parquet")

    raw = PopulationModelData(tmp_path).load_raw_hierarchy("gbd_2025")

    assert 999 in set(raw.location_id)  # noqa: PLR2004
    pd.testing.assert_frame_equal(raw, hierarchy)


def test_gbd_input_shapes_come_from_gbd_inputs_for_both_kinds(tmp_path: Path) -> None:
    gbd_inputs = tmp_path / "admin-inputs" / "raking" / "gbd-inputs"
    gbd_inputs.mkdir(parents=True)
    gbd_shapes().to_parquet(gbd_inputs / "shapes_gbd_2025.parquet")
    gbd_shapes().head(2).to_parquet(gbd_inputs / "shapes_lsae_1579_a2.parquet")

    pm = PopulationModelData(tmp_path)

    assert len(pm.load_gbd_input_shapes("gbd_2025")) == len(gbd_shapes())
    assert len(pm.load_gbd_input_shapes("lsae_1579")) == 2  # noqa: PLR2004


def test_gbd_input_shapes_follow_the_override(tmp_path: Path) -> None:
    staged = tmp_path / "staged"
    staged.mkdir()
    gbd_shapes().to_parquet(staged / "shapes_gbd_2025.parquet")

    shapes = PopulationModelData(
        tmp_path / "nowhere", gbd_inputs=staged
    ).load_gbd_input_shapes("gbd_2025")

    assert set(shapes.location_id) == set(gbd_shapes().location_id)


# --- target locations ----------------------------------------------------------------


def test_targets_are_most_detailed_for_gbd_and_level_3_for_lsae() -> None:
    gbd = counterfactual.target_locations("gbd_2025", gbd_hierarchy())
    lsae = counterfactual.target_locations("lsae_1579", gbd_hierarchy())

    assert set(gbd.location_id) == {WHOLE, TINY, TWIN_A, TWIN_B, COAST, NO_SHAPE}
    assert set(lsae.location_id) == {NO_SHAPE}


def test_a_target_without_a_polygon_takes_its_nearest_ancestor_with_one() -> None:
    hierarchy = gbd_hierarchy()
    targets = counterfactual.target_locations("gbd_2025", hierarchy)

    proxies = counterfactual.ancestor_proxies(
        hierarchy, targets, set(gbd_shapes().location_id)
    )

    assert proxies == {NO_SHAPE: PARENT}


def test_a_target_with_no_ancestor_polygon_raises() -> None:
    hierarchy = gbd_hierarchy()
    targets = counterfactual.target_locations("gbd_2025", hierarchy)
    shapes = set(gbd_shapes().location_id) - {PARENT}

    with pytest.raises(ValueError, match=str(NO_SHAPE)):
        counterfactual.ancestor_proxies(hierarchy, targets, shapes)


# --- the weights and the means -------------------------------------------------------


def test_whole_cells_get_cos_latitude_weights(roots: dict[str, Path]) -> None:
    result = run(roots)

    whole = row(result, WHOLE)
    expected = cos_weighted([(0, grid_values()[0, 0]), (3, grid_values()[3, 0])])
    assert whole["value"] == pytest.approx(expected, rel=1e-12)
    assert whole["method"] == "subcell"
    assert whole["data_coverage"] == 1.0
    # Plain averaging would give 15.0 exactly; the cos weights pull it towards the southern cell.
    assert whole["value"] > 15.0  # noqa: PLR2004


def test_a_polygon_smaller_than_a_subcell_takes_its_cell_by_point_fallback(
    roots: dict[str, Path],
) -> None:
    result = run(roots)

    tiny = row(result, TINY)
    assert tiny["method"] == "point fallback"
    assert tiny["value"] == pytest.approx(grid_values()[1, 2])


def test_identical_polygons_both_get_the_cell_value(roots: dict[str, Path]) -> None:
    result = run(roots)

    a = row(result, TWIN_A)
    b = row(result, TWIN_B)
    assert a["value"] == pytest.approx(grid_values()[1, 4])
    assert b["value"] == pytest.approx(grid_values()[1, 4])
    assert {a["method"], b["method"]} == {"subcell", "subcell, rasterised alone"}


def test_a_target_without_a_polygon_carries_its_parents_value(
    roots: dict[str, Path],
) -> None:
    result = run(roots)

    no_shape = row(result, NO_SHAPE)
    parent_value = cos_weighted([(3, grid_values()[3, 2]), (3, grid_values()[3, 3])])
    assert no_shape["method"] == "parent value"
    assert no_shape["source_location_id"] == PARENT
    assert no_shape["value"] == pytest.approx(parent_value, rel=1e-12)
    assert row(result, WHOLE)["source_location_id"] == WHOLE


def test_nan_cells_are_left_out_and_reported_as_coverage(
    roots: dict[str, Path],
) -> None:
    with_nan = grid_values()
    with_nan[2, 4] = np.nan
    path = ClimateData(roots["climate"], read_only=True).counterfactual_path(
        "annual", "mean_temperature", WINDOW
    )
    path.unlink()
    write_grid(roots["climate"], "mean_temperature", with_nan)
    # Widen COAST to two cells: (2, 4) is NaN, (2, 3) has data.
    shapes = gbd_shapes()
    shapes.loc[shapes.location_id == COAST, "geometry"] = cell_box(2, 3).union(
        cell_box(2, 4)
    )
    shapes.to_parquet(roots["gbd_inputs"] / "shapes_gbd_2025.parquet")

    result = run(roots)

    coast = row(result, COAST)
    assert coast["value"] == pytest.approx(grid_values()[2, 3])
    assert coast["data_coverage"] == pytest.approx(0.5, rel=1e-3)
    assert row(result, COAST, "days_over_30C")["data_coverage"] == 1.0


def test_every_measure_gets_a_row_per_target(roots: dict[str, Path]) -> None:
    result = run(roots)

    assert len(result) == 6 * len(MEASURES)
    assert set(result.measure) == set(MEASURES)
    assert row(result, WHOLE, "days_over_30C")["value"] == pytest.approx(
        cos_weighted([(0, grid_values(100.0)[0, 0]), (3, grid_values(100.0)[3, 0])]),
        rel=1e-12,
    )


# --- the output files ----------------------------------------------------------------


def test_the_outputs_and_their_columns_match_the_sandbox(
    roots: dict[str, Path],
) -> None:
    paths = counterfactual.counterfactual_area_main(
        "gbd_2025",
        WINDOW,
        roots["climate"],
        roots["population"],
        roots["out"],
        gbd_inputs_dir=roots["gbd_inputs"],
        measures=MEASURES,
    )

    directory = (
        ClimateData(roots["out"], read_only=True).counterfactual_aggregates_root(WINDOW)
        / "gbd_2025"
        / "area"
    )
    stem = f"counterfactual_{WINDOW}_annual_gbd_2025_area"
    assert paths == {
        "parquet": directory / f"{stem}.parquet",
        "csv": directory / f"{stem}.csv",
        "stats": directory / f"{stem}_stats.csv",
    }
    result = pd.read_parquet(paths["parquet"])
    assert list(result.columns) == [
        "window",
        "location_id",
        "location_name",
        "ihme_loc_id",
        "level",
        "parent_id",
        "parent_name",
        "measure",
        "value",
        "data_coverage",
        "method",
        "source_location_id",
        "weighting",
    ]
    assert (result.window == WINDOW).all()
    assert (result.weighting == "area (cos latitude), 0.01 deg subcells").all()
    pd.testing.assert_frame_equal(pd.read_csv(paths["csv"]), result, check_dtype=False)
    stats = pd.read_csv(paths["stats"], index_col=0)["value"]
    assert stats["n_point_fallback"] == 1
    assert stats["n_rasterised_alone"] == 1
    assert stats["n_parent_value"] == 1


def test_lsae_rows_carry_their_admin0_and_admin1(roots: dict[str, Path]) -> None:
    hierarchy = gbd_hierarchy()
    hierarchy.loc[hierarchy.location_id == NO_SHAPE, "path_to_top_parent"] = (
        f"1,10,{PARENT},{NO_SHAPE}"
    )
    hierarchy.to_parquet(roots["gbd_inputs"] / "hierarchy_lsae_1579.parquet")
    shapes = gbd_shapes()
    shapes.loc[shapes.location_id == PARENT, "location_id"] = NO_SHAPE
    shapes.to_parquet(roots["gbd_inputs"] / "shapes_lsae_1579_a2.parquet")

    result = run(roots, "lsae_1579")

    no_shape = row(result, NO_SHAPE)
    assert no_shape["admin0_id"] == 10  # noqa: PLR2004
    assert no_shape["admin0_name"] == "Country"
    assert no_shape["admin1_id"] == PARENT
    assert no_shape["admin1_name"] == "Parent"
    assert no_shape["method"] == "subcell"


def test_existing_outputs_are_not_replaced(roots: dict[str, Path]) -> None:
    run(roots)

    with pytest.raises(FileExistsError, match="Refusing"):
        run(roots)


def test_a_missing_measure_raises_before_anything_is_written(
    roots: dict[str, Path],
) -> None:
    with pytest.raises(FileNotFoundError, match="relative_humidity"):
        counterfactual.counterfactual_area_main(
            "gbd_2025",
            WINDOW,
            roots["climate"],
            roots["population"],
            roots["out"],
            gbd_inputs_dir=roots["gbd_inputs"],
            measures=[*MEASURES, "relative_humidity"],
        )
    assert not list(roots["out"].rglob("*.parquet"))


def test_a_grid_that_is_not_a_regular_0_1_degree_grid_raises(
    roots: dict[str, Path],
) -> None:
    with pytest.raises(ValueError, match="0.1"):
        counterfactual.grid_origin(np.array([60.35, 60.2, 60.05]), LONGITUDE)


# --- the runner and its registration -------------------------------------------------


def test_the_step_is_registered_in_both_clis() -> None:
    assert (
        aggregate.RUNNERS["counterfactual_area"] is counterfactual.counterfactual_area
    )
    assert (
        aggregate.TASK_RUNNERS["counterfactual_area"]
        is counterfactual.counterfactual_area_task
    )


def test_the_location_sets_are_lsae_1579_and_gbd_2025() -> None:
    assert cdc.COUNTERFACTUAL_LOCATION_SETS == ["lsae_1579", "gbd_2025"]


def test_the_runner_refuses_a_gbd_inputs_dir_missing_a_location_sets_files(
    roots: dict[str, Path],
) -> None:
    # The staged directory has gbd_2025's files only, so lsae_1579's task would fail.
    with pytest.raises(click.UsageError, match="lsae_1579"):
        counterfactual.check_gbd_inputs(
            ["lsae_1579", "gbd_2025"], roots["population"], str(roots["gbd_inputs"])
        )


def test_the_runner_dry_run_passes_the_gbd_inputs_dir(roots: dict[str, Path]) -> None:
    result = CliRunner().invoke(
        counterfactual.counterfactual_area,
        [
            "--location-set",
            "gbd_2025",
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
    assert f"--gbd-inputs-dir {roots['gbd_inputs']}" in result.output


def test_the_runner_skips_a_location_set_already_built(roots: dict[str, Path]) -> None:
    run(roots)

    to_run, complete = counterfactual.counterfactual_area_jobs(
        ["gbd_2025"], WINDOW, roots["out"]
    )

    assert to_run == []
    assert complete == ["gbd_2025"]


# --- cold-review fixes (03Dec2026) ---------------------------------------------------


def rewrite_grid(roots: dict[str, Path], measure: str, values: np.ndarray) -> None:
    path = ClimateData(roots["climate"], read_only=True).counterfactual_path(
        "annual", measure, WINDOW
    )
    path.unlink()
    write_grid(roots["climate"], measure, values)


def test_a_location_with_no_data_keeps_a_row_per_measure(
    roots: dict[str, Path],
) -> None:
    with_nan = grid_values()
    with_nan[2, 4] = np.nan  # COAST's only cell
    rewrite_grid(roots, "mean_temperature", with_nan)

    result = run(roots)

    assert len(result) == 6 * len(MEASURES)
    assert result.measure.notna().all()
    coast = row(result, COAST)
    assert np.isnan(coast["value"])
    assert coast["data_coverage"] == 0.0
    assert coast["method"] == "no data"
    assert coast["source_location_id"] == COAST
    assert row(result, COAST, "days_over_30C")["value"] == pytest.approx(
        grid_values(100.0)[2, 4]
    )


def test_a_target_whose_parent_has_no_data_keeps_its_rows(
    roots: dict[str, Path],
) -> None:
    with_nan = grid_values()
    with_nan[3, 2] = np.nan  # PARENT's two cells
    with_nan[3, 3] = np.nan
    rewrite_grid(roots, "mean_temperature", with_nan)

    result = run(roots)

    no_shape = row(result, NO_SHAPE)
    assert np.isnan(no_shape["value"])
    assert no_shape["method"] == "no data"
    assert no_shape["source_location_id"] == PARENT
    assert row(result, NO_SHAPE, "days_over_30C")["method"] == "parent value"


def test_an_empty_polygon_gets_no_data_rows(roots: dict[str, Path]) -> None:
    shapes = gbd_shapes()
    shapes.loc[shapes.location_id == TINY, "geometry"] = Polygon()
    shapes.to_parquet(roots["gbd_inputs"] / "shapes_gbd_2025.parquet")

    result = run(roots)

    for measure in MEASURES:
        tiny = row(result, TINY, measure)
        assert np.isnan(tiny["value"])
        assert tiny["method"] == "no data"
    assert row(result, WHOLE)["method"] == "subcell"


def test_a_failed_write_leaves_no_parquet(
    roots: dict[str, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    def fail(*_args: object, **_kwargs: object) -> None:
        msg = "disk full"
        raise OSError(msg)

    monkeypatch.setattr(pd.DataFrame, "to_csv", fail)

    with pytest.raises(OSError, match="disk full"):
        run(roots)

    paths = counterfactual.area_output_paths(roots["out"], "gbd_2025", WINDOW)
    assert not paths["parquet"].exists()
    assert list(paths["parquet"].parent.glob("*.tmp")) == []


def test_the_runner_reruns_a_location_set_missing_an_output(
    roots: dict[str, Path],
) -> None:
    run(roots)
    counterfactual.area_output_paths(roots["out"], "gbd_2025", WINDOW)["csv"].unlink()

    to_run, complete = counterfactual.counterfactual_area_jobs(
        ["gbd_2025"], WINDOW, roots["out"]
    )

    assert to_run == ["gbd_2025"]
    assert complete == []
