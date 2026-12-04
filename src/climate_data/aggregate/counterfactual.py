"""Area- and population-weighted location means of the gridded counterfactual (CLIMATE-46).

Section 4: ``counterfactual_area``. Section 5: ``counterfactual_population``, at the end.

For one location set, each annual counterfactual measure (``generate counterfactual_annual``)
is averaged over every target location: ``lsae_1579``'s admin2 units (hierarchy level 3), or
``gbd_2025``'s most-detailed locations.

Method, the 10Nov2026 sandbox's (``cf_area_weighted.py``), step for step:

- Polygons are made valid, then rasterised at 0.01° (10 x 10 subcells per 0.1° cell). Each
  subcell takes its parent cell's value and a cos(latitude) weight. A location's value is
  ``sum(w * v) / sum(w)`` over its subcells with a value; ``data_coverage`` is the share of
  its weight that had one.
- A unit with no subcell, because an identical or overlapping polygon overwrote it or because
  it is smaller than a subcell, is rasterised again on its own ("subcell, rasterised alone").
  One still without a subcell takes the 0.1° cell holding its representative point ("point
  fallback").
- A target with no polygon takes the value of its nearest ancestor that has one ("parent
  value"; in ``gbd_2025`` these are the English UTLAs). Ancestors are rasterised separately,
  because they overlap the targets.

Hierarchies and shapes come from ``gbd-inputs`` (``--gbd-inputs-dir`` overrides it), read as
stored: the full most-detailed set, not ``load_subset_hierarchy``'s raking view. Shapes are
clipped to [-180, 180] x [-90, 90] first (CLIMATE-36's ``clip_to_lon_lat_range``).

Writes long-format parquet and CSV, plus a stats CSV, under
``<output-dir>/results/counterfactual-aggregates/<window>/<location set>/area/``, and never
replaces an existing file.

Population weighting (``lsae_1579`` only for now) reuses the CLIMATE-45 weight table
(``special.weight_table.build_block_weight_table``) for the 2020 population: each 100 m
pixel counts in the 0.1° cell holding its centre, as in person-days. A location's value is
the population-weighted mean over its cells; one with no populated pixel gets NaN
("no population"). The output sits beside the area output, under ``.../population/``,
with the weight table itself as ``..._weights.parquet``.
"""

import multiprocessing as mp
from collections.abc import Callable
from functools import partial
from pathlib import Path

import click
import geopandas as gpd
import numpy as np
import numpy.typing as npt
import pandas as pd
import rasterio.features
import shapely
import xarray as xr
from affine import Affine

from climate_data import cli_options as clio
from climate_data import constants as cdc
from climate_data.aggregate.utils import clip_to_lon_lat_range
from climate_data.data import (
    ClimateData,
    PopulationModelData,
    save_csv,
    save_parquet,
    window_years,
)
from climate_data.jobmon_utils import run_parallel_maybe_dry_run
from climate_data.special.weight_table import (
    GLOBAL_LATITUDE,
    GLOBAL_LONGITUDE,
    build_block_weight_table,
    frame_block_keys,
)

RESOLUTION = 0.1
SUB = 10  # subcells per 0.1° cell edge, so 0.01° subcells
WEIGHTING = "area (cos latitude), 0.01 deg subcells"
NO_DATA = "no data"  # method of a row whose location has no cell with a value


def target_locations(location_set: str, hierarchy: pd.DataFrame) -> pd.DataFrame:
    """The locations that get a value: LSAE admin2 units, or GBD most-detailed locations."""
    if location_set in cdc.LSAE_HIERARCHIES:
        return hierarchy.loc[hierarchy.level == 3]  # noqa: PLR2004
    return hierarchy.loc[hierarchy.most_detailed == 1]


def ancestor_proxies(
    hierarchy: pd.DataFrame,
    targets: pd.DataFrame,
    has_shape: set[int],
) -> dict[int, int]:
    """For each target without a polygon, its nearest ancestor with one.

    Raises
    ------
    ValueError
        If a target has no ancestor with a polygon.
    """
    parent_of = hierarchy.set_index("location_id").parent_id
    proxy = {}
    for location_id in targets.location_id[~targets.location_id.isin(has_shape)]:
        ancestor = parent_of[location_id]
        while ancestor not in has_shape and ancestor != parent_of.get(
            ancestor, ancestor
        ):
            ancestor = parent_of[ancestor]
        if ancestor not in has_shape:
            msg = f"No ancestor of location {location_id} has a polygon"
            raise ValueError(msg)
        proxy[int(location_id)] = int(ancestor)
    return proxy


def grid_origin(
    latitude: npt.NDArray[np.float64], longitude: npt.NDArray[np.float64]
) -> tuple[float, float]:
    """The grid's west and north edges.

    Raises
    ------
    ValueError
        If the grid is not regular at 0.1°, north to south and west to east.
    """
    regular = np.allclose(np.diff(latitude), -RESOLUTION) and np.allclose(
        np.diff(longitude), RESOLUTION
    )
    if not regular:
        msg = f"Expected a regular {RESOLUTION}° grid, north to south and west to east"
        raise ValueError(msg)
    return float(longitude[0] - RESOLUTION / 2), float(latitude[0] + RESOLUTION / 2)


def _subcell_table(
    gdf: gpd.GeoDataFrame,
    nlat: int,
    nlon: int,
    west: float,
    north: float,
) -> pd.DataFrame:
    """Per (location_id, cell) summed subcell weights, from one joint rasterisation."""
    fine = RESOLUTION / SUB
    fine_t = Affine(fine, 0, west, 0, -fine, north)
    ids = rasterio.features.rasterize(
        zip(gdf.geometry, gdf.location_id, strict=True),
        out_shape=(nlat * SUB, nlon * SUB),
        transform=fine_t,
        fill=0,
        dtype="uint32",
    )
    fine_lat = north - fine * (np.arange(nlat * SUB) + 0.5)
    w_row = np.cos(np.deg2rad(fine_lat))
    coarse_col = np.arange(nlon * SUB) // SUB

    pieces = []
    for r in range(nlat):  # one coarse row = SUB fine rows
        block = ids[r * SUB : (r + 1) * SUB]
        mask = block > 0
        if not mask.any():
            continue
        rr, cc = np.nonzero(mask)
        loc = block[rr, cc].astype("int64")
        cell = r * nlon + coarse_col[cc]
        w = w_row[r * SUB + rr]
        key = loc * (nlat * nlon) + cell
        uk, inv = np.unique(key, return_inverse=True)
        ws = np.bincount(inv, weights=w)
        pieces.append(
            pd.DataFrame(
                {
                    "location_id": uk // (nlat * nlon),
                    "cell": uk % (nlat * nlon),
                    "w": ws,
                }
            )
        )
    if pieces:
        table = pd.concat(pieces, ignore_index=True)
    else:
        table = pd.DataFrame(
            {
                "location_id": pd.Series(dtype="int64"),
                "cell": pd.Series(dtype="int64"),
                "w": 0.0,
            }
        )
    table["method"] = "subcell"
    return table


def _rasterise_alone(
    gdf: gpd.GeoDataFrame,
    empty: set[int],
    nlat: int,
    nlon: int,
    west: float,
    north: float,
) -> tuple[list[pd.DataFrame], list[int]]:
    """Rasterise each empty unit on its own window. Returns its rows, and the units still empty."""
    fine = RESOLUTION / SUB
    fine_lat = north - fine * (np.arange(nlat * SUB) + 0.5)
    w_row = np.cos(np.deg2rad(fine_lat))
    alone = []
    missed = []
    for location_id, geom in zip(gdf.location_id, gdf.geometry, strict=True):
        if location_id not in empty:
            continue
        xmin, ymin, xmax, ymax = geom.bounds
        c0 = max(0, int(np.floor((xmin - west) / fine)))
        c1 = min(nlon * SUB, int(np.ceil((xmax - west) / fine)))
        r0 = max(0, int(np.floor((north - ymax) / fine)))
        r1 = min(nlat * SUB, int(np.ceil((north - ymin) / fine)))
        win_t = Affine(fine, 0, west + c0 * fine, 0, -fine, north - r0 * fine)
        win = rasterio.features.rasterize(
            [(geom, 1)],
            out_shape=(max(1, r1 - r0), max(1, c1 - c0)),
            transform=win_t,
            fill=0,
            dtype="uint8",
        )
        rr, cc = np.nonzero(win)
        if len(rr) == 0:
            missed.append(location_id)
            continue
        cell = ((r0 + rr) // SUB) * nlon + (c0 + cc) // SUB
        uc, inv = np.unique(cell, return_inverse=True)
        ws = np.bincount(inv, weights=w_row[r0 + rr])
        alone.append(
            pd.DataFrame(
                {
                    "location_id": location_id,
                    "cell": uc,
                    "w": ws,
                    "method": "subcell, rasterised alone",
                }
            )
        )
    return alone, missed


def area_weights(
    gdf: gpd.GeoDataFrame,
    latitude: npt.NDArray[np.float64],
    longitude: npt.NDArray[np.float64],
) -> tuple[pd.DataFrame, dict[str, int]]:
    """Per (location_id, 0.1° cell) area weights, and counts of how each unit was placed."""
    nlat, nlon = len(latitude), len(longitude)
    west, north = grid_origin(latitude, longitude)

    n_invalid = int((~gdf.geometry.is_valid).sum())
    gdf = gdf.assign(geometry=shapely.make_valid(gdf.geometry.to_numpy()))
    # A polygon that make_valid (or the ±180° clip) leaves empty has no cells; its rows
    # come out as "no data". Rasterising it would fail on its NaN bounds.
    n_polygons = len(gdf)
    gdf = gdf.loc[~gdf.geometry.is_empty]

    coarse_t = Affine(RESOLUTION, 0, west, 0, -RESOLUTION, north)
    coarse_ids = rasterio.features.rasterize(
        zip(gdf.geometry, gdf.location_id, strict=True),
        out_shape=(nlat, nlon),
        transform=coarse_t,
        fill=0,
        dtype="uint32",
    )
    n_missed_coarse = len(set(gdf.location_id) - set(np.unique(coarse_ids)))
    del coarse_ids

    table = _subcell_table(gdf, nlat, nlon, west, north)
    empty = sorted(set(gdf.location_id) - set(table.location_id))
    alone, missed = _rasterise_alone(gdf, set(empty), nlat, nlon, west, north)
    if alone:
        table = pd.concat([table, *alone], ignore_index=True)

    small = gdf.loc[gdf.location_id.isin(missed)]
    points = small.geometry.representative_point()
    rows = np.clip(
        np.floor((north - points.y.to_numpy()) / RESOLUTION).astype(int), 0, nlat - 1
    )
    cols = np.clip(
        np.floor((points.x.to_numpy() - west) / RESOLUTION).astype(int), 0, nlon - 1
    )
    fallback = pd.DataFrame(
        {
            "location_id": small.location_id.to_numpy(),
            "cell": rows * nlon + cols,
            "w": 1.0,
            "method": "point fallback",
        }
    )
    table = pd.concat([table, fallback], ignore_index=True)
    stats = {
        "n_polygons": n_polygons,
        "n_invalid_made_valid": n_invalid,
        "n_empty_at_0.1deg_centre": n_missed_coarse,
        "n_empty_at_0.01deg_together": len(empty),
        "n_rasterised_alone": len(alone),
        "n_point_fallback": len(missed),
    }
    return table, stats


def weighted_means(
    table: pd.DataFrame, values: npt.NDArray[np.floating], measure: str
) -> pd.DataFrame:
    """Per location: the weighted mean over cells with a value, its data coverage and method."""
    v = values.ravel()[table.cell.to_numpy()]
    ok = ~np.isnan(v)
    t = table.loc[ok, ["location_id", "w"]].assign(wv=table.w.to_numpy()[ok] * v[ok])
    g = t.groupby("location_id", sort=True)[["w", "wv"]].sum()
    out = pd.DataFrame(
        {"location_id": g.index, "measure": measure, "value": (g.wv / g.w).to_numpy()}
    )
    total = table.groupby("location_id").w.sum()
    out["data_coverage"] = (g.w / total.reindex(g.index)).to_numpy()
    out["method"] = (
        table.groupby("location_id").method.first().reindex(g.index).to_numpy()
    )
    return out


def describe_locations(
    location_set: str, hierarchy: pd.DataFrame, ids: pd.Series
) -> pd.DataFrame:
    """Id and name columns for the output rows; LSAE rows also carry their admin0 and admin1."""
    hi = hierarchy.set_index("location_id")
    out = pd.DataFrame({"location_id": ids.to_numpy()})
    out["location_name"] = hi.location_name.reindex(ids).to_numpy()
    out["ihme_loc_id"] = hi.ihme_loc_id.reindex(ids).to_numpy()
    out["level"] = hi.level.reindex(ids).to_numpy()
    out["parent_id"] = hi.parent_id.reindex(ids).to_numpy()
    out["parent_name"] = hi.location_name.reindex(out.parent_id).to_numpy()
    if location_set in cdc.LSAE_HIERARCHIES:
        a0 = []
        a1 = []
        for path in hi.path_to_top_parent.reindex(ids).str.split(","):
            a0.append(int(path[1]))
            a1.append(int(path[2]))
        out["admin0_id"] = a0
        out["admin0_name"] = hi.location_name.reindex(a0).to_numpy()
        out["admin1_id"] = a1
        out["admin1_name"] = hi.location_name.reindex(a1).to_numpy()
    return out


def area_output_paths(
    output_dir: str | Path, location_set: str, window: str
) -> dict[str, Path]:
    """The parquet, CSV and stats files of one location set's area-weighted means."""
    root = ClimateData(output_dir, read_only=True).counterfactual_aggregates_root(
        window
    )
    directory = root / location_set / "area"
    stem = f"counterfactual_{window}_annual_{location_set}_area"
    return {
        "parquet": directory / f"{stem}.parquet",
        "csv": directory / f"{stem}.csv",
        "stats": directory / f"{stem}_stats.csv",
    }


def load_gridded_means(
    climate_data_dir: str | Path,
    measures: list[str],
    window: str,
) -> dict[str, xr.DataArray]:
    """The gridded annual counterfactual of each measure, checked to exist before any is read."""
    cdata = ClimateData(climate_data_dir, read_only=True)
    paths = {}
    for measure in measures:
        path = cdata.counterfactual_path("annual", measure, window)
        if not path.exists():
            msg = f"No gridded counterfactual for {measure}: {path}"
            raise FileNotFoundError(msg)
        paths[measure] = path
    means = {}
    for measure, path in paths.items():
        means[measure] = xr.open_dataset(path)["value"].load()
    return means


def _parent_value_rows(
    proxy: dict[int, int],
    shapes: gpd.GeoDataFrame,
    means: dict[str, xr.DataArray],
    latitude: npt.NDArray[np.float64],
    longitude: npt.NDArray[np.float64],
) -> pd.DataFrame:
    """Rows for targets without a polygon, each carrying its ancestor's means."""
    ancestors = shapes.loc[
        shapes.location_id.isin(set(proxy.values())), ["location_id", "geometry"]
    ]
    table, _ = area_weights(ancestors, latitude, longitude)
    frames = []
    for measure, mean in means.items():
        frames.append(weighted_means(table, mean.to_numpy(), measure))
    values = pd.concat(frames, ignore_index=True).rename(
        columns={"location_id": "source_location_id"}
    )
    link = pd.DataFrame(
        {"location_id": list(proxy), "source_location_id": list(proxy.values())}
    )
    filled = link.merge(values, on="source_location_id")
    filled["method"] = "parent value"
    return filled


def counterfactual_area_main(
    location_set: str,
    window: str,
    climate_data_dir: str | Path,
    population_model_dir: str | Path,
    output_dir: str | Path,
    *,
    gbd_inputs_dir: str | Path | None = None,
    measures: list[str] | None = None,
) -> dict[str, Path]:
    """Write one location set's area-weighted counterfactual means; return the file paths.

    Raises
    ------
    FileExistsError
        If any output already exists. Nothing is written.
    FileNotFoundError
        If a measure's gridded counterfactual is missing.
    ValueError
        If a target has no polygon and no ancestor with one.
    """
    window_years(window)
    if measures is None:
        measures = list(cdc.COUNTERFACTUAL_ANNUAL_MEASURES)
    out_paths = area_output_paths(output_dir, location_set, window)
    for path in out_paths.values():
        if path.exists() or path.is_symlink():
            msg = f"Refusing to replace {path}"
            raise FileExistsError(msg)

    means = load_gridded_means(climate_data_dir, measures, window)
    first = means[measures[0]]
    latitude, longitude = first["latitude"].to_numpy(), first["longitude"].to_numpy()

    pm_data = PopulationModelData(population_model_dir, gbd_inputs=gbd_inputs_dir)
    hierarchy = pm_data.load_raw_hierarchy(location_set)
    shapes = clip_to_lon_lat_range(pm_data.load_gbd_input_shapes(location_set))
    targets = target_locations(location_set, hierarchy)
    proxy = ancestor_proxies(hierarchy, targets, set(shapes.location_id))

    gdf = shapes.loc[
        shapes.location_id.isin(targets.location_id), ["location_id", "geometry"]
    ]
    table, stats = area_weights(gdf, latitude, longitude)
    frames = []
    for measure in measures:
        frames.append(weighted_means(table, means[measure].to_numpy(), measure))
    result = pd.concat(frames, ignore_index=True)
    result["source_location_id"] = result.location_id
    if proxy:
        parent_rows = _parent_value_rows(proxy, shapes, means, latitude, longitude)
        result = pd.concat([result, parent_rows], ignore_index=True)
        stats["n_parent_value"] = len(proxy)

    ids = pd.Series(sorted(targets.location_id))
    base = describe_locations(location_set, hierarchy, ids).merge(
        pd.DataFrame({"measure": measures}), how="cross"
    )
    out = base.merge(result, on=["location_id", "measure"], how="left")
    no_data = out.value.isna()
    out.loc[no_data, "method"] = NO_DATA
    out.loc[no_data, "data_coverage"] = 0.0
    # A no-data row still names where its value would have come from.
    source = out.location_id.map(proxy).fillna(out.location_id)
    out["source_location_id"] = out.source_location_id.fillna(source).astype("int64")
    out.insert(0, "window", window)
    out["weighting"] = WEIGHTING

    out_paths["parquet"].parent.mkdir(parents=True, exist_ok=True)
    # The parquet goes last: the runner counts a set as built once all three exist.
    save_csv(out, out_paths["csv"], atomic=True, index=False)
    save_csv(pd.Series(stats).to_frame("value"), out_paths["stats"], atomic=True)
    save_parquet(out, out_paths["parquet"], atomic=True, index=False)
    return out_paths


def with_location_set[**P, T](
    *, allow_all: bool
) -> Callable[[Callable[P, T]], Callable[P, T]]:
    return clio.with_choice(
        "location-set",
        "l",
        allow_all=allow_all,
        choices=cdc.COUNTERFACTUAL_LOCATION_SETS,
        help="Location set to aggregate to.",
        convert=allow_all,
    )


@click.command()
@with_location_set(allow_all=False)
@clio.with_counterfactual_window()
@clio.with_input_directory("climate-data", cdc.MODEL_ROOT)
@clio.with_input_directory("population-model", cdc.POPULATION_MODEL_ROOT)
@clio.with_gbd_inputs_dir()
@clio.with_counterfactual_output_dir()
def counterfactual_area_task(
    location_set: str,
    window: str,
    climate_data_dir: str,
    population_model_dir: str,
    gbd_inputs_dir: str | None,
    output_dir: str,
) -> None:
    """Write one location set's area-weighted counterfactual means."""
    paths = counterfactual_area_main(
        location_set,
        window,
        climate_data_dir,
        population_model_dir,
        output_dir,
        gbd_inputs_dir=gbd_inputs_dir,
    )
    print(f"Wrote {paths['parquet']}")


def check_gbd_inputs(
    location_sets: list[str],
    population_model_dir: str | Path,
    gbd_inputs_dir: str | Path | None,
) -> None:
    """Refuse before submitting if a location set's hierarchy or shapes are missing.

    Raises
    ------
    click.UsageError
        Naming each missing file.
    """
    pm_data = PopulationModelData(population_model_dir, gbd_inputs=gbd_inputs_dir)
    missing = []
    for location_set in location_sets:
        shapes_name = f"shapes_{location_set}.parquet"
        if location_set in cdc.LSAE_HIERARCHIES:
            shapes_name = f"shapes_{location_set}_a2.parquet"
        for name in (f"hierarchy_{location_set}.parquet", shapes_name):
            if not (pm_data.gbd_inputs / name).exists():
                missing.append(f"{location_set}: {pm_data.gbd_inputs / name}")
    if missing:
        msg = (
            "Missing hierarchy or shapes files; run one location set at a time if they live apart:\n"
            + "\n".join(missing)
        )
        raise click.UsageError(msg)


def counterfactual_area_jobs(
    location_sets: list[str],
    window: str,
    output_dir: str | Path,
) -> tuple[list[str], list[str]]:
    """Split the location sets into those still to build and those already built."""
    to_run = []
    complete = []
    for location_set in location_sets:
        paths = area_output_paths(output_dir, location_set, window).values()
        if all(path.exists() for path in paths):
            complete.append(location_set)
        else:
            to_run.append(location_set)
    return to_run, complete


@click.command()
@with_location_set(allow_all=True)
@clio.with_counterfactual_window()
@clio.with_input_directory("climate-data", cdc.MODEL_ROOT)
@clio.with_input_directory("population-model", cdc.POPULATION_MODEL_ROOT)
@clio.with_gbd_inputs_dir()
@clio.with_counterfactual_output_dir()
@clio.with_queue()
@clio.with_dry_run()
def counterfactual_area(
    location_set: list[str],
    window: str,
    climate_data_dir: str,
    population_model_dir: str,
    gbd_inputs_dir: str | None,
    output_dir: str,
    queue: str,
    dry_run: bool,
) -> None:
    """Build the area-weighted counterfactual means of every location set not built yet."""
    window_years(window)
    to_run, complete = counterfactual_area_jobs(location_set, window, output_dir)
    print(f"{len(complete)} tasks already done. {len(to_run)} tasks to do.")
    if not to_run:
        return
    check_gbd_inputs(to_run, population_model_dir, gbd_inputs_dir)

    task_args = {
        "window": window,
        "climate-data-dir": climate_data_dir,
        "population-model-dir": population_model_dir,
        "output-dir": output_dir,
    }
    # Leave the key out when unset: an empty value renders a bare flag, which click rejects.
    if gbd_inputs_dir is not None:
        task_args["gbd-inputs-dir"] = gbd_inputs_dir
    run_parallel_maybe_dry_run(
        runner="cdtask aggregate",
        task_name="counterfactual_area",
        node_args={"location-set": to_run},
        task_args=task_args,
        task_resources={
            "queue": queue,
            "cores": 1,
            "memory": "40G",
            "runtime": "60m",
            "project": "proj_rapidresponse",
        },
        log_root=Path(output_dir) / "logs" / "counterfactual_area",
        max_attempts=1,
        dry_run=dry_run,
    )


# Population-weighted means (section 5)


def population_output_paths(
    output_dir: str | Path, location_set: str, window: str
) -> dict[str, Path]:
    """The parquet, CSV and weight-table files of one location set's population-weighted means."""
    root = ClimateData(output_dir, read_only=True).counterfactual_aggregates_root(
        window
    )
    directory = root / location_set / "population"
    stem = f"counterfactual_{window}_annual_{location_set}_population"
    return {
        "parquet": directory / f"{stem}.parquet",
        "csv": directory / f"{stem}.csv",
        "weights": directory / f"{stem}_weights.parquet",
    }


def check_weight_table_grid(
    latitude: npt.NDArray[np.float64], longitude: npt.NDArray[np.float64]
) -> None:
    """Fail unless the gridded means are on the global grid the weight table numbers cells on.

    Raises
    ------
    ValueError
        If either axis differs from the weight table's.
    """
    same_lat = latitude.shape == GLOBAL_LATITUDE.shape and np.allclose(
        latitude, GLOBAL_LATITUDE, atol=1e-6
    )
    same_lon = longitude.shape == GLOBAL_LONGITUDE.shape and np.allclose(
        longitude, GLOBAL_LONGITUDE, atol=1e-6
    )
    if not (same_lat and same_lon):
        msg = (
            "The gridded means are not on the weight table's global 0.1° grid "
            "(latitude 89.95 to -89.95, longitude -179.95 to 179.95)."
        )
        raise ValueError(msg)


def _block_weights(
    block_key: str, location_set: str, year: int, pm_data: PopulationModelData
) -> pd.DataFrame:
    """One block's population per (location, cell) for one year: the CLIMATE-45 weight table."""
    return build_block_weight_table(block_key, location_set, [year], pm_data)


def population_weight_table(
    location_set: str,
    year: int,
    pm_data: PopulationModelData,
    *,
    workers: int = 1,
) -> pd.DataFrame:
    """Population per (location_id, cell) over every block of the modeling frame.

    Each block's table comes from ``special.weight_table.build_block_weight_table``, so the
    counterfactual places pixels in cells exactly as person-days does: each 100 m pixel in
    the 0.1° cell holding its centre. A location that spans blocks is summed across them.
    """
    blocks = frame_block_keys(pm_data.root)
    build = partial(
        _block_weights, location_set=location_set, year=year, pm_data=pm_data
    )
    pieces = []
    if workers > 1:
        with mp.get_context("fork").Pool(workers) as pool:
            pieces = list(pool.imap(build, blocks))
    else:
        for block_key in blocks:
            pieces.append(build(block_key))
    table = pd.concat(pieces, ignore_index=True)
    return table.groupby(["location_id", "cell"], as_index=False).agg(
        population=("population", "sum")
    )


def counterfactual_population_main(
    location_set: str,
    window: str,
    climate_data_dir: str | Path,
    population_model_dir: str | Path,
    output_dir: str | Path,
    *,
    gbd_inputs_dir: str | Path | None = None,
    measures: list[str] | None = None,
    workers: int = 1,
) -> dict[str, Path]:
    """Write one location set's population-weighted counterfactual means; return the file paths.

    A location's value is ``sum(population * v) / sum(population)`` over its cells. A target
    whose polygon covers no populated pixel gets NaN, ``method = "no population"``.

    Raises
    ------
    ValueError
        If the location set has no population weighting yet, or the grid is not the
        weight table's.
    FileExistsError
        If any output already exists. Nothing is written.
    FileNotFoundError
        If a measure's gridded counterfactual is missing.
    """
    if location_set not in cdc.COUNTERFACTUAL_POPULATION_LOCATION_SETS:
        msg = (
            f"No population weighting for {location_set} yet; "
            f"available: {cdc.COUNTERFACTUAL_POPULATION_LOCATION_SETS}"
        )
        raise ValueError(msg)
    window_years(window)
    if measures is None:
        measures = list(cdc.COUNTERFACTUAL_ANNUAL_MEASURES)
    out_paths = population_output_paths(output_dir, location_set, window)
    for path in out_paths.values():
        if path.exists() or path.is_symlink():
            msg = f"Refusing to replace {path}"
            raise FileExistsError(msg)

    means = load_gridded_means(climate_data_dir, measures, window)
    first = means[measures[0]]
    check_weight_table_grid(first["latitude"].to_numpy(), first["longitude"].to_numpy())

    pm_data = PopulationModelData(population_model_dir, gbd_inputs=gbd_inputs_dir)
    hierarchy = pm_data.load_raw_hierarchy(location_set)
    targets = target_locations(location_set, hierarchy)
    year = cdc.COUNTERFACTUAL_POPULATION_YEAR
    weights = population_weight_table(location_set, year, pm_data, workers=workers)
    weights = weights.loc[weights.location_id.isin(targets.location_id)]

    table = weights.rename(columns={"population": "w"}).assign(method="population")
    frames = []
    for measure in measures:
        frames.append(weighted_means(table, means[measure].to_numpy(), measure))
    result = pd.concat(frames, ignore_index=True)
    population = weights.groupby("location_id").population.sum()

    ids = pd.Series(sorted(targets.location_id))
    base = describe_locations(location_set, hierarchy, ids).merge(
        pd.DataFrame({"measure": measures}), how="cross"
    )
    out = base.merge(result, on=["location_id", "measure"], how="left")
    out["population"] = population.reindex(out.location_id).to_numpy()
    out.loc[out.value.isna() & out.population.notna(), "method"] = NO_DATA
    out.loc[out.population.isna(), "method"] = "no population"
    out.insert(0, "window", window)
    run = pm_data.results.resolve().name
    out["population_year"] = f"{year}q1"
    out["weighting"] = f"population (population-model {run}, {year}q1, 100 m)"

    out_paths["parquet"].parent.mkdir(parents=True, exist_ok=True)
    # The parquet goes last: the runner counts a set as built once all three exist.
    save_csv(out, out_paths["csv"], atomic=True, index=False)
    save_parquet(weights, out_paths["weights"], atomic=True, index=False)
    save_parquet(out, out_paths["parquet"], atomic=True, index=False)
    return out_paths


def with_population_location_set[**P, T](
    *, allow_all: bool
) -> Callable[[Callable[P, T]], Callable[P, T]]:
    return clio.with_choice(
        "location-set",
        "l",
        allow_all=allow_all,
        choices=cdc.COUNTERFACTUAL_POPULATION_LOCATION_SETS,
        help="Location set to aggregate to (lsae_1579 only for now).",
        convert=allow_all,
    )


POPULATION_WORKERS = 8


@click.command()
@with_population_location_set(allow_all=False)
@clio.with_counterfactual_window()
@clio.with_input_directory("climate-data", cdc.MODEL_ROOT)
@clio.with_input_directory("population-model", cdc.POPULATION_MODEL_ROOT)
@clio.with_gbd_inputs_dir()
@clio.with_counterfactual_output_dir()
def counterfactual_population_task(
    location_set: str,
    window: str,
    climate_data_dir: str,
    population_model_dir: str,
    gbd_inputs_dir: str | None,
    output_dir: str,
) -> None:
    """Write one location set's population-weighted counterfactual means."""
    paths = counterfactual_population_main(
        location_set,
        window,
        climate_data_dir,
        population_model_dir,
        output_dir,
        gbd_inputs_dir=gbd_inputs_dir,
        workers=POPULATION_WORKERS,
    )
    print(f"Wrote {paths['parquet']}")


def counterfactual_population_jobs(
    location_sets: list[str],
    window: str,
    output_dir: str | Path,
) -> tuple[list[str], list[str]]:
    """Split the location sets into those still to build and those already built."""
    to_run = []
    complete = []
    for location_set in location_sets:
        paths = population_output_paths(output_dir, location_set, window).values()
        if all(path.exists() for path in paths):
            complete.append(location_set)
        else:
            to_run.append(location_set)
    return to_run, complete


@click.command()
@with_population_location_set(allow_all=True)
@clio.with_counterfactual_window()
@clio.with_input_directory("climate-data", cdc.MODEL_ROOT)
@clio.with_input_directory("population-model", cdc.POPULATION_MODEL_ROOT)
@clio.with_gbd_inputs_dir()
@clio.with_counterfactual_output_dir()
@clio.with_queue()
@clio.with_dry_run()
def counterfactual_population(
    location_set: list[str],
    window: str,
    climate_data_dir: str,
    population_model_dir: str,
    gbd_inputs_dir: str | None,
    output_dir: str,
    queue: str,
    dry_run: bool,
) -> None:
    """Build the population-weighted counterfactual means of every location set not built yet."""
    window_years(window)
    to_run, complete = counterfactual_population_jobs(location_set, window, output_dir)
    print(f"{len(complete)} tasks already done. {len(to_run)} tasks to do.")
    if not to_run:
        return
    check_gbd_inputs(to_run, population_model_dir, gbd_inputs_dir)

    task_args = {
        "window": window,
        "climate-data-dir": climate_data_dir,
        "population-model-dir": population_model_dir,
        "output-dir": output_dir,
    }
    # Leave the key out when unset: an empty value renders a bare flag, which click rejects.
    if gbd_inputs_dir is not None:
        task_args["gbd-inputs-dir"] = gbd_inputs_dir
    run_parallel_maybe_dry_run(
        runner="cdtask aggregate",
        task_name="counterfactual_population",
        node_args={"location-set": to_run},
        task_args=task_args,
        task_resources={
            "queue": queue,
            "cores": POPULATION_WORKERS,
            "memory": "80G",
            "runtime": "180m",
            "project": "proj_rapidresponse",
        },
        log_root=Path(output_dir) / "logs" / "counterfactual_population",
        max_attempts=1,
        dry_run=dry_run,
    )
