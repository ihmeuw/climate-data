"""The gridded climate counterfactual baseline: means over a window of history years.

CLIMATE-46. The baseline is ERA5 history averaged over a window (``1985-1995`` by
default). This module holds ``counterfactual_annual``: for one annual measure, the mean of
the window's yearly layers in ``annual/raw/historical/``. Counts and suitability are
averaged as yearly values, never recomputed from a mean climate.

``--days-over-from-daily`` covers ``days_over_<N>C`` layers that are known to be wrong on
disk (CLIMATE-51 left 1985-1989 shifted for every threshold but 30C; CLIMATE-52 tracks the
rebuild). For the years it names, the yearly layer is computed from the daily
``mean_temperature`` with ``scenario_annual.days_over_transform``, the one definition of
the measure. It is empty by default, so once the yearly files are rebuilt the step reads
them everywhere.

Writes go to layout A (``ClimateData.counterfactual_path``) under ``--output-dir`` and
never replace an existing file. The history root is only read.
"""

import re
from collections.abc import Callable
from pathlib import Path
from typing import Any

import click
import numpy as np
import xarray as xr

from climate_data import cli_options as clio
from climate_data import constants as cdc
from climate_data.data import ClimateData, save_xarray, window_years
from climate_data.generate import scenario_annual
from climate_data.jobmon_utils import run_parallel_maybe_dry_run

_DAYS_OVER_PATTERN = re.compile(r"days_over_(\d+)C")


def days_over_threshold(measure: str) -> int | None:
    """The threshold of a ``days_over_<N>C`` measure, or ``None`` for any other measure."""
    match = _DAYS_OVER_PATTERN.fullmatch(measure)
    if match is None:
        return None
    return int(match.group(1))


def days_over_years(days_over_from_daily: str, window: str) -> list[str]:
    """The years named by ``--days-over-from-daily``; empty when it is empty.

    Raises
    ------
    ValueError
        If the years are not a valid window, or reach outside ``window``.
    """
    if not days_over_from_daily:
        return []
    years = window_years(days_over_from_daily)
    outside = sorted(set(years) - set(window_years(window)))
    if outside:
        msg = (
            f"--days-over-from-daily {days_over_from_daily!r} names years outside the "
            f"window {window!r}: {outside}"
        )
        raise ValueError(msg)
    return years


def days_over_layer_from_daily(
    history: ClimateData,
    threshold: int,
    year: str,
) -> xr.DataArray:
    """One year's ``days_over_<threshold>C`` layer, computed from the daily history.

    Uses ``scenario_annual.days_over_transform``, so the layer is what
    ``generate scenario_annual`` would write for that year.

    Raises
    ------
    FileNotFoundError
        If the year's daily ``mean_temperature`` file does not exist.
    """
    path = history.daily_results_path("historical", "mean_temperature", year)
    if not path.exists():
        msg = f"No daily mean_temperature to recompute days_over_{threshold}C {year} from: {path}"
        raise FileNotFoundError(msg)
    counts = scenario_annual.days_over_transform(threshold)(xr.open_dataset(path))
    return counts["value"].isel(year=0, drop=True).astype("float64").load()


def counterfactual_annual_encoding(source_encoding: dict[str, Any]) -> dict[str, Any]:
    """The encoding of a window mean, given its source layers' encoding.

    A source with a ``scale_factor`` keeps its scaled int16 encoding: its mean has the same
    precision as one year. Any other source (day counts, suitability) is written as
    float32, because an int16 mean would round away the fraction.
    """
    if source_encoding.get("scale_factor") is not None:
        return {
            "dtype": "int16",
            "scale_factor": source_encoding["scale_factor"],
            "add_offset": source_encoding.get("add_offset", 0.0),
            "_FillValue": source_encoding.get("_FillValue", -32767),
        }
    return {"dtype": "float32", "_FillValue": np.float32(np.nan)}


def load_window_layers(
    history: ClimateData,
    measure: str,
    years: list[str],
    recompute: list[str],
) -> tuple[list[xr.DataArray], dict[str, Any]]:
    """Load one measure's yearly layers as float64, and the encoding of the stored ones.

    The years in ``recompute`` are computed from the daily history (``days_over`` measures
    only); the rest are read. Every stored file is checked before any is loaded.

    Raises
    ------
    FileNotFoundError
        If a yearly layer, or a daily file it is recomputed from, is missing.
    ValueError
        If ``recompute`` is not empty for a measure that is not ``days_over_<N>C``.
    """
    threshold = days_over_threshold(measure)
    if recompute and threshold is None:
        msg = f"Only days_over measures can be recomputed from the daily history, not {measure}"
        raise ValueError(msg)

    paths = {}
    for year in years:
        if year in recompute:
            continue
        path = history.raw_annual_results_path("historical", measure, year, "era5")
        if not path.exists():
            msg = f"No {measure} layer for {year}: {path}"
            raise FileNotFoundError(msg)
        paths[year] = path

    layers = []
    # If every year is recomputed, the counts are whole days: plain int16 at source.
    source_encoding: dict[str, Any] = {}
    for year in years:
        if year in paths:
            source = xr.open_dataset(paths[year])["value"]
            if not source_encoding:
                source_encoding = dict(source.encoding)
            layers.append(source.isel(year=0, drop=True).astype("float64").load())
        elif threshold is not None:
            layers.append(days_over_layer_from_daily(history, threshold, year))
    return layers, source_encoding


def counterfactual_annual_main(
    measure: str,
    window: str,
    climate_data_dir: str | Path,
    output_dir: str | Path,
    *,
    days_over_from_daily: str = "",
) -> Path:
    """Write the window mean of one annual measure, and return its path.

    Parameters
    ----------
    measure
        An annual measure in ``annual/raw/historical/``, e.g. ``"mean_temperature"``.
    window
        The window, e.g. ``"1985-1995"``.
    climate_data_dir
        The model root holding the history. Only read.
    output_dir
        The model root to write layout A under.
    days_over_from_daily
        Years (``"<first>-<last>"``) whose ``days_over_<N>C`` layer is computed from the daily
        history instead of read. Ignored for other measures. Empty by default.

    Returns
    -------
    Path
        The new file.

    Raises
    ------
    FileExistsError
        If the output already exists. Nothing is replaced.
    FileNotFoundError
        If a yearly layer (or a daily file it is recomputed from) is missing.
    """
    years = window_years(window)
    recompute = days_over_years(days_over_from_daily, window)
    threshold = days_over_threshold(measure)
    if threshold is None:
        recompute = []

    history = ClimateData(climate_data_dir, read_only=True)
    out_path = ClimateData(output_dir, read_only=True).counterfactual_path(
        "annual", measure, window
    )
    if out_path.exists() or out_path.is_symlink():
        msg = f"Refusing to replace {out_path}"
        raise FileExistsError(msg)

    layers, source_encoding = load_window_layers(history, measure, years, recompute)

    # Same grid in every year, or the sum below would silently drop cells.
    xr.align(*layers, join="exact")
    total = layers[0]
    for layer in layers[1:]:
        total = total + layer
    mean = total / len(layers)  # NaN where any year is NaN

    out = mean.to_dataset(name="value")
    out.attrs = {
        "description": f"Counterfactual baseline: mean of the {len(years)} annual {measure} layers, {window}",
        "window": window,
        "n_years": len(years),
        "source": str(history.raw_annual_results / "historical" / measure),
        "days_over_recomputed_years": ",".join(recompute),
    }
    if recompute:
        out.attrs["days_over_recomputed_from"] = (
            f"{history.daily_results / 'historical' / 'mean_temperature'}, "
            f"with scenario_annual.days_over_transform({threshold})"
        )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    save_xarray(
        out, out_path, counterfactual_annual_encoding(source_encoding), atomic=True
    )
    return out_path


def with_days_over_from_daily[**P, T]() -> Callable[[Callable[P, T]], Callable[P, T]]:
    return click.option(
        "--days-over-from-daily",
        default="",
        help=(
            "Years (FIRST-LAST) whose days_over_<N>C layer is computed from the daily "
            "mean_temperature instead of read. Only days_over measures use it. Empty by default."
        ),
    )


def with_required_output_dir[**P, T]() -> Callable[[Callable[P, T]], Callable[P, T]]:
    return click.option(
        "--output-dir",
        "-o",
        type=click.Path(exists=True, file_okay=False, dir_okay=True),
        required=True,
        help="Model root to write the counterfactual under. No default, by design.",
    )


@click.command()
@clio.with_target_variable(cdc.COUNTERFACTUAL_ANNUAL_MEASURES)
@clio.with_counterfactual_window()
@clio.with_input_directory("climate-data", cdc.MODEL_ROOT)
@with_required_output_dir()
@with_days_over_from_daily()
def counterfactual_annual_task(
    target_variable: str,
    window: str,
    climate_data_dir: str,
    output_dir: str,
    days_over_from_daily: str,
) -> None:
    """Write the window mean of one annual measure."""
    path = counterfactual_annual_main(
        target_variable,
        window,
        climate_data_dir,
        output_dir,
        days_over_from_daily=days_over_from_daily,
    )
    print(f"Wrote {path}")


def counterfactual_annual_jobs(
    measures: list[str],
    window: str,
    output_dir: str | Path,
) -> tuple[list[str], list[str]]:
    """Split the measures into those still to build and those already built."""
    cdata = ClimateData(output_dir, read_only=True)
    to_run = []
    complete = []
    for measure in measures:
        if cdata.counterfactual_path("annual", measure, window).exists():
            complete.append(measure)
        else:
            to_run.append(measure)
    return to_run, complete


@click.command()
@clio.with_target_variable(cdc.COUNTERFACTUAL_ANNUAL_MEASURES, allow_all=True)
@clio.with_counterfactual_window()
@clio.with_input_directory("climate-data", cdc.MODEL_ROOT)
@with_required_output_dir()
@with_days_over_from_daily()
@clio.with_queue()
@clio.with_dry_run()
def counterfactual_annual(
    target_variable: list[str],
    window: str,
    climate_data_dir: str,
    output_dir: str,
    days_over_from_daily: str,
    queue: str,
    dry_run: bool,
) -> None:
    """Build the window mean of every annual measure that does not have one yet."""
    # Fail here, not in every task.
    window_years(window)
    days_over_years(days_over_from_daily, window)

    to_run, complete = counterfactual_annual_jobs(target_variable, window, output_dir)
    print(f"{len(complete)} tasks already done. {len(to_run)} tasks to do.")
    if not to_run:
        return

    task_args: dict[str, Any] = {
        "window": window,
        "climate-data-dir": climate_data_dir,
        "output-dir": output_dir,
    }
    # Leave the key out when empty: an empty value renders a bare flag, which click rejects.
    if days_over_from_daily:
        task_args["days-over-from-daily"] = days_over_from_daily
    run_parallel_maybe_dry_run(
        runner="cdtask generate",
        task_name="counterfactual_annual",
        node_args={"target-variable": to_run},
        task_args=task_args,
        task_resources={
            "queue": queue,
            "cores": 1,
            "memory": "40G",
            "runtime": "60m",
            "project": "proj_rapidresponse",
        },
        log_root=Path(output_dir) / "logs" / "counterfactual_annual",
        max_attempts=1,
        dry_run=dry_run,
    )
