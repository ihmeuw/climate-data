"""Data layer for the CLIMATE-46 counterfactual baseline: windows, paths and links.

Layout A holds the real files beside ``historical`` (never inside it: ``generate/draws.py``
globs every file in ``annual/raw/historical/``). Layout B is a directory of relative links to
them, as built by hand on 10Nov2026. No cluster I/O: every test works under ``tmp_path``.
"""

from pathlib import Path

import pytest

from climate_data import constants as cdc
from climate_data.data import ClimateData, window_dir_name, window_years

WINDOW = "1985-1995"


def test_default_window_is_the_agreed_one() -> None:
    assert cdc.COUNTERFACTUAL_WINDOW == WINDOW


def test_window_years_are_the_inclusive_range_as_strings() -> None:
    years = window_years(WINDOW)

    assert years == list(map(str, range(1985, 1996)))


def test_a_one_year_window_is_allowed() -> None:
    assert window_years("1990-1990") == ["1990"]


@pytest.mark.parametrize(
    "window",
    [
        "1985_1995",  # the layout-B directory form, not a window
        "1985",
        "1995-1985",  # reversed
        "85-95",
        "1985-1995-2000",
        "abcd-efgh",
        " 1985-1995",
    ],
)
def test_malformed_windows_raise(window: str) -> None:
    with pytest.raises(ValueError, match="window"):
        window_years(window)


@pytest.mark.parametrize("window", ["1940-1950", "2015-2025"])
def test_windows_outside_the_history_raise(window: str) -> None:
    with pytest.raises(ValueError, match="HISTORY_YEARS"):
        window_years(window)


def test_window_dir_name_uses_underscores() -> None:
    assert window_dir_name(WINDOW) == "1985_1995"


def test_window_dir_name_validates_the_window() -> None:
    with pytest.raises(ValueError, match="window"):
        window_dir_name("1995-1985")


@pytest.mark.parametrize(
    ("product", "name", "relative"),
    [
        (
            "annual",
            "mean_temperature",
            "results/annual/raw/counterfactual/mean_temperature/1985-1995_era5.nc",
        ),
        (
            "monthly",
            "total_precipitation",
            "results/monthly/raw/counterfactual/total_precipitation/1985-1995_era5.nc",
        ),
        (
            "daily",
            "wind_speed",
            "results/daily/counterfactual/wind_speed/1985-1995.nc",
        ),
    ],
)
def test_counterfactual_path_is_layout_a(
    tmp_path: Path, product: str, name: str, relative: str
) -> None:
    cd = ClimateData(tmp_path)

    assert cd.counterfactual_path(product, name, WINDOW) == tmp_path / relative


def test_counterfactual_files_never_land_in_historical(tmp_path: Path) -> None:
    cd = ClimateData(tmp_path)
    historical = cd.raw_annual_results / "historical"

    for product in cdc.COUNTERFACTUAL_PRODUCTS:
        path = cd.counterfactual_path(product, "mean_temperature", WINDOW)
        assert historical not in path.parents


@pytest.mark.parametrize("product", ["annual", "monthly", "daily"])
def test_reference_window_path_is_layout_b(tmp_path: Path, product: str) -> None:
    cd = ClimateData(tmp_path)

    assert cd.reference_window_path(product, "mean_temperature", WINDOW) == (
        tmp_path
        / "results/reference_window/1985_1995"
        / product
        / "mean_temperature.nc"
    )


def test_unknown_product_raises(tmp_path: Path) -> None:
    cd = ClimateData(tmp_path)

    with pytest.raises(ValueError, match="product"):
        cd.counterfactual_path("weekly", "mean_temperature", WINDOW)
    with pytest.raises(ValueError, match="product"):
        cd.reference_window_path("weekly", "mean_temperature", WINDOW)


def test_counterfactual_aggregates_root(tmp_path: Path) -> None:
    cd = ClimateData(tmp_path)

    assert cd.counterfactual_aggregates_root(WINDOW) == (
        tmp_path / "results/counterfactual-aggregates/1985-1995"
    )


def _write_layout_a(cd: ClimateData, product: str, name: str) -> Path:
    """Create a layout-A file to link to, and return its path."""
    path = cd.counterfactual_path(product, name, WINDOW)
    path.parent.mkdir(parents=True)
    path.write_text("data")
    return path


@pytest.mark.parametrize(
    ("product", "name", "target"),
    [
        # The exact link text the 10Nov2026 sandbox wrote by hand.
        (
            "annual",
            "days_over_24C",
            "../../../annual/raw/counterfactual/days_over_24C/1985-1995_era5.nc",
        ),
        (
            "daily",
            "max_temperature",
            "../../../daily/counterfactual/max_temperature/1985-1995.nc",
        ),
        (
            "monthly",
            "relative_humidity",
            "../../../monthly/raw/counterfactual/relative_humidity/1985-1995_era5.nc",
        ),
    ],
)
def test_link_reference_window_writes_a_relative_link(
    tmp_path: Path, product: str, name: str, target: str
) -> None:
    cd = ClimateData(tmp_path)
    source = _write_layout_a(cd, product, name)

    link = cd.link_reference_window(product, name, WINDOW)

    assert link == cd.reference_window_path(product, name, WINDOW)
    assert link.is_symlink()
    assert str(link.readlink()) == target
    assert link.resolve() == source.resolve()


def test_link_reference_window_survives_moving_the_root(tmp_path: Path) -> None:
    cd = ClimateData(tmp_path / "a")
    _write_layout_a(cd, "annual", "mean_temperature")
    cd.link_reference_window("annual", "mean_temperature", WINDOW)

    (tmp_path / "a").rename(tmp_path / "b")

    moved = ClimateData(tmp_path / "b", read_only=True)
    assert (
        moved.reference_window_path("annual", "mean_temperature", WINDOW).read_text()
        == "data"
    )


def test_link_reference_window_refuses_to_replace_a_link(tmp_path: Path) -> None:
    cd = ClimateData(tmp_path)
    _write_layout_a(cd, "annual", "mean_temperature")
    link = cd.reference_window_path("annual", "mean_temperature", WINDOW)
    link.parent.mkdir(parents=True)
    link.symlink_to("somewhere-else.nc")

    with pytest.raises(FileExistsError):
        cd.link_reference_window("annual", "mean_temperature", WINDOW)
    assert str(link.readlink()) == "somewhere-else.nc"


def test_link_reference_window_refuses_to_replace_a_broken_link(tmp_path: Path) -> None:
    cd = ClimateData(tmp_path)
    _write_layout_a(cd, "annual", "mean_temperature")
    link = cd.reference_window_path("annual", "mean_temperature", WINDOW)
    link.parent.mkdir(parents=True)
    link.symlink_to("does-not-exist.nc")

    with pytest.raises(FileExistsError):
        cd.link_reference_window("annual", "mean_temperature", WINDOW)


def test_link_reference_window_refuses_to_replace_a_file(tmp_path: Path) -> None:
    cd = ClimateData(tmp_path)
    _write_layout_a(cd, "annual", "mean_temperature")
    link = cd.reference_window_path("annual", "mean_temperature", WINDOW)
    link.parent.mkdir(parents=True)
    link.write_text("real file")

    with pytest.raises(FileExistsError):
        cd.link_reference_window("annual", "mean_temperature", WINDOW)
    assert link.read_text() == "real file"


def test_link_reference_window_needs_the_layout_a_file(tmp_path: Path) -> None:
    cd = ClimateData(tmp_path)

    with pytest.raises(FileNotFoundError):
        cd.link_reference_window("annual", "mean_temperature", WINDOW)
    assert not cd.reference_window_path("annual", "mean_temperature", WINDOW).exists()


def test_link_reference_window_refuses_when_read_only(tmp_path: Path) -> None:
    _write_layout_a(ClimateData(tmp_path), "annual", "mean_temperature")
    cd = ClimateData(tmp_path, read_only=True)

    with pytest.raises(ValueError, match="read-only"):
        cd.link_reference_window("annual", "mean_temperature", WINDOW)
