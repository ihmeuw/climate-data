"""Which files `PopulationModelData` reads for each hierarchy name (CLIMATE-36).

`lsae_1578` replaces `lsae_1285` (Tamarugal re-parented in Chile). `lsae_1285` stays
loadable so earlier results remain reproducible. No cluster I/O: the readers are
patched to record the path they were asked for.
"""

from pathlib import Path
from typing import Any

import geopandas as gpd
import pandas as pd
import pytest

from climate_data import constants as cdc
from climate_data.data import PopulationModelData

ROOT = Path("unused-root")
GBD_INPUTS = ROOT / "admin-inputs" / "raking" / "gbd-inputs"


def _record_reads(monkeypatch: pytest.MonkeyPatch, module: Any) -> list[Path]:
    """Patch `module.read_parquet` to record its path and return an empty frame."""
    reads: list[Path] = []

    def fake_read_parquet(path: Path, *args: Any, **kwargs: Any) -> pd.DataFrame:
        reads.append(Path(path))
        return pd.DataFrame({"location_id": [], "parent_id": [], "most_detailed": []})

    monkeypatch.setattr(module, "read_parquet", fake_read_parquet)
    return reads


@pytest.mark.parametrize("hierarchy", ["lsae_1285", "lsae_1578"])
def test_lsae_hierarchy_is_a_pixel_hierarchy(hierarchy: str) -> None:
    assert cdc.HIERARCHY_MAP[hierarchy] == [hierarchy]


@pytest.mark.parametrize("hierarchy", ["lsae_1285", "lsae_1578"])
def test_lsae_raking_shapes_read_the_a2_file(
    monkeypatch: pytest.MonkeyPatch, hierarchy: str
) -> None:
    reads = _record_reads(monkeypatch, gpd)

    PopulationModelData(str(ROOT)).load_raking_shapes(hierarchy)

    assert reads == [GBD_INPUTS / f"shapes_{hierarchy}_a2.parquet"]


@pytest.mark.parametrize("hierarchy", ["lsae_1285", "lsae_1578"])
def test_lsae_subset_hierarchy_reads_its_own_file(
    monkeypatch: pytest.MonkeyPatch, hierarchy: str
) -> None:
    reads = _record_reads(monkeypatch, pd)

    PopulationModelData(str(ROOT)).load_subset_hierarchy(hierarchy)

    assert reads == [GBD_INPUTS / f"hierarchy_{hierarchy}.parquet"]


def test_lsae_1579_is_not_a_pixel_hierarchy() -> None:
    # CLIMATE-46: lsae_1579 has no raked population under admin-inputs, so the aggregate
    # stage can't run on it, and `--hierarchy all` must not pick it up.
    assert "lsae_1579" not in cdc.HIERARCHY_MAP


@pytest.mark.parametrize("method", ["load_raking_shapes", "load_subset_hierarchy"])
def test_lsae_1579_reads_from_gbd_inputs_by_default(
    monkeypatch: pytest.MonkeyPatch, method: str
) -> None:
    gpd_reads = _record_reads(monkeypatch, gpd)
    pd_reads = _record_reads(monkeypatch, pd)

    getattr(PopulationModelData(str(ROOT)), method)("lsae_1579")

    assert [*gpd_reads, *pd_reads] == [
        {
            "load_raking_shapes": GBD_INPUTS / "shapes_lsae_1579_a2.parquet",
            "load_subset_hierarchy": GBD_INPUTS / "hierarchy_lsae_1579.parquet",
        }[method]
    ]


@pytest.mark.parametrize("hierarchy", ["lsae_1579", "gbd_2025"])
def test_gbd_inputs_override_moves_hierarchy_reads(
    monkeypatch: pytest.MonkeyPatch, hierarchy: str
) -> None:
    # CLIMATE-46: lsae_1579's files are staged outside the population model until Ryan
    # moves them, so the directory holding `gbd-inputs` files can be named explicitly.
    staged = Path("staged")
    reads = _record_reads(monkeypatch, pd)

    PopulationModelData(str(ROOT), gbd_inputs=staged).load_subset_hierarchy(hierarchy)

    assert reads == [staged / f"hierarchy_{hierarchy}.parquet"]


def test_gbd_inputs_override_moves_lsae_shape_reads(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    staged = Path("staged")
    reads = _record_reads(monkeypatch, gpd)

    PopulationModelData(str(ROOT), gbd_inputs=staged).load_raking_shapes("lsae_1579")

    assert reads == [staged / "shapes_lsae_1579_a2.parquet"]


def test_gbd_inputs_override_leaves_gbd_shapes_alone(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # GBD shapes and populations live in the raking directory itself, not gbd-inputs.
    gpd_reads = _record_reads(monkeypatch, gpd)
    pd_reads: list[Path] = []

    def fake_population(path: Path, *args: object, **kwargs: object) -> pd.DataFrame:
        pd_reads.append(Path(path))
        return pd.DataFrame(
            {
                "location_id": [],
                "location_name": [],
                "most_detailed": [],
                "parent_id": [],
                "year_id": [],
            }
        )

    monkeypatch.setattr(pd, "read_parquet", fake_population)

    PopulationModelData(str(ROOT), gbd_inputs=Path("staged")).load_raking_shapes(
        "gbd_2025"
    )

    raking = ROOT / "admin-inputs" / "raking"
    assert gpd_reads == [raking / "shapes_gbd_2025.parquet"]
    assert pd_reads == [raking / "population_gbd_2025.parquet"]


def test_unknown_hierarchy_still_raises() -> None:
    pm_data = PopulationModelData(str(ROOT))
    with pytest.raises(ValueError, match="Unknown pixel hierarchy"):
        pm_data.load_raking_shapes("lsae_9999")
    with pytest.raises(ValueError, match="Unknown admin hierarchy"):
        pm_data.load_subset_hierarchy("lsae_9999")
