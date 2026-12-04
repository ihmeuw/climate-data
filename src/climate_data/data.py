"""
Climate Data Management
-----------------------

This module provides a class for managing the climate data used in the project. It includes methods for
loading and saving data, as well as for accessing the various directories where data is stored. This
abstraction allows for easy access to the data and ensures that all data is stored in a consistent
and organized manner. It also provides a central location for managing the data, which makes it easier
to update and maintain the path structure of the data as needed.

This module generally does not load or process data itself, though some exceptions are made for metadata
which is generally loaded and cached on disk.

The main classes are:
- PopulationModelData: Handles data from the gridded population modeling pipeline.
    This includes population estimates and projections as well as the location hierarchies
    for the population data. This class provides read-only access to the data.
- ClimateData: Handles gridded climate data from the climate downscaling pipeline.
    This includes climate data for different scenarios and measures. This class
    provides read and write access to the data.
- ClimateAggregateData: Handles the output data structure for climate aggregates.
    This includes raw results at the block level, final results at the measure level,
    and versioned results for different pipeline versions. This class provides both
    read and write access to the data.
"""

import os
import re
from collections.abc import Callable, Collection
from pathlib import Path
from typing import Any, cast

import geopandas as gpd
import pandas as pd
import rasterra as rt
import xarray as xr
import yaml
from rra_tools.shell_tools import mkdir, touch

from climate_data import constants as cdc


class PopulationModelData:
    """Handles population data and location hierarchies.

    This class manages:
    1. Population projections at different time points
    2. Location hierarchies (GBD, LSAE, etc.)
    3. Spatial data for aggregation

    The population data is used as weights when aggregating climate data
    to different location hierarchies.
    """

    def __init__(
        self,
        root: str | Path = cdc.POPULATION_MODEL_ROOT,
        *,
        gbd_inputs: str | Path | None = None,
    ) -> None:
        """Initialize the population model data manager.

        Parameters
        ----------
        root : str | Path
            Path to the population model root directory
        gbd_inputs : str | Path | None
            Directory holding the ``hierarchy_<h>.parquet`` files and the LSAE
            ``shapes_<h>_a2.parquet`` files. ``None`` (the default) means the population
            model's own ``admin-inputs/raking/gbd-inputs``. Set it to read hierarchy files
            staged elsewhere, as ``lsae_1579``'s are for CLIMATE-46. ``load_gbd_input_shapes``
            reads GBD shapes from it too; ``load_raking_shapes`` and the populations always
            read the raking directory itself.
        """
        self._root = Path(root)
        self._gbd_inputs = None if gbd_inputs is None else Path(gbd_inputs)

    @property
    def root(self) -> Path:
        """Get the root directory for population model data."""
        return self._root

    @property
    def results(self) -> Path:
        """Get the directory containing current model results."""
        return Path(self.root, "results") / "current"

    @property
    def model_spec_path(self) -> Path:
        """Get the path to the model specification file."""
        return self.results / "specification.yaml"

    def load_model_spec(self) -> dict[str, Any]:
        """Load the model specification file.

        Returns
        -------
        dict
            The model specification containing paths and parameters
        """
        return cast(dict[str, Any], yaml.safe_load(self.model_spec_path.read_text()))

    def load_modeling_frame(self) -> gpd.GeoDataFrame:
        """Load the modeling frame containing spatial information.

        The modeling frame is a subdivision of the world into equal-area blocks.
        Each block is assigned a unique key that is used to parallelize
        pipeline steps in both population modeling and in this pipeline's
        aggregation step.

        Returns
        -------
        gpd.GeoDataFrame
            The modeling frame with spatial information and block keys
        """
        model_spec = self.load_model_spec()
        raw_root = Path(model_spec["output_root"])
        model_frame_path = raw_root.parent.parent / "modeling_frame.parquet"
        return gpd.read_parquet(model_frame_path)

    def load_results(self, time_point: str, block_key: str) -> rt.RasterArray:
        """Load population results for a specific time point and block.

        Parameters
        ----------
        time_point
            The time point to load (e.g. "2020q1")
        block_key
            The block key to load (e.g. "B-0021X-0003Y")

        Returns
        -------
        rt.RasterArray
            The population raster data
        """
        model_spec = self.load_model_spec()
        raw_root = Path(model_spec["output_root"])
        path = raw_root / "raked_predictions" / time_point / f"{block_key}.tif"
        return rt.load_raster(path)

    @property
    def raking_data(self) -> Path:
        """Get the directory containing data used to rake the population estimates.

        Raking enforces admin-level consistency between gridded population data
        and GBD/FHS population estimates. We'll use these same hierarchies to
        aggregate the climate data.

        """
        return self.root / "admin-inputs" / "raking"

    @property
    def gbd_inputs(self) -> Path:
        """Get the directory holding hierarchy files and LSAE admin2 shapes."""
        if self._gbd_inputs is not None:
            return self._gbd_inputs
        return self.raking_data / "gbd-inputs"

    def load_raking_shapes(
        self,
        full_aggregation_hierarchy: str,
        bounds: tuple[float, float, float, float] | None = None,
    ) -> gpd.GeoDataFrame:
        """Load shapes for a full aggregation hierarchy within given bounds.

        Parameters
        ----------
        full_aggregation_hierarchy
            The full aggregation hierarchy to load (e.g. "gbd_2021")
        bounds
            The bounds to load (xmin, ymin, xmax, ymax). ``None`` (the default)
            loads all shapes for the hierarchy.

        Returns
        -------
        gpd.GeoDataFrame
            The shapes for the given hierarchy and bounds
        """
        if full_aggregation_hierarchy in cdc.GBD_HIERARCHIES:
            shape_path = (
                self.raking_data / f"shapes_{full_aggregation_hierarchy}.parquet"
            )
            gdf = gpd.read_parquet(shape_path, bbox=bounds)

            # We're using population data here instead of a hierarchy because
            # The populations include extra locations we've supplemented that aren't
            # modeled in GBD (e.g. locations with zero population or places that
            # GBD uses population scalars from WPP to model)
            pop_path = (
                self.raking_data / f"population_{full_aggregation_hierarchy}.parquet"
            )
            pop = pd.read_parquet(pop_path)

            keep_cols = ["location_id", "location_name", "most_detailed", "parent_id"]
            keep_mask = (
                (pop.year_id == pop.year_id.max())  # Year doesn't matter
                & (pop.most_detailed == 1)
            )
            out = gdf.merge(pop.loc[keep_mask, keep_cols], on="location_id", how="left")
        elif full_aggregation_hierarchy in cdc.LSAE_HIERARCHIES:
            # This is only a2 geoms, so already most detailed
            shape_path = (
                self.gbd_inputs / f"shapes_{full_aggregation_hierarchy}_a2.parquet"
            )
            out = gpd.read_parquet(shape_path, bbox=bounds)
        else:
            msg = f"Unknown pixel hierarchy: {full_aggregation_hierarchy}"
            raise ValueError(msg)
        return out

    def load_gbd_input_shapes(self, hierarchy: str) -> gpd.GeoDataFrame:
        """Load a location set's shapes from ``gbd_inputs`` (CLIMATE-46).

        GBD sets read ``shapes_<h>.parquet`` and LSAE sets ``shapes_<h>_a2.parquet``, both
        from ``gbd_inputs``, which ``--gbd-inputs-dir`` can override. Unlike
        ``load_raking_shapes``, GBD shapes do not come from the raking directory itself: the
        ``gbd-inputs`` copy of ``shapes_gbd_2025`` has polygons for the full GBD 2025
        most-detailed set (982 on 02Dec2026, against 928 in the raking directory).
        """
        if hierarchy in cdc.GBD_HIERARCHIES:
            path = self.gbd_inputs / f"shapes_{hierarchy}.parquet"
        elif hierarchy in cdc.LSAE_HIERARCHIES:
            path = self.gbd_inputs / f"shapes_{hierarchy}_a2.parquet"
        else:
            msg = f"Unknown location set: {hierarchy}"
            raise ValueError(msg)
        return gpd.read_parquet(path)

    def load_raw_hierarchy(self, hierarchy: str) -> pd.DataFrame:
        """Load ``hierarchy_<h>.parquet`` from ``gbd_inputs`` as stored (CLIMATE-46).

        ``load_subset_hierarchy`` drops the children of the UK UTLA regions, the India
        urban/rural states and New Zealand's Maori split, as the population model's raking
        does. This keeps them: the counterfactual reports every most-detailed location.
        """
        return pd.read_parquet(self.gbd_inputs / f"hierarchy_{hierarchy}.parquet")

    def load_raking_populations(self, hierarchy: str) -> pd.DataFrame:
        path = self.raking_data / f"population_{hierarchy}.parquet"
        return pd.read_parquet(path)

    def load_lsae_mapping_shapes(self, admin_level: int) -> gpd.GeoDataFrame:
        """Load the LSAE mapping shapes for a given admin level.

        Parameters
        ----------
        admin_level
            The admin level to load (0, 1, or 2)

        Returns
        -------
        gpd.GeoDataFrame
            The LSAE mapping shapes for the given admin level
        """
        assert admin_level in [0, 1, 2]
        path = f"/home/j/WORK/11_geospatial/admin_shapefiles/current/lbd_standard_admin_{admin_level}_simplified.shp"
        gdf = (
            gpd.read_file(path)
            .rename(columns={"loc_id": "location_id"})
            .loc[:, ["location_id", "geometry"]]
        )
        return gdf

    def load_subset_hierarchy(self, subset_hierarchy: str) -> pd.DataFrame:
        """Load a subset location hierarchy.

        The subset hierarchy might be equal to the full aggregation hierarchy,
        but it might also be a subset of the full aggregation hierarchy.
        These hierarchies are used to provide different views of aggregated
        climate data.

        Parameters
        ----------
        subset_hierarchy
            The administrative hierarchy to load (e.g. "gbd_2021")

        Returns
        -------
        pd.DataFrame
            The hierarchy data with parent-child relationships
        """
        allowed_hierarchies = [
            *cdc.GBD_HIERARCHIES,
            "fhs_2021",
            "fhs_2023",
            *cdc.LSAE_HIERARCHIES,
        ]
        if subset_hierarchy not in allowed_hierarchies:
            msg = f"Unknown admin hierarchy: {subset_hierarchy}"
            raise ValueError(msg)
        path = self.gbd_inputs / f"hierarchy_{subset_hierarchy}.parquet"
        hierarchy_df = pd.read_parquet(path)
        if subset_hierarchy in cdc.GBD_HIERARCHIES:
            # NOTE: parent-drop list authored for gbd_2021/2023, verified against the
            # gbd_2025 hierarchy (2026-07-14): 39/41 ids are still present, so it is
            # applied to gbd_2025 as well. `4854` (J&K/Ladakh) was reorganized out of
            # gbd_2025 and simply no-ops there; `4919` was a typo for `4619` ("North
            # West England", present in all rounds, whose UTLA children were never
            # being dropped) and is corrected below.
            to_drop_parents = [
                ## FROM POPULATION MODEL RAKING DATA PREP
                # Drop UK UTLAs from these regions
                4618,
                4619,
                4620,
                4621,
                4622,
                4623,
                4624,
                4625,
                4626,
                # Drop the India urban/rural splits from these states
                4841,
                4842,
                4843,
                4844,
                4846,
                4849,
                4850,
                4851,
                4852,
                4853,
                4854,
                4855,
                4856,
                4857,
                4859,
                4860,
                4861,
                4862,
                4863,
                4864,
                4865,
                4867,
                4868,
                4869,
                4870,
                4871,
                4872,
                4873,
                4874,
                4875,
                44538,
                # Drop the Maori/non-Maori split from New Zealand
                72,
            ]
            hierarchy_df = hierarchy_df.loc[
                ~hierarchy_df["parent_id"].isin(to_drop_parents)
            ]
            hierarchy_df.loc[
                hierarchy_df["location_id"].isin(to_drop_parents), "most_detailed"
            ] = 1

        return hierarchy_df


def gcm_member_id(source: str, variant: str) -> str:
    """The `<source>_<variant>` key identifying one CMIP6 ensemble member.

    Both halves are load-bearing. A CMIP6 `member_id` is only unique *within* a source --
    `r1i1p1f1` is shared by 24 of the 22 extracted sources in ssp126 and 30 in ssp585 --
    so a filename keyed on the variant alone collides across models. Defined once here
    because `extract_cmip6_main` writes these paths and `ClimateData.get_gcms` reads them;
    when they disagreed, the extract wrote `pr_ssp126_r1i1p1f1.nc` for every source, each
    overwriting the last, and the generate stage looked for a name nothing had written.
    """
    return f"{source}_{variant}"


_WINDOW_PATTERN = re.compile(r"(\d{4})-(\d{4})")


def window_years(window: str) -> list[str]:
    """The history years a counterfactual window covers, as strings (CLIMATE-46).

    Parameters
    ----------
    window
        ``"<first>-<last>"``, inclusive, e.g. ``"1985-1995"``.

    Returns
    -------
    list[str]
        Every year from first to last, e.g. ``["1985", ..., "1995"]``.

    Raises
    ------
    ValueError
        If the window is malformed, reversed, or reaches outside ``HISTORY_YEARS``.
    """
    match = _WINDOW_PATTERN.fullmatch(window)
    if match is None:
        msg = f"A window is '<first>-<last>', e.g. '1985-1995'; got {window!r}"
        raise ValueError(msg)
    first, last = int(match.group(1)), int(match.group(2))
    if first > last:
        msg = f"A window's first year must not be after its last; got {window!r}"
        raise ValueError(msg)
    years: list[str] = []
    for year in range(first, last + 1):
        years.append(str(year))
    outside = sorted(set(years) - set(cdc.HISTORY_YEARS))
    if outside:
        msg = (
            f"Window {window!r} reaches outside HISTORY_YEARS "
            f"({cdc.HISTORY_YEARS[0]}-{cdc.HISTORY_YEARS[-1]}): {outside}"
        )
        raise ValueError(msg)
    return years


def window_dir_name(window: str) -> str:
    """The directory name for a window in layout B: ``"1985-1995"`` -> ``"1985_1995"``."""
    years = window_years(window)
    return f"{years[0]}_{years[-1]}"


class ClimateData:
    """Class for managing the climate data used in the project."""

    def __init__(
        self,
        root: str | Path = cdc.MODEL_ROOT,
        *,
        read_only: bool = False,
    ) -> None:
        self._root = Path(root)
        self._credentials_root = self._root / "credentials"
        self._read_only = read_only
        if not read_only:
            self._create_model_root()

    def _create_model_root(self) -> None:
        mkdir(self.root, exist_ok=True)
        mkdir(self.credentials_root, exist_ok=True)

        mkdir(self.extracted_data, exist_ok=True)
        mkdir(self.extracted_era5, exist_ok=True)
        mkdir(self.extracted_cmip6, exist_ok=True)
        mkdir(self.ncei_climate_stations, exist_ok=True)
        mkdir(self.open_topography_elevation, exist_ok=True)
        mkdir(self.rub_local_climate_zones, exist_ok=True)

        mkdir(self.downscale_model, exist_ok=True)
        mkdir(self.predictors, exist_ok=True)
        mkdir(self.training_data, exist_ok=True)

        mkdir(self.results, exist_ok=True)
        mkdir(self.results_metadata, exist_ok=True)
        mkdir(self.daily_results, exist_ok=True)
        mkdir(self.raw_daily_results, exist_ok=True)
        mkdir(self.annual_results, exist_ok=True)
        mkdir(self.raw_annual_results, exist_ok=True)

    @property
    def root(self) -> Path:
        return self._root

    @property
    def credentials_root(self) -> Path:
        return self._credentials_root

    ##################
    # Extracted data #
    ##################

    @property
    def extracted_data(self) -> Path:
        return self.root / "extracted_data"

    @property
    def extracted_era5(self) -> Path:
        return self.extracted_data / "era5"

    def extracted_era5_path(
        self, dataset: str, variable: str, year: int | str, month: str
    ) -> Path:
        return self.extracted_era5 / f"{dataset}_{variable}_{year}_{month}.nc"

    @property
    def extracted_cmip6(self) -> Path:
        return self.extracted_data / "cmip6"

    def load_koppen_geiger_model_inclusion(
        self, *, return_full_criteria: bool = False
    ) -> pd.DataFrame:
        meta_path = self.extracted_cmip6 / "koppen_geiger_model_inclusion.parquet"

        if not meta_path.exists():
            df = pd.read_html(
                "https://www.nature.com/articles/s41597-023-02549-6/tables/3"
            )[0]
            df.columns = [
                "source_id",
                "member_count",
                "mean_trend",
                "std_dev_trend",
                "transient_climate_response",
                "equilibrium_climate_sensitivity",
                "included_raw",
            ]
            df["included"] = df["included_raw"].apply({"Yes": True, "No": False}.get)
            save_parquet(df, meta_path)

        df = pd.read_parquet(meta_path)
        if return_full_criteria:
            return df
        return df[["source_id", "included"]]

    def load_cmip6_metadata(self) -> pd.DataFrame:
        meta_path = self.extracted_cmip6 / "cmip6-metadata.parquet"

        if not meta_path.exists():
            external_path = "https://storage.googleapis.com/cmip6/cmip6-zarr-consolidated-stores.csv"
            meta = pd.read_csv(external_path)
            save_parquet(meta, meta_path)

        return pd.read_parquet(meta_path)

    def extracted_cmip6_path(
        self,
        variable: str,
        experiment: str,
        gcm_member: str,
    ) -> Path:
        return self.extracted_cmip6 / f"{variable}_{experiment}_{gcm_member}.nc"

    def get_gcms(
        self,
        source_variables: Collection[str],
    ) -> list[str]:
        inclusion_meta = self.load_scenario_inclusion_metadata()[source_variables]
        inclusion_meta = inclusion_meta[inclusion_meta.all(axis=1)]
        gcms = []
        for model, variant in inclusion_meta.index.tolist():
            gcms.append(gcm_member_id(model, variant))
        return gcms

    @property
    def ncei_climate_stations(self) -> Path:
        return self.extracted_data / "ncei_climate_stations"

    def save_ncei_climate_stations(self, df: pd.DataFrame, year: int | str) -> None:
        if self._read_only:
            msg = "Cannot save NCEI climate stations to read-only data"
            raise ValueError(msg)
        path = self.ncei_climate_stations / f"{year}.parquet"
        save_parquet(df, path)

    def load_ncei_climate_stations(self, year: int | str) -> pd.DataFrame:
        return pd.read_parquet(self.ncei_climate_stations / f"{year}.parquet")

    @property
    def open_topography_elevation(self) -> Path:
        return self.extracted_data / "open_topography_elevation"

    @property
    def rub_local_climate_zones(self) -> Path:
        return self.extracted_data / "rub_local_climate_zones"

    ###################
    # Downscale model #
    ###################

    @property
    def downscale_model(self) -> Path:
        return self.root / "downscale_model"

    @property
    def predictors(self) -> Path:
        return self.downscale_model / "predictors"

    def save_predictor(
        self,
        predictor: rt.RasterArray,
        name: str,
        lat_start: int,
        lon_start: int,
    ) -> None:
        if self._read_only:
            msg = "Cannot save predictors to read-only data"
            raise ValueError(msg)
        path = self.predictors / f"{name}_{lat_start}_{lon_start}.tif"
        save_raster(predictor, path)

    def load_predictor(self, name: str) -> rt.RasterArray:
        paths = list(self.predictors.glob(f"{name}_*.tif"))
        return rt.load_mf_raster(paths)

    @property
    def training_data(self) -> Path:
        return self.downscale_model / "training_data"

    def save_training_data(self, df: pd.DataFrame, year: int | str) -> None:
        if self._read_only:
            msg = "Cannot save training data to read-only data"
            raise ValueError(msg)
        path = self.training_data / f"{year}.parquet"
        save_parquet(df, path)

    def load_training_data(self, year: int | str) -> pd.DataFrame:
        return pd.read_parquet(self.training_data / f"{year}.parquet")

    ###########
    # Results #
    ###########

    @property
    def results(self) -> Path:
        return self.root / "results"

    @property
    def results_metadata(self) -> Path:
        return self.results / "metadata"

    def save_scenario_metadata(self, df: pd.DataFrame) -> None:
        if self._read_only:
            msg = "Cannot save scenario metadata to read-only data"
            raise ValueError(msg)
        path = self.results_metadata / "scenario_metadata.parquet"
        save_parquet(df, path)

    def load_scenario_metadata(self) -> pd.DataFrame:
        path = self.results_metadata / "scenario_metadata.parquet"
        return pd.read_parquet(path)

    def save_scenario_inclusion_metadata(self, df: pd.DataFrame) -> None:
        if self._read_only:
            msg = "Cannot save scenario inclusion metadata to read-only data"
            raise ValueError(msg)
        # Need to save to our scripts directory for doc building
        scripts_root = Path(__file__).parent.parent.parent / "scripts"
        for root_dir in [self.results_metadata, scripts_root]:
            path = root_dir / "scenario_inclusion_metadata.parquet"
            save_parquet(df, path)

    def load_scenario_inclusion_metadata(self) -> pd.DataFrame:
        path = self.results_metadata / "scenario_inclusion_metadata.parquet"
        return pd.read_parquet(path)

    @property
    def daily_results(self) -> Path:
        return self.results / "daily"

    @property
    def raw_daily_results(self) -> Path:
        # NOTE: temporarily points at erf-scratch instead of self.daily_results / "raw".
        # This ignores self.root, so *any* ClimateData -- including one built on a tmp or
        # scratch root -- creates and writes here, because _create_model_root mkdirs it
        # unless read_only=True. That is why tests/conftest.py has to patch
        # cdc.AGGREGATE_ROOT to keep the suite hermetic; without it six tests fail on CI
        # runners while passing on the cluster, where the directory already exists.
        # If the redirect is still wanted it should be an explicit constructor argument
        # rather than an unconditional override.
        return cdc.AGGREGATE_ROOT / "erf-scratch"

    def raw_daily_results_path(
        self,
        scenario: str,
        variable: str,
        year: int | str,
        gcm_member: str,
    ) -> Path:
        return self.raw_daily_results / scenario / variable / f"{year}_{gcm_member}.nc"

    def save_raw_daily_results(
        self,
        results_ds: xr.Dataset,
        scenario: str,
        variable: str,
        year: int | str,
        gcm_member: str,
        encoding_kwargs: dict[str, Any],
    ) -> None:
        if self._read_only:
            msg = "Cannot save raw daily results to read-only data"
            raise ValueError(msg)
        path = self.raw_daily_results_path(scenario, variable, year, gcm_member)
        mkdir(path.parent, exist_ok=True, parents=True)
        save_xarray(results_ds, path, encoding_kwargs)

    def load_raw_daily_results(
        self,
        scenario: str,
        variable: str,
        year: int | str,
        gcm_member: str,
    ) -> xr.Dataset:
        path = self.raw_daily_results_path(scenario, variable, year, gcm_member)
        return xr.open_dataset(path)

    def daily_results_path(
        self,
        scenario: str,
        variable: str,
        year: int | str,
    ) -> Path:
        return self.daily_results / scenario / variable / f"{year}.nc"

    def save_daily_results(
        self,
        results_ds: xr.Dataset,
        scenario: str,
        variable: str,
        year: int | str,
        encoding_kwargs: dict[str, Any],
    ) -> None:
        if self._read_only:
            msg = "Cannot save daily results to read-only data"
            raise ValueError(msg)
        path = self.daily_results_path(scenario, variable, year)
        mkdir(path.parent, exist_ok=True, parents=True)
        save_xarray(results_ds, path, encoding_kwargs)

    def load_daily_results(
        self,
        scenario: str,
        variable: str,
        year: int | str,
    ) -> xr.Dataset:
        results_path = self.daily_results_path(scenario, variable, year)
        return xr.open_dataset(results_path)

    @property
    def annual_results(self) -> Path:
        return self.results / "annual"

    @property
    def raw_annual_results(self) -> Path:
        return self.annual_results / "raw"

    def raw_annual_results_path(
        self,
        scenario: str,
        variable: str,
        year: int | str,
        gcm_member: str,
    ) -> Path:
        return self.raw_annual_results / scenario / variable / f"{year}_{gcm_member}.nc"

    @staticmethod
    def combine_raw_annual(paths: list[Path]) -> xr.Dataset:
        """Open and combine raw annual ``.nc`` files into one dataset, sorted by year."""
        return xr.open_mfdataset(paths, combine="by_coords").sortby("year").compute()

    def load_raw_annual_mfdataset(
        self,
        scenario: str,
        variable: str,
        gcm_member: str | None = None,
    ) -> xr.Dataset:
        """Glob and combine all raw annual results for a scenario/variable.

        Pass ``gcm_member`` to restrict to a single member's files; otherwise every
        ``.nc`` under the scenario/variable directory is combined.
        """
        pattern = f"*{gcm_member}.nc" if gcm_member is not None else "*.nc"
        paths = sorted((self.raw_annual_results / scenario / variable).glob(pattern))
        return self.combine_raw_annual(paths)

    def save_raw_annual_results(
        self,
        results_ds: xr.Dataset,
        scenario: str,
        variable: str,
        year: int | str,
        gcm_member: str,
        encoding_kwargs: dict[str, Any],
    ) -> None:
        if self._read_only:
            msg = "Cannot save raw annual results to read-only data"
            raise ValueError(msg)
        path = self.raw_annual_results_path(scenario, variable, year, gcm_member)
        mkdir(path.parent, exist_ok=True, parents=True)
        save_xarray(results_ds, path, encoding_kwargs)

    @property
    def compiled_annual_results(self) -> Path:
        return self.raw_annual_results / "compiled"

    def compiled_annual_results_path(
        self,
        scenario: str,
        variable: str,
        gcm_member: str,
    ) -> Path:
        return self.compiled_annual_results / scenario / variable / f"{gcm_member}.nc"

    def list_gcm_members(self, scenario: str, variable: str) -> list[str]:
        return [
            p.stem
            for p in self.compiled_annual_results_path(
                scenario, variable, ""
            ).parent.glob("*.nc")
        ]

    def save_compiled_annual_results(
        self,
        results_ds: xr.Dataset,
        scenario: str,
        variable: str,
        gcm_member: str,
        encoding_kwargs: dict[str, Any],
    ) -> None:
        if self._read_only:
            msg = "Cannot save compiled annual results to read-only data"
            raise ValueError(msg)
        path = self.compiled_annual_results_path(scenario, variable, gcm_member)
        mkdir(path.parent, exist_ok=True, parents=True)
        save_xarray(results_ds, path, encoding_kwargs)

    def load_compiled_annual_results(
        self,
        scenario: str,
        variable: str,
        gcm_member: str,
    ) -> xr.Dataset:
        path = self.compiled_annual_results_path(scenario, variable, gcm_member)
        return xr.open_dataset(path)

    def annual_results_path(
        self,
        scenario: str,
        variable: str,
        draw: int | str,
    ) -> Path:
        return self.annual_results / scenario / variable / f"{draw:0>3}.nc"

    def link_annual_draw(
        self,
        draw: int | str,
        scenario: str,
        variable: str,
        gcm_member: str,
    ) -> None:
        if self._read_only:
            msg = "Cannot link annual draw to read-only data"
            raise ValueError(msg)
        source_path = self.compiled_annual_results_path(scenario, variable, gcm_member)
        dest_path = self.annual_results_path(scenario, variable, draw)
        mkdir(dest_path.parent, exist_ok=True, parents=True)
        if dest_path.exists():
            dest_path.unlink()
        dest_path.symlink_to(source_path)

    def draw_results_path(self, scenario: str, measure: str, draw: str) -> Path:
        """Get the path to annual results for a specific scenario, measure, and draw.

        Parameters
        ----------
        scenario
            The climate scenario (e.g. "ssp126")
        measure
            The climate measure (e.g. "mean_temperature")
        draw
            The draw of the climate data to load (e.g. "000")

        Returns
        -------
        Path
            The path to the results file
        """
        return self.annual_results / scenario / measure / f"{draw}.nc"

    def load_draw_results(self, scenario: str, measure: str, draw: str) -> xr.Dataset:
        """Load annual climate results for a specific scenario, measure, and draw.

        Parameters
        ----------
        scenario
            The climate scenario (e.g. "ssp126")
        measure
            The climate measure (e.g. "mean_temperature")
        draw
            The draw of the climate data to load (e.g. "000")

        Returns
        -------
        xr.Dataset
            The climate data in xarray format
        """
        path = self.annual_results_path(scenario, measure, draw)
        ds = xr.open_dataset(path, decode_coords="all")
        # The rioxarray accessor is untyped, so write_crs erases the Dataset type.
        return cast(xr.Dataset, ds.rio.write_crs("EPSG:4326"))

    ##################
    # Counterfactual #
    ##################
    # CLIMATE-46. Layout A holds the real files beside `historical`, never inside it:
    # generate/draws.py globs every file in annual/raw/historical/ into the forecast
    # draws. Layout B (`reference_window/`) is a directory of relative links to them.

    @staticmethod
    def _check_counterfactual_product(product: str) -> None:
        if product not in cdc.COUNTERFACTUAL_PRODUCTS:
            msg = (
                f"Unknown counterfactual product {product!r}; "
                f"expected one of {cdc.COUNTERFACTUAL_PRODUCTS}"
            )
            raise ValueError(msg)

    def counterfactual_path(self, product: str, name: str, window: str) -> Path:
        """Get the layout-A path of one gridded counterfactual file.

        Parameters
        ----------
        product
            ``"annual"``, ``"monthly"`` or ``"daily"``.
        name
            The annual measure, or the monthly or daily variable.
        window
            The window, e.g. ``"1985-1995"``.

        Returns
        -------
        Path
            ``results/<annual|monthly>/raw/counterfactual/<name>/<window>_era5.nc``, or
            ``results/daily/counterfactual/<name>/<window>.nc``.
        """
        self._check_counterfactual_product(product)
        window_years(window)
        if product == "daily":
            return self.daily_results / "counterfactual" / name / f"{window}.nc"
        return (
            self.results
            / product
            / "raw"
            / "counterfactual"
            / name
            / f"{window}_era5.nc"
        )

    def reference_window_path(self, product: str, name: str, window: str) -> Path:
        """Get the layout-B path of one gridded counterfactual file.

        Returns
        -------
        Path
            ``results/reference_window/<window with _>/<product>/<name>.nc``.
        """
        self._check_counterfactual_product(product)
        return (
            self.results
            / "reference_window"
            / window_dir_name(window)
            / product
            / f"{name}.nc"
        )

    def link_reference_window(self, product: str, name: str, window: str) -> Path:
        """Link a layout-B name to its layout-A file, with a relative link.

        Refuses to replace anything already at the layout-B name, including a broken link.

        Returns
        -------
        Path
            The new link.

        Raises
        ------
        ValueError
            If this ``ClimateData`` is read-only.
        FileNotFoundError
            If the layout-A file does not exist.
        FileExistsError
            If something already exists at the layout-B name.
        """
        if self._read_only:
            msg = "Cannot link a reference window in read-only data"
            raise ValueError(msg)
        source = self.counterfactual_path(product, name, window)
        if not source.is_file():
            msg = f"No layout-A file to link to: {source}"
            raise FileNotFoundError(msg)
        link = self.reference_window_path(product, name, window)
        if link.is_symlink() or link.exists():
            msg = f"Refusing to replace {link}"
            raise FileExistsError(msg)
        mkdir(link.parent, exist_ok=True, parents=True)
        link.symlink_to(os.path.relpath(source, link.parent))
        return link

    def counterfactual_aggregates_root(self, window: str) -> Path:
        """Get the root of one window's counterfactual aggregates.

        Below it: ``<location set>/<weighting>/``.
        """
        window_years(window)
        return self.results / "counterfactual-aggregates" / window


class ClimateAggregateData:
    """Manages the output data structure for climate aggregates.

    This class manages the file organization and paths for:
    1. Reading and writing raw results at block level
    2. Reading and writing final results at measure and scenario level
    3. Versioning of results
    """

    def __init__(
        self,
        root: str | Path = cdc.AGGREGATE_ROOT,
        *,
        read_only: bool = False,
    ) -> None:
        """Initialize the climate aggregate data manager.

        Parameters
        ----------
        root
            Path to the model root directory
        read_only
            If ``True``, do not create the root or logs directories. Use this for
            path construction and reads (including dry runs), so merely building a
            manager never writes to shared storage.
        """
        self._root = Path(root)
        self._read_only = read_only
        if not read_only:
            self._create_model_root()

    def _create_model_root(self) -> None:
        """Create the model root directory and logs directory."""
        mkdir(self.root, exist_ok=True)
        mkdir(self.logs, exist_ok=True)

    @property
    def root(self) -> Path:
        """Get the root directory for model data."""
        return self._root

    @property
    def logs(self) -> Path:
        """Get the directory for log files."""
        return self.root / "logs"

    def log_dir(self, step_name: str) -> Path:
        """Get the directory for logs from a specific pipeline step.

        Parameters
        ----------
        step_name
            The name of the pipeline step

        Returns
        -------
        Path
            The directory for step-specific logs
        """
        return self.logs / step_name

    def person_days_path(self, block_key: str, scenario: str, gcm_member: str) -> Path:
        """Path to a raw per-block person-days file.

        Different GBD vintages (gbd_2021/2023/2025, which have different location
        sets) are kept apart by the versioned root (``<output_dir>/<hierarchy>``,
        e.g. ``.../aggregates/gbd_2023``), mirroring the aggregate stage's
        ``version_root`` convention -- not by a segment in this path. The special
        runners build that root by appending ``hierarchy`` to ``output_dir``.
        """
        return (
            self.root
            / "erf-scratch"
            / "person-days"
            / block_key
            / f"{scenario}_{gcm_member}.parquet"
        )

    def load_person_days(
        self, block_key: str, scenario: str, gcm_member: str
    ) -> pd.DataFrame:
        """Load a raw per-block person-days file."""
        return pd.read_parquet(self.person_days_path(block_key, scenario, gcm_member))

    def compiled_person_days_path(
        self, subset_hierarchy: str, scenario: str, gcm_member: str
    ) -> Path:
        """Path to a compiled (hierarchy-aggregated) person-days file."""
        return (
            self.root
            / "erf-scratch"
            / "compiled-person-days"
            / subset_hierarchy
            / f"{scenario}_{gcm_member}.parquet"
        )

    def version_root(self, version: str) -> Path:
        """Get the root directory for a specific version.

        Parameters
        ----------
        version
            The version identifier

        Returns
        -------
        Path
            The directory for version-specific data
        """
        return self.root / version

    def raw_results_root(self, version: str) -> Path:
        """Get the directory for raw results (block-level).

        Parameters
        ----------
        version
            The version identifier

        Returns
        -------
        Path
            The directory for raw results
        """
        return self.version_root(version) / "raw-results"

    def raw_results_path(
        self, version: str, hierarchy: str, block_key: str, draw: str
    ) -> Path:
        """Get the path to raw results for a specific hierarchy, block, and draw.

        Parameters
        ----------
        version
            The version identifier
        hierarchy
            The location hierarchy
        block_key
            The block key
        draw
            The draw of the climate data (e.g. "000")

        Returns
        -------
        Path
            The path to the raw results file
        """
        root = self.raw_results_root(version)
        return root / hierarchy / block_key / f"{draw}.parquet"

    def save_raw_results(
        self,
        df: pd.DataFrame,
        version: str,
        hierarchy: str,
        block_key: str,
        draw: str,
    ) -> None:
        """Save raw results for a specific hierarchy, block, and draw.

        Parameters
        ----------
        df
            The results to save
        version
            The version identifier
        hierarchy
            The location hierarchy
        block_key
            The block key
        draw
            The draw of the climate data to save (e.g. "000")
        """
        path = self.raw_results_path(version, hierarchy, block_key, draw)
        mkdir(path.parent, exist_ok=True, parents=True)
        save_parquet(df, path)

    def load_raw_results(
        self,
        version: str,
        hierarchy: str,
        block_key: str,
        draw: str,
        measure: str | None = None,
        scenario: str | None = None,
    ) -> pd.DataFrame:
        """Load raw results for a specific hierarchy, block, and draw.

        Parameters
        ----------
        version
            The version identifier
        hierarchy
            The location hierarchy
        block_key
            The block key
        draw
            The draw of the climate data to load (e.g. "000")
        measure
            If provided, filter results to only include this measure
        scenario
            If provided, filter results to only include this scenario

        Returns
        -------
        pd.DataFrame
            The raw results
        """
        path = self.raw_results_path(version, hierarchy, block_key, draw)

        # Build filters for parquet's read_parquet function
        filters = []
        if measure is not None:
            filters.append(("measure", "==", measure))
        if scenario is not None:
            filters.append(("scenario", "==", scenario))

        return pd.read_parquet(path, filters=filters)

    def results_root(self, version: str) -> Path:
        """Get the directory for final results (measure-level).

        Parameters
        ----------
        version
            The version identifier

        Returns
        -------
        Path
            The directory for final results
        """
        return self.version_root(version) / "results"

    def population_path(self, version: str, hierarchy: str) -> Path:
        """Get the path to population data for a specific hierarchy.

        Parameters
        ----------
        version
            The version identifier
        hierarchy
            The location hierarchy

        Returns
        -------
        Path
            The path to the population data file
        """
        return self.results_root(version) / hierarchy / "population.parquet"

    def save_population(self, df: pd.DataFrame, version: str, hierarchy: str) -> None:
        """Save population data for a specific hierarchy.

        Parameters
        ----------
        df
            The population data to save
        version
            The version identifier
        hierarchy
            The location hierarchy
        """
        path = self.population_path(version, hierarchy)
        mkdir(path.parent, exist_ok=True, parents=True)
        save_parquet(df, path)

    def load_population(
        self, version: str, hierarchy: str, location_id: int | None = None
    ) -> pd.DataFrame:
        """Load population data for a specific hierarchy and optionally location.

        Parameters
        ----------
        version
            The version identifier
        hierarchy
            The location hierarchy
        location_id
            If provided, load only data for this location

        Returns
        -------
        pd.DataFrame
            The population data
        """
        path = self.population_path(version, hierarchy)
        if location_id is not None:
            filters = [("location_id", "==", location_id)]
            return pd.read_parquet(path, filters=filters)
        return pd.read_parquet(path)

    def results_path(
        self, version: str, hierarchy: str, scenario: str, measure: str
    ) -> Path:
        """Get the path to final results for a specific scenario and measure.

        Parameters
        ----------
        version
            The version identifier
        hierarchy
            The location hierarchy
        scenario
            The climate scenario
        measure
            The climate measure

        Returns
        -------
        Path
            The path to the results file
        """
        return self.results_root(version) / hierarchy / f"{measure}_{scenario}.parquet"

    def save_results(
        self,
        df: pd.DataFrame,
        version: str,
        hierarchy: str,
        scenario: str,
        measure: str,
    ) -> None:
        """Save final results for a specific scenario and measure.

        Parameters
        ----------
        df
            The results to save
        version
            The version identifier
        hierarchy
            The location hierarchy
        scenario
            The climate scenario
        measure
            The climate measure
        """
        path = self.results_path(version, hierarchy, scenario, measure)
        mkdir(path.parent, exist_ok=True, parents=True)
        save_parquet(df, path)

    def load_results(
        self,
        version: str,
        hierarchy: str,
        scenario: str,
        measure: str,
        location_id: int | None = None,
    ) -> pd.DataFrame:
        """Load final results for a specific scenario and measure.

        Parameters
        ----------
        version
            The version identifier
        hierarchy
            The location hierarchy
        scenario
            The climate scenario
        measure
            The climate measure
        location_id
            If provided, load only data for this location

        Returns
        -------
        pd.DataFrame
            The results
        """
        path = self.results_path(version, hierarchy, scenario, measure)
        if location_id is not None:
            filters = [("location_id", "==", location_id)]
            return pd.read_parquet(path, filters=filters)
        return pd.read_parquet(path)

    def diagnostics_root(self, version: str, hierarchy: str) -> Path:
        """Get the path to the diagnostics directory.

        Parameters
        ----------
        version
            The version identifier

        Returns
        -------
        Path
            The path to the diagnostics directory
        """
        return self.version_root(version) / "diagnostics" / hierarchy

    def grid_plots_pages_root(self, version: str, hierarchy: str) -> Path:
        return self.diagnostics_root(version, hierarchy) / "grid_plots_pages"

    def grid_plots_page_path(
        self, version: str, hierarchy: str, location_id: int
    ) -> Path:
        path = self.grid_plots_pages_root(version, hierarchy) / f"{location_id}.pdf"
        mkdir(path.parent, exist_ok=True, parents=True)
        return path

    def grid_plots_path(self, version: str, hierarchy: str) -> Path:
        path = self.diagnostics_root(version, hierarchy) / f"grid_plots_{hierarchy}.pdf"
        mkdir(path.parent, exist_ok=True, parents=True)
        return path


def _write_file(
    output_path: str | Path,
    write: Callable[[Path], None],
    *,
    atomic: bool,
) -> None:
    """Create `output_path` with mode 0o664 and fill it with `write`.

    With `atomic=False` the target is touched and then written in place, so a write
    that fails part way leaves a partial file at the target. With `atomic=True` the
    data go to `<name>.tmp` in the same directory, which is renamed onto the target
    only once `write` returns; on failure the temporary file is removed and any
    existing target is left as it was.
    """
    output_path = Path(output_path)
    if not atomic:
        touch(output_path, clobber=True)
        write(output_path)
        return
    tmp_path = output_path.with_name(f"{output_path.name}.tmp")
    touch(tmp_path, clobber=True)
    try:
        write(tmp_path)
        tmp_path.replace(output_path)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise


def save_parquet(
    df: pd.DataFrame,
    output_path: str | Path,
    *,
    atomic: bool = False,
    index: bool | None = None,
) -> None:
    """Save a pandas DataFrame to a file with standard parameters.

    Parameters
    ----------
    df
        The DataFrame to save.
    output_path
        The path to save the DataFrame to.
    atomic
        If True, write to a temporary file and rename it onto `output_path`, so the
        target exists only once it is complete. See `_write_file`.
    index
        Passed to `DataFrame.to_parquet`. ``None`` (the default) is pandas' own default.
    """

    def write(path: Path) -> None:
        df.to_parquet(path, index=index)

    _write_file(output_path, write, atomic=atomic)


def save_csv(
    df: pd.DataFrame,
    output_path: str | Path,
    *,
    atomic: bool = False,
    index: bool = True,
) -> None:
    """Save a pandas DataFrame to a CSV file.

    Parameters
    ----------
    df
        The DataFrame to save.
    output_path
        The path to save the DataFrame to.
    atomic
        If True, write to a temporary file and rename it onto `output_path`, so the
        target exists only once it is complete. See `_write_file`.
    index
        Passed to `DataFrame.to_csv`.
    """

    def write(path: Path) -> None:
        df.to_csv(path, index=index)

    _write_file(output_path, write, atomic=atomic)


def save_xarray(
    ds: xr.Dataset,
    output_path: str | Path,
    encoding_kwargs: dict[str, Any],
    *,
    atomic: bool = False,
) -> None:
    """Save an xarray dataset to a file with standard parameters.

    Parameters
    ----------
    ds
        The dataset to save.
    output_path
        The path to save the dataset to.
    encoding_kwargs
        The encoding parameters to use when saving the dataset.
    atomic
        If True, write to a temporary file and rename it onto `output_path`, so the
        target exists only once it is complete. See `_write_file`.
    """
    encoding = {
        "dtype": "int16",
        "_FillValue": -32767,
        "zlib": True,
        "complevel": 1,
    }
    encoding.update(encoding_kwargs)

    def write(path: Path) -> None:
        ds.to_netcdf(path, encoding={"value": encoding})

    _write_file(output_path, write, atomic=atomic)


def save_raster(
    raster: rt.RasterArray,
    output_path: str | Path,
    num_cores: int = 1,
    **kwargs: Any,
) -> None:
    """Save a raster to a file with standard parameters.

    Parameters
    ----------
    raster
        The raster to save.
    output_path
        The path to save the raster to.
    num_cores
        The number of cores to use for compression.
    """
    save_params = {
        "tiled": True,
        "blockxsize": 512,
        "blockysize": 512,
        "compress": "ZSTD",
        "predictor": 2,  # horizontal differencing
        "num_threads": num_cores,
        "bigtiff": "yes",
        **kwargs,
    }
    touch(output_path, clobber=True)
    raster.to_file(output_path, **save_params)


def save_raster_to_cog(
    raster: rt.RasterArray,
    output_path: str | Path,
    num_cores: int = 1,
    resampling: str = "nearest",
) -> None:
    """Save a raster to a COG file.

    A COG file is a cloud-optimized GeoTIFF that is optimized for use in cloud storage
    systems. This function saves the raster to a COG file with the specified resampling
    method.

    Parameters
    ----------
    raster
        The raster to save.
    output_path
        The path to save the raster to.
    num_cores
        The number of cores to use for compression.
    resampling
        The resampling method to use when building the overviews.
    """
    cog_save_params = {
        "driver": "COG",
        "overview_resampling": resampling,
    }
    save_raster(raster, output_path, num_cores, **cog_save_params)
