from pathlib import Path
from typing import Literal, NamedTuple

import numpy as np
import xarray as xr

##############
# File roots #
##############

# RRA team root directory
RRA_ROOT = Path("/mnt/team/rapidresponse/pub/")
# Contains gridded population estimates and projections
POPULATION_MODEL_ROOT = RRA_ROOT / "population-model"

# Run modes select the storage-root profile. ``forecast`` (the default) uses the
# production roots; ``historical`` routes the GBD historical exposure product to
# the geospatial working area. Selected per run via the ``--run-mode`` CLI option.
RUN_MODES = ("forecast", "historical")
RunMode = Literal["forecast", "historical"]

_MODEL_ROOTS: dict[str, Path] = {
    "forecast": Path("/mnt/share/erf/climate_downscale/"),
    "historical": Path("/mnt/share/geospatial/climate/"),
}


def model_root(run_mode: str) -> Path:
    """Downscaling working directory for the given run mode."""
    try:
        return _MODEL_ROOTS[run_mode]
    except KeyError:
        msg = f"Unknown run_mode {run_mode!r}; expected one of {list(RUN_MODES)}"
        raise ValueError(msg) from None


def aggregate_root(run_mode: str) -> Path:
    """Aggregation working directory for the given run mode."""
    if run_mode == "forecast":
        return RRA_ROOT / "climate-aggregates"
    if run_mode == "historical":
        return model_root("historical") / "aggregates"
    msg = f"Unknown run_mode {run_mode!r}; expected one of {list(RUN_MODES)}"
    raise ValueError(msg)


# Production defaults (used as the module-level roots and the CLI option defaults).
MODEL_ROOT = model_root("forecast")
AGGREGATE_ROOT = aggregate_root("forecast")


######################
# Pipeline variables #
######################

# Time

HISTORY_YEARS = [str(y) for y in range(1950, 2024)]
REFERENCE_YEARS = HISTORY_YEARS[-5:]
REFERENCE_PERIOD = slice(
    f"{REFERENCE_YEARS[0]}-01-01",
    f"{REFERENCE_YEARS[-1]}-12-31",
)
# CLI form of the default GCM reference window (inclusive years).
REFERENCE_YEARS_ARG = f"{REFERENCE_YEARS[0]}-{REFERENCE_YEARS[-1]}"

# How multiplicative anomalies are constructed (see generate/scenario_daily.py).
# "monthly" is the historical behavior: per-month (target + 1) / (reference + 1).
# "yearly" divides daily values by the reference-period annual-mean rate, which
# rakes each year's total to the reference level and distributes it over days
# by the GCM's own daily shape. "yearly-delta" additionally removes the Jensen
# bias of the noisy window-mean denominator.
# The "monthly-ratio" family is the yearly scheme applied per month: a pure
# per-month ratio (no +1 stabiliser) that keeps the ERA5 monthly anchor; a
# zero reference month forecasts zero. "monthly-delta" divides each month's
# ratio by its analytic Jensen factor. A leave-one-out variant was tried and
# removed: LOO needs a strictly positive series, which the eps = 0 ratio does
# not provide -- a dry reference year makes a fold undefined, and one wet year
# in an otherwise dry window drives the factor past 100.
ANOMALY_SCHEME_MONTHLY = "monthly"
ANOMALY_SCHEME_MONTHLY_RATIO = "monthly-ratio"
ANOMALY_SCHEME_MONTHLY_DELTA = "monthly-delta"
ANOMALY_SCHEME_YEARLY = "yearly"
ANOMALY_SCHEME_YEARLY_DELTA = "yearly-delta"
YEARLY_ANOMALY_SCHEMES = [
    ANOMALY_SCHEME_YEARLY,
    ANOMALY_SCHEME_YEARLY_DELTA,
]

# "monthly-taper" keeps the (T + eps)/(R + eps) construction but makes eps a TAPER
# rather than a constant: ``eps = max(0, EPS_FLOOR - R)``, so it is zero wherever the
# reference is healthy and grows only as the reference approaches zero.
#
#   R >= floor : reduces to T/R          -- exact, no damping at all
#   R <  floor : reduces to (T + e)/(R + e) with e = floor - R, so T = R still gives
#                exactly 1 -- level-neutral, unlike a bare floor T/max(R, floor),
#                which returns R/floor and cuts an unchanged arid cell by up to 90%
#
# The constant eps = 1 damps the model's fractional change everywhere by R/(R+1) --
# only 71% survives at the global-mean R of 2.43 mm/day -- which suppresses the
# projected trend to 0.65 of the driving models' own. The taper at EPS_FLOOR = 1.0
# damps LESS than the constant at every reference level, and not at all above the
# floor. Measured in the CLIMATE-34 sweeps; see the eps-floor-choice analysis.
ANOMALY_SCHEME_MONTHLY_TAPER = "monthly-taper"

# Schemes that carry an eps, and so can take --debias-method / --dry-day-rule. The
# yearly and monthly-ratio families have no eps for those corrections to act on.
EPS_BEARING_SCHEMES = (
    ANOMALY_SCHEME_MONTHLY,
    ANOMALY_SCHEME_MONTHLY_TAPER,
)

# Optional ceiling on the multiplicative anomaly, applied on the GCM grid before
# regridding. A GCM whose reference window is near-zero in a cell can produce an anomaly
# of several hundred -- 1209 was measured on `yearly-delta` ssp585 -- which lands as a
# forecast a thousand times the cell's own observed climatology. That is a property of a
# badly-behaved model in a dry cell, not of any scheme, so the ceiling is a separate axis
# from the eps construction and applies to any multiplicative scheme. `None` disables it,
# which is the shipped behaviour. Set with --anomaly-cap.
DEFAULT_ANOMALY_CAP: float | None = None

# Default taper floor, in mm/day. Deliberately the same value as the constant eps it
# replaces, so the change reads as "eps becomes a taper" rather than a new tuned
# parameter. Override per run with --eps-floor.
DEFAULT_EPS_FLOOR = 1.0

ANOMALY_SCHEMES = [
    ANOMALY_SCHEME_MONTHLY,
    ANOMALY_SCHEME_MONTHLY_RATIO,
    ANOMALY_SCHEME_MONTHLY_DELTA,
    ANOMALY_SCHEME_MONTHLY_TAPER,
    *YEARLY_ANOMALY_SCHEMES,
]

# Value-bounded variables. Relative humidity is a percentage, and the multiplicative
# anomaly on it needs two clips that the other multiplicative variables do not:
#
#   input   the raw GCM daily values (reference window and target year alike) are clipped
#           to VALUE_BOUNDS[v]["input"], the physical range, BEFORE the per-month ratio is
#           formed. The floor at 0 removes the forecast months a model reports below zero
#           (down to -53 %, in a vanishing share of cell-months); the denominator is safe
#           because the monthly-ratio scheme maps a zero reference month to a zero forecast
#           rather than dividing by it. In the 34 members x 3 scenarios evaluated the
#           reference-window mean never fell below 2.2 % anywhere on land, and between an
#           input floor of 0.1 % and one of 5 % the multiplier's tail was unchanged (largest
#           T/R = 25 either way), so the floor level is not a tuning knob. The cap at 100 %
#           is bitten by raw monthly means in 5.7 % of land cell-months but 0.09 % of
#           population-months.
#   output  the product ERA5 reference x anomaly is clipped to VALUE_BOUNDS[v]["output"].
#           Without it 1.2 % of population-months land above 100 % -- Nepal, Bhutan,
#           Pakistan, Uganda, India, Bangladesh -- and pixel annual means reach 132 %.
#
# The floor replaces the +1 stabiliser of the "monthly" scheme, so a bounded variable runs
# under the plain per-month ratio (BOUNDED_VARIABLE_SCHEMES); asking for a stabilised or
# yearly scheme is rejected rather than silently double-stabilised or un-anchored.
#
# Evaluated against the two mean-matched odds (logit-shift) forms in idd-aedes-spread's
# rhwind vignette on every populated native cell-month of 34 members x 3 scenarios,
# 2024-2099, population-weighted: the country annual means agree to within 1.5 RH points,
# the multiplicative form saturates 1.2 % of person-months and moves 2 % of them more than
# 10 points away from the plain anomaly, the odds form 0.3 %; the member spread of the
# multiplicative form equals the GCMs' own. Decision to keep the clipped multiplicative
# form: Bobby Reiner, 2026-09-11.
VALUE_BOUNDS: dict[str, dict[str, tuple[float, float]]] = {
    "relative_humidity": {"input": (0.0, 100.0), "output": (0.0, 100.0)},
}
BOUNDED_VARIABLE_SCHEMES = (ANOMALY_SCHEME_MONTHLY_RATIO,)

DAYS_IN_MONTH = [31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31]
FORECAST_YEARS = [str(y) for y in range(2024, 2101)]
ALL_YEARS = HISTORY_YEARS + FORECAST_YEARS

# Jensen bias-correction of the multiplicative anomaly. The forecast anomaly is
# ``(T + eps) / (R + eps)`` with ``R`` a monthly mean over only the five REFERENCE_YEARS.
# ``1/(R + eps)`` is convex, so the anomaly averages above 1 even with no climate change --
# a level bias on every forecast year, not just the ERA5/CMIP6 seam. Selected per run via
# ``--debias-method``; see ``generate.scenario_daily.jensen_debias_factor``.
#   none      ship the anomaly as-is (the default; current behaviour)
#   loo       leave-one-out, a direct out-of-sample estimate with no series expansion
#   analytic  second-order ``1 + Var(Rbar)/(R + eps)^2``
DEBIAS_METHODS = ("none", "loo", "analytic")

# Variables the de-bias is validated for. ``wind_speed`` and ``relative_humidity`` also use
# the multiplicative anomaly, but ``eps = 1`` means something quite different against a mean
# of 3-5 m/s or 50-80 %RH than against mm/day, and neither has been measured. Refuse them
# rather than silently applying an unvalidated correction.
DEBIAS_VARIABLES = ("total_precipitation",)

# Treatment of days the driving model reports as dry. ``(T + eps)/(R + eps)`` is strictly
# positive even at ``T = 0``, so a rainless model day still receives a share of the ERA5
# monthly climatology -- which manufactures wet days that neither source has. Selected per run
# via ``--dry-day-rule``; see ``generate.scenario_daily.apply_dry_day_rule``.
#   none      leave the anomaly alone (the default; current behaviour)
#   preserve  zero the anomaly on dry model days and renormalise the cell-month onto the
#             surviving days, so the month's total is untouched and only its distribution
#             across days changes
DRY_DAY_RULES = ("none", "preserve")
DRY_DAY_VARIABLES = ("total_precipitation",)
# The threshold itself is DRY_DAY_THRESHOLD_MM, defined with the CMIP6 variables below
# because it is derived from `pr`'s encoding.

# Accumulation windows are stamped by their end, so generating a month reads the first
# sample of the next one and the last history year reaches into the year after it. The
# single-job extract tasks span this; the runner deliberately does not, so `-y ALL` keeps
# meaning "the history range" and not "one more year to download".
EXTRACT_YEARS = [*HISTORY_YEARS, str(int(HISTORY_YEARS[-1]) + 1)]
# Start of the temperature-exposure / person-days analysis window (the historical
# person-days product spans this through the last year present on disk).
EXPOSURE_START_YEAR = 1990

MONTHS = [f"{i:02d}" for i in range(1, 13)]

# Space

ERA5_LAND_LONGITUDE = xr.DataArray(
    np.round(np.arange(-180.0, 180.0, 0.1, dtype=np.float64), 1), dims="longitude"
)
ERA5_LAND_LATITUDE = xr.DataArray(
    np.round(np.arange(-90.0, 90.1, 0.1, dtype=np.float64), 1), dims="latitude"
)


TARGET_LONGITUDE = xr.DataArray(
    np.round(np.arange(-179.95, 180.0, 0.1, dtype=np.float64), 2), dims="longitude"
)
TARGET_LATITUDE = xr.DataArray(
    np.round(np.arange(-89.95, 90.0, 0.1, dtype=np.float64), 2), dims="latitude"
)

# Extraction Constants


class _ERA5Datasets(NamedTuple):
    # Use named tuple so that we can access the dataset names as attributes
    reanalysis_era5_land: str = "reanalysis-era5-land"
    reanalysis_era5_single_levels: str = "reanalysis-era5-single-levels"


ERA5_DATASETS = _ERA5Datasets()


class _ERA5Variables(NamedTuple):
    u_component_of_wind: str = "10m_u_component_of_wind"
    v_component_of_wind: str = "10m_v_component_of_wind"
    dewpoint_temperature: str = "2m_dewpoint_temperature"
    temperature: str = "2m_temperature"
    surface_pressure: str = "surface_pressure"
    total_precipitation: str = "total_precipitation"
    sea_surface_temperature: str = "sea_surface_temperature"


ERA5_VARIABLES = _ERA5Variables()

# ERF reclaimed disk in Sep2026 by deleting every pre-1980 ERA5 extract except
# `2m_temperature` and `total_precipitation` -- 3,238 files. `build_task_lists` decides
# what to download purely by whether the output file exists, and the extract runner's
# `--year` defaults to ALL over `HISTORY_YEARS`, so an unguarded run would read those
# deletions as gaps and refill them. The historical daily layer they feed is already
# built for 1950-2023, and person-days cannot reach earlier than 1981, so nothing needs
# them without an explicit backfill. (CLIMATE-27)
EXTRACT_YEAR_FLOOR = "1980"

# Variables no stage of this pipeline reads: nothing lists them as a `TRANSFORM_MAP`
# source variable and they are not `AGGREGATION_MEASURES` members. They are dropped from
# the `--era5-variable ALL` expansion -- roughly 3.1 TB of downloads that are never
# opened -- and remain extractable by naming them. (CLIMATE-27)
EXTRACT_UNUSED_VARIABLES = (ERA5_VARIABLES.surface_pressure,)

CMIP6_SOURCES = [
    "ACCESS-CM2",
    "AWI-CM-1-1-MR",
    "BCC-CSM2-MR",
    "CAMS-CSM1-0",
    "CESM2-WACCM",
    "CMCC-CM2-SR5",
    "CMCC-ESM2",
    "CNRM-CM6-1",
    "CNRM-CM6-1-HR",
    "CNRM-ESM2-1",
    "FGOALS-g3",
    "GFDL-ESM4",
    "GISS-E2-1-G",
    "IITM-ESM",
    "INM-CM4-8",
    "INM-CM5-0",
    "MIROC-ES2L",
    "MIROC6",
    "MPI-ESM1-2-HR",
    "MPI-ESM1-2-LR",
    "MRI-ESM2-0",
    "NorESM2-MM",
]


class _CMIP6Experiments(NamedTuple):
    ssp126: str = "ssp126"
    ssp245: str = "ssp245"
    ssp585: str = "ssp585"


CMIP6_EXPERIMENTS = _CMIP6Experiments()


class CMIP6Variable(NamedTuple):
    name: str
    description: str
    encoding_offset: float
    encoding_scale: float
    table_id: Literal["day", "Oday"]
    # Signed unless the variable cannot be negative. `int16` spends half its range on
    # negatives, which a flux like precipitation never uses -- `uint16` doubles the
    # representable ceiling at identical resolution. Read this by attribute, never by
    # positional unpacking: two call sites used `*_, offset, scale, table_id` and would
    # have silently misbound when this field was added.
    encoding_dtype: Literal["int16", "uint16"] = "int16"


class _CMIP6Variables(NamedTuple):
    uas: CMIP6Variable = CMIP6Variable(
        name="uas",
        description="Eastward Near-Surface Wind",
        encoding_offset=0.0,
        encoding_scale=0.01,
        table_id="day",
    )
    vas: CMIP6Variable = CMIP6Variable(
        name="vas",
        description="Northward Near-Surface Wind",
        encoding_offset=0.0,
        encoding_scale=0.01,
        table_id="day",
    )
    hurs: CMIP6Variable = CMIP6Variable(
        name="hurs",
        description="Near-Surface Relative Humidity",
        encoding_offset=0.0,
        encoding_scale=0.01,
        table_id="day",
    )
    tas: CMIP6Variable = CMIP6Variable(
        name="tas",
        description="Near-Surface Air Temperature",
        encoding_offset=273.15,
        encoding_scale=0.01,
        table_id="day",
    )
    tasmin: CMIP6Variable = CMIP6Variable(
        name="tasmin",
        description="Near-Surface Minimum Air Temperature",
        encoding_offset=273.15,
        encoding_scale=0.01,
        table_id="day",
    )
    tasmax: CMIP6Variable = CMIP6Variable(
        name="tasmax",
        description="Near-Surface Maximum Air Temperature",
        encoding_offset=273.15,
        encoding_scale=0.01,
        table_id="day",
    )
    tos: CMIP6Variable = CMIP6Variable(
        name="tos",
        description="Sea Surface Temperature",
        encoding_offset=273.15,
        encoding_scale=0.01,
        table_id="Oday",
    )
    pr: CMIP6Variable = CMIP6Variable(
        name="pr",
        description="Precipitation",
        encoding_offset=0.0,
        # `pr` is a flux in kg m-2 s-1, so the scale must span daily rainfall expressed
        # per second. At 1e-9 the int16 ceiling was 2.83 mm/day and anything wetter
        # wrapped modulo 65536, decoding as garbage including negative precipitation.
        #
        # Resolution is the thing to protect: at 1e-6 the quantum is 0.0864 mm/day, just
        # under the 0.1 mm/day the daily product downstream stores, so the input is not
        # the limiting factor. Coarsening the scale to buy headroom would invert that --
        # 2e-6 gives 0.173 mm/day, worse than the output it feeds. So headroom comes from
        # the dtype instead: precipitation is never negative, and `uint16` puts the whole
        # 65535-code range above zero for a 5662 mm/day ceiling at the same quantum.
        # `_FillValue` sits at the top of that range, so zero rainfall encodes as 0 and
        # can never collide with it.
        #
        # Measured: one member peaked at 1012 mm/day and ACCESS-CM2 ssp585 at 3108, which
        # overflowed the 2831 mm/day signed ceiling by 9.8% and is 55% of the unsigned
        # one. `1e-7` was rejected outright -- a 283 mm/day ceiling fails on both.
        #
        # Settle any change before a re-extract, not after: every `pr_*.nc` carries
        # whichever encoding is here when it is written.
        encoding_scale=1e-6,
        table_id="day",
        encoding_dtype="uint16",
    )

    def names(self) -> list[str]:
        return [v.name for v in self]

    def get(self, name: str) -> CMIP6Variable:
        return getattr(self, name)  # type: ignore[no-any-return]

    def to_dict(self) -> dict[str, CMIP6Variable]:
        return {v.name: v for v in self}


CMIP6_VARIABLES = _CMIP6Variables()

# Below this daily rainfall the driving model is reporting a dry day, in mm/day. Deliberately
# a physical threshold rather than a test for `== 0`: the extracts are quantised, so an encoded
# zero means "below half a quantum" -- 0.0432 mm/day at `pr`'s 1e-6 scale -- and that meaning
# already changed once, when CLIMATE-29 moved the dtype to uint16. Deriving it from the
# encoding keeps the rule honest about what it actually tests and makes it track the encoding
# rather than silently diverging from it.
_SECONDS_PER_DAY = 86400
DRY_DAY_THRESHOLD_MM = 0.5 * CMIP6_VARIABLES.pr.encoding_scale * _SECONDS_PER_DAY


# Processing Constants

# Draws for uncertainty quantification
# Each draw represents a different variant of a specific GCM in the CMIP6 ensemble
DRAWS = [f"{d:>03}" for d in range(100)]  # 100 draws


class _Scenarios(NamedTuple):
    historical: str = "historical"
    ssp126: str = "ssp126"
    ssp245: str = "ssp245"
    ssp585: str = "ssp585"


SCENARIOS = _Scenarios()


# Resolution settings for raster data
RESOLUTION = "100"  # 100m resolution
TARGET_RESOLUTION = f"world_cylindrical_{RESOLUTION}"

AGGREGATION_SCENARIOS = [
    SCENARIOS.ssp126,
    SCENARIOS.ssp245,
    SCENARIOS.ssp585,
]

# Climate measures to calculate
AGGREGATION_MEASURES = [
    # Temperature metrics
    "mean_temperature",  # Average daily temperature
    "mean_high_temperature",  # Average daily maximum temperature
    "mean_low_temperature",  # Average daily minimum temperature
    "days_over_30C",  # Number of days with temperature > 30°C
    # Disease suitability metrics
    "malaria_suitability",  # Climate suitability for malaria transmission
    "dengue_suitability",  # Climate suitability for dengue transmission
    # Other climate metrics
    "wind_speed",  # Average wind speed
    "relative_humidity",  # Average relative humidity
    "total_precipitation",  # Total precipitation
    "precipitation_days",  # Number of days with precipitation
]

# This is a mapping between full aggregation hierarchies and subset hierarchies.
# The most-detailed units in the full aggregation hierarchies are the administrative units
# that we aggregate pixel-level climate and population data to in the `aggregate` step
# of the pipeline. In the `compile` step, we then aggregate the most-detailed units up to
# to all locations in the full aggregation hierarchies. The subset hierarchies are then
# used to provide different views of the full aggregation hierarchies as a full hierarchy
# is a superset of any of the subset hierarchies.
#
# Key concepts:
# - Full aggregation hierarchies: These are hierarchies of locations that contain all
#   locations in the subset hierarchies.
# - Subset hierarchies: These are hierarchies of locations that are a subset of the full
#   aggregation hierarchies.
HIERARCHY_MAP = {
    "gbd_2021": [
        "gbd_2021",
        "fhs_2021",
    ],  # GBD pixel hierarchy maps to GBD and FHS locations
    "gbd_2023": [
        "gbd_2023",
        "fhs_2023",
    ],  # GBD pixel hierarchy maps to GBD and FHS locations
    "gbd_2025": [
        "gbd_2025",
    ],  # No fhs_2025 raking files yet; GBD-only view for now.
    "lsae_1209": ["lsae_1209"],  # LSAE pixel hierarchy maps to LSAE locations
    "lsae_1285": ["lsae_1285"],  # LSAE pixel hierarchy maps to LSAE locations
    # Supersedes lsae_1285 (2026-08-11: Tamarugal re-parented in Chile). lsae_1285 is
    # kept so older results stay reproducible, so `all` now covers both vintages.
    "lsae_1578": ["lsae_1578"],
}
# GBD pixel hierarchies -- the version axis for the special stage.
GBD_HIERARCHIES = ["gbd_2021", "gbd_2023", "gbd_2025"]
# LSAE hierarchies: a2 geometries only, so every location is most detailed.
# lsae_1579 (aligned to GBD 2025) is loadable for the CLIMATE-46 counterfactual's own
# aggregation, but it is not in HIERARCHY_MAP: there is no raked population for it under
# admin-inputs, so the aggregate stage can't run on it.
LSAE_HIERARCHIES = ["lsae_1209", "lsae_1285", "lsae_1578", "lsae_1579"]

# CLIMATE-46: the climate counterfactual baseline is the mean over a window of history
# years, written as "<first>-<last>" (inclusive).
COUNTERFACTUAL_WINDOW = "1985-1995"
# Gridded counterfactual products: annual measures, and monthly and daily variables.
COUNTERFACTUAL_PRODUCTS = ["annual", "monthly", "daily"]
# Thresholds of production's other `days_over_<N>C` annual measures. Only 30C is built by
# `generate scenario_annual` today (TEMP_THRESHOLDS was cut to [30] in Dec 2024); the
# others' yearly layers are older files, still in annual/raw/historical/.
COUNTERFACTUAL_DAYS_OVER_THRESHOLDS = [24, 25, 26, 27, 28, 29, 31, 32]
# The annual measures the counterfactual covers: the aggregation measures, then the other
# thresholds, as built on 10Nov2026.
COUNTERFACTUAL_ANNUAL_MEASURES = list(AGGREGATION_MEASURES)
for _threshold in COUNTERFACTUAL_DAYS_OVER_THRESHOLDS:
    COUNTERFACTUAL_ANNUAL_MEASURES.append(f"days_over_{_threshold}C")
# The daily history variables the counterfactual's daily and monthly products cover.
COUNTERFACTUAL_DAILY_VARIABLES = [
    "mean_temperature",
    "max_temperature",
    "min_temperature",
    "total_precipitation",
    "relative_humidity",
    "wind_speed",
    "sea_surface_temperature",
]
# Written as float32: production's 0.1 mm int16 step is coarse for an 11-year mean.
COUNTERFACTUAL_FLOAT32_VARIABLES = ["total_precipitation"]
# Location sets the counterfactual is aggregated to.
COUNTERFACTUAL_LOCATION_SETS = ["lsae_1579", "gbd_2025"]
# Population-weighted: lsae_1579 only for now (billg, 03Dec2026). gbd_2025 waits for GBD 2025
# raked population, and the weight table reads GBD shapes from the raking directory, not the
# gbd-inputs set the area step uses.
COUNTERFACTUAL_POPULATION_LOCATION_SETS = ["lsae_1579"]
# The population year the counterfactual is weighted with (its first quarter).
COUNTERFACTUAL_POPULATION_YEAR = 2020
