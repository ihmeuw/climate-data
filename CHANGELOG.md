# Changelog
All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/), and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## Unreleased
### Added
- The data layer for the climate counterfactual baseline. `data.window_years` turns a window
  such as `1985-1995` into its history years, and refuses windows outside `HISTORY_YEARS`.
  `ClimateData.counterfactual_path` gives the gridded files' paths beside `historical`, never
  inside it. `ClimateData.reference_window_path` and `link_reference_window` give the
  `reference_window/<1985_1995>/` view of them as relative links, and refuse to replace
  anything. `counterfactual_aggregates_root` gives the aggregates' root.
  `PopulationModelData` loads `lsae_1579` (aggregation only: it is not in `HIERARCHY_MAP`) and
  takes `gbd_inputs=` to read hierarchy files staged outside the population model.
  (CLIMATE-46)
- `generate counterfactual_annual` writes the counterfactual baseline's annual layers: for
  each of 18 measures (the 10 aggregation measures and the other 8 `days_over_<N>C`
  thresholds), the mean of the window's yearly layers, NaN where any year is NaN. A scaled
  int16 source keeps its encoding; counts and suitability become float32. `--window`
  defaults to `1985-1995`. `--days-over-from-daily` names years whose `days_over` layers are
  computed from the daily `mean_temperature` instead of read (empty by default), with the
  same transform `scenario_annual` uses, now `scenario_annual.days_over_transform`.
  `--output-dir` has no default, and nothing is replaced. (CLIMATE-46)
- `generate counterfactual_daily` writes the counterfactual baseline's daily and monthly
  products for the 7 daily history variables. Daily: a 365-day calendar, each day the window
  mean of that calendar day, with Feb 29 folded into Feb 28. Monthly: the window mean of
  each year's calendar-month means, as `generate historical_reference` builds them. A NaN
  input day makes its slot NaN. `total_precipitation` is written as float32; the others
  keep their scaled int16 encoding. It checks every year is on one grid with every day
  present, and replaces nothing. (CLIMATE-46)
- `aggregate counterfactual_area` writes area-weighted means of the 18 annual counterfactual
  measures for `lsae_1579` admin2 units or `gbd_2025` most-detailed locations: 0.01°
  subcells weighted by cos(latitude), polygons made valid and clipped to ±180°, a unit
  overwritten or too small rasterised again on its own, then a point fallback, and a
  location with no polygon given its nearest ancestor's value. Long-format parquet and CSV
  plus a stats CSV, under `results/counterfactual-aggregates/<window>/<set>/area/`.
  `--gbd-inputs-dir` reads the hierarchy and shapes from somewhere other than the population
  model's `gbd-inputs`. `PopulationModelData` gains `load_raw_hierarchy` (no raking drops)
  and `load_gbd_input_shapes`. `cli_options` gains `with_counterfactual_output_dir`,
  `with_days_over_from_daily` and `with_gbd_inputs_dir`. A location with no cell holding a
  value, including one whose polygon is empty, keeps a row per measure with method
  `no data`. The outputs are written atomically, the parquet last, and the runner counts a
  set as built only when all three exist. (CLIMATE-46)
- `aggregate counterfactual_population` writes population-weighted means of the 18 annual
  counterfactual measures for `lsae_1579` admin2 units, weighted by the 2020 population
  through the CLIMATE-45 weight table (each 100 m pixel in the 0.1° cell holding its
  centre). A unit with no populated pixel gets NaN (`no population`), and a populated unit
  with no climate value gets NaN (`no data`). Long-format parquet and CSV plus the weight
  table, under `results/counterfactual-aggregates/<window>/lsae_1579/population/`, written
  atomically with the parquet last. `gbd_2025` waits for GBD 2025 raked population.
  (CLIMATE-46)
- A weight-table pipeline for temperature person-days, alongside production's
  `temperature_person_days`. `special weight_table` builds, per block and year, a table of
  (location, 0.1° climate cell, population) on the global grid; `special history_person_days`
  (ERA5, 1950-2023) and `special forecast_person_days` (downscaled CMIP6, 2024-2100,
  generated in memory) sum daily temperatures over those pairs into most-detailed
  person-days per year. Two compile steps sum them up a hierarchy:
  `special compile_country_person_days` writes one country's levels with US Census GEOIDs
  (CLIMATE-45's US-county files), and `special compile_member_person_days` writes one
  member's `gbd_2023` and `fhs_2023` files in the July 2026 production layout (the CLIMATE-48
  rebuild). None of the new steps has an `--output-dir` default. `lsae_1578` is added as a
  hierarchy for the compile step. (CLIMATE-45, CLIMATE-48)
- `data.save_parquet` and `data.save_xarray` take `atomic=True`: the data go to `<name>.tmp`
  and are renamed onto the target only once written, so a failed write leaves no partial
  file. The default is unchanged. (CLIMATE-45) `save_parquet` also takes `index=`, and
  `data.save_csv` writes a CSV the same way. (CLIMATE-46)
- The `lsae_1578` hierarchy, which supersedes `lsae_1285` (2026-08-11: Tamarugal, 95635,
  re-parented from De Valparaíso to De Tarapacá in Chile). It loads the 1578 a2 shapes; their
  only material change, three Manu'a polygons in American Samoa, was measured at zero population
  difference. `lsae_1285` stays loadable, so `--hierarchy ALL` now runs both LSAE vintages: name
  `lsae_1578` explicitly. The LSAE names live in one list, `cdc.LSAE_HIERARCHIES`. (CLIMATE-36)
- Value bounds for physically bounded multiplicative variables: `cdc.VALUE_BOUNDS`,
  `cdc.BOUNDED_VARIABLE_SCHEMES` and `scenario_daily.check_bounded_variable_scheme`, with
  `relative_humidity` clipped to `(0, 100)` % both on the inputs to the per-month ratio and
  on the product of ERA5 reference and anomaly. Without the output clip 1.2 % of
  population-months land above 100 % -- Nepal, Bhutan, Pakistan, Uganda, India, Bangladesh --
  and pixel annual means reach 132 %. The input floor at 0 replaces the `+1` stabiliser of the
  `monthly` scheme rather than adding to it, so a bounded variable runs under the plain
  per-month ratio only; asking for a stabilised or yearly scheme is refused rather than
  silently double-stabilised. Both launchers enforce that: `scenario_daily` drops bounded
  variables under any other scheme and `scenario_annual` drops their forecast jobs, naming
  what was skipped, because the annual stage builds the daily series in memory and would
  otherwise queue tasks that raise in the worker after the whole fan-out was scheduled. An
  invocation the filter leaves with nothing to run is a usage error rather than an empty run.
  (CLIMATE-39)
- Jensen de-bias for the multiplicative anomaly: `scenario_daily.jensen_debias_factor`
  and a `--debias-method` option (`clio.with_debias_method`, default `none`) threaded
  through the `scenario_daily` and `scenario_annual` runners and tasks. The forecast
  anomaly `(T + eps) / (R + eps)` divides by a 5-year monthly mean, and `1/(R + eps)` is
  convex, so it averages above 1 with no climate change — a level bias on every forecast
  year. `loo` is a leave-one-out estimate of that inflation, provably `>= 1`; `analytic`
  is the second-order expansion. Restricted to `DEBIAS_VARIABLES`. (CLIMATE-30)
- Dry-day rule for the multiplicative anomaly: `scenario_daily.apply_dry_day_rule` and a
  `--dry-day-rule` option (`clio.with_dry_day_rule`, default `none`) threaded through the
  `scenario_daily` and `scenario_annual` runners and tasks. `(T + eps)/(R + eps)` is strictly
  positive even at `T = 0`, so a rainless model day still receives a share of the ERA5 monthly
  climatology — and because `eps` dominates for such a day, every rainless day in a cell-month
  gets the same positive floor rather than a dry spell. `preserve` zeroes those days and
  renormalises the cell-month onto the surviving days, so the monthly total is unchanged and
  only its distribution across days moves. Cell-months the model reports dry on every day are
  left alone, which is what makes the rule exactly total-preserving. Restricted to
  `DRY_DAY_VARIABLES`. (CLIMATE-30)
- An `--anomaly-cap` option: an optional ceiling on the multiplicative anomaly, applied on
  the GCM grid before regridding. Off by default, so shipped behaviour is unchanged. A GCM
  whose reference window is near-zero in a cell can produce an anomaly of several hundred --
  1209 was measured on `yearly-delta` ssp585, landing as a forecast over a thousand times
  that cell's own observed climatology. The ceiling is a property of badly-behaved models in
  dry cells rather than of any scheme, so it is a separate axis and applies to any
  multiplicative scheme; requesting it for an additive anomaly raises rather than being
  ignored. Applied before regridding because capping afterwards would leave a blown-up cell
  already smeared across its neighbours. The ceiling binds at the granularity each scheme
  anchors at -- the annual multiplier for the yearly family, the per-calendar-month
  multiplier for the monthly family -- because bounding the annual mean of a monthly scheme
  would let one blown-up month drag the rescale factor down and crush the other eleven. It
  rescales the daily series to meet the ceiling rather than clipping each day: an
  elementwise clip at 20 sits inside the ordinary distribution of daily rainfall against an
  annual denominator, and on `yearly-delta` ssp126 it altered 20.5% of land pixels in 2083,
  82% of which had an annual anomaly at or below 2. A cell already under the ceiling comes
  out bit-identical to uncapped. (CLIMATE-34)
- A `monthly-taper` anomaly scheme (`--anomaly-scheme monthly-taper`, with `--eps-floor`,
  default 1.0 mm/day). It keeps the `(T + eps)/(R + eps)` construction and the ERA5 monthly
  anchor, but makes `eps` a taper -- `max(0, floor - R)` -- so it is zero wherever the
  reference is at or above the floor and the model's ratio passes through undamped. The
  constant `eps = 1` damps the model's fractional change everywhere by `R/(R + 1)`, only 71%
  surviving at the global-mean reference of 2.43 mm/day, which suppresses the projected
  2024-2100 trend to 0.65 of the driving models' own. The taper damps less than the constant
  at every reference level, and unlike a bare floor `T/max(R, floor)` it stays level-neutral:
  a cell the model reports unchanged still gets exactly 1. (CLIMATE-34)
- `jensen_debias_factor` takes the `eps` field rather than assuming the constant 1, so the
  de-bias composes with the taper; the shipped behaviour is the `eps = 1` special case. Where
  `eps` is zero and the other reference years are dry a leave-one-out fold is undefined, and
  dropping it is not a repair -- it discards the fold that makes Jensen's bound hold, so the
  factor collapses below 1 and the correction inflates rather than shrinks. Those cell-months
  now get factor 1.0, and a factor below its guaranteed bound of 1 raises. (CLIMATE-34)
- `--debias-method` and `--dry-day-rule` are accepted for any scheme that carries an `eps`
  (`monthly`, `monthly-taper`) and rejected for those that do not (the yearly and
  monthly-ratio families), rather than being rejected for everything but `monthly`.
  (CLIMATE-34)
- `--concurrency-limit` on the `scenario_annual` runner, which previously handed its
  whole fan-out to the scheduler in one submission. (CLIMATE-30)
- A `yearly` anomaly scheme for multiplicative variables in `generate scenario_daily`
  (`--anomaly-scheme`, default `monthly` = historical behavior): daily values are
  divided by the reference-period annual-mean rate, which is equivalent to raking each
  year's total to the reference level and distributing it over days by the GCM's own
  daily shape. Avoids the Jensen inflation of near-zero dry-season monthly denominators
  in the `(target+1)/(reference+1)` construction. Also a `--reference-years` option for
  the GCM reference window (default `2019-2023`, the current behavior). (CLIMATE-30)
- A `yearly-delta` variant of the yearly scheme that additionally removes the Jensen
  bias of the noisy window-mean denominator by dividing by `1 + Var(mean)/mean^2`;
  corrects the mean and leaves the CV unchanged. (CLIMATE-30)
- The yearly schemes guard the zero-denominator edge: a cell whose reference window
  has no rain at all forecasts zero rain rather than inf/NaN, and the count of
  zeroed cells is reported; a missing (NaN) reference propagates NaN at the anomaly
  stage (downstream regridding interpolates it). (CLIMATE-30)
- The anomaly scheme reaches the production path: `generate scenario_annual` threads
  `--anomaly-scheme` / `--reference-years` into its in-memory daily builds and stamps
  both into the output attrs (raw daily and annual); the daily and annual runners
  skip additive variables under the yearly schemes instead of submitting tasks that
  are certain to fail; `--concurrency-limit` on the annual runner (default 500).
  (CLIMATE-30)
- A `monthly-ratio` scheme family -- the yearly scheme applied per month, keeping the
  ERA5 monthly anchor: a pure per-month ratio with no `+1` stabiliser (a zero
  reference month forecasts zero, counted and reported); `monthly-delta` divides each
  month's ratio by its analytic Jensen factor, which is bounded below by 1 by
  construction. A leave-one-out variant was evaluated and removed: the estimator
  needs a strictly positive series, which this scheme's bare monthly denominator
  does not provide. (CLIMATE-30)
- Guard rails on the yearly schemes: unknown scheme names raise instead of silently
  running plain yearly; `yearly-delta` raises on a single-year reference window
  instead of silently skipping the correction; `--reference-years` requires
  four-digit years; `annual_mean_from_monthly` binds day weights by month label and
  rejects anything but a full 1..12 coordinate. (CLIMATE-30)
- aggregate: skip modeling-frame blocks that don't intersect the hierarchy's raking
  shapes — they contribute only empty results, so the `pixel` and `hierarchy` stages
  skip them (fewer jobs; e.g. `lsae_1285` 52,800 vs 78,400). Fails loudly if the
  filter would drop every block. (#37)
- `aggregate pixel --agg-measure`: aggregate a subset of the ten measures instead of
  always all of them, which is ~9x faster per task for a single measure (measured mean
  17 min against 2.6 h for a ten-measure production task). Measure is passed as a **task
  arg**, not a node arg, because `ClimateAggregateData.raw_results_path` is keyed on
  `(version, hierarchy, block_key, draw)` with no measure component — one job per measure
  would have every measure's job writing the same file. **A filtered run must use its own
  `--agg-version`**; see `docs/running.md`.
- `aggregate pixel --draw` and `--hierarchy` are now repeatable, and a
  `--concurrency-limit` caps simultaneously running tasks. Previously passing either
  option twice silently kept only the last value.
- Dry-run preview for cluster runners: `jobmon_utils.run_parallel_maybe_dry_run`
  and a `--dry-run/--no-dry-run` option (`clio.with_dry_run`) threaded through the
  runners; prints sbatch-like job previews instead of submitting. (CLIMATE-21)
- GBD-hierarchy versioning for the special stage: `gbd_2021`/`gbd_2025` hierarchies,
  `GBD_HIERARCHIES`, and a `--hierarchy` option (default `gbd_2023`) on the
  person-days runners. (CLIMATE-22)
- Historical run mode for `temperature_zone` and the person-days steps. (CLIMATE-22)
- `special download_era5_uncertainty` step: downloads whole-year ERA5
  `reanalysis` + `ensemble_spread` 2m-temperature files (2024/2025) from CDS,
  matching Katrin Burkart's `era5_{product_type}_{variable}_{year}.nc` layout, to
  fill the GBD temperature-uncertainty gap. (CLIMATE-22)
- `scripts/link_person_days_draws.py`: the person-days "step 4" draw symlinker, which
  links the compiled per-draw parquets into the results layout. It previously lived only
  in a personal `~/deploy` clone, so the forecast person-days product could not be
  reproduced from a clean checkout. `--results-version` is required and must already
  exist, `--dry-run` previews without writing, and every degenerate case (missing
  compiled source, an existing output pointing at a different GCM, an unresolvable
  annual draw, a draw map that disagrees between scenarios) aborts or exits non-zero
  rather than reporting a healthy-looking run. (CLIMATE-25)
- `--concurrency-limit` option (`clio.with_concurrency_limit`) on the
  `temperature_person_days` runner, capping how many tasks jobmon runs at once to keep
  write latency on shared storage manageable. (CLIMATE-25)
- `ClimateAggregateData(..., read_only=True)`, mirroring `ClimateData`, so building a
  manager purely to construct paths no longer creates directories. (CLIMATE-25)
- docs: a `Running the pipeline` page (`docs/running.md`) for the operational side the
  methodology page does not cover — stage order and the two dependencies that are easy to
  miss, the three non-obvious `scenario_inclusion` behaviours (it surveys *all* CMIP6
  variables at once, so a root holding one variable drops the rest from the inclusion
  metadata; a member with an incomplete extract silently drops out rather than erroring; it
  runs inline rather than fanning out), that daily scenario fields are transient by default
  because `scenario_annual` calls `generate_scenario_daily_main(..., write_output=False)`, a
  table of which outputs honour `-o` and the one that does not, measured output sizes
  (~823 MB per daily year against 3.2–3.4 MB per annual file), job shapes per step, and
  measured GCS throughput. (CLIMATE-29)
- docs: an `Output schema` section for the temperature person-days product, covering the
  three output tiers and their path templates, the index levels and the `year` /
  `year_id` difference between the block and compiled tiers, that the 800 columns are a
  daily-temperature axis labelled by bin lower edge, that the first and last bin of both
  the temperature and zone axes are **unbounded** catch-alls, the person-days units and
  what can and cannot be inverted from them, that scenario/member/hierarchy/draw are
  path-encoded only, that the compiled tier interleaves aggregate with most-detailed
  locations so naive summation multiply-counts, and that the 100-draw axis resolves onto
  fewer distinct model members than draws. (CLIMATE-17)
### Changed
- `aggregate pixel` tasks request 16G instead of 12G. An all-measure task on a dense block reached
  a sacct MaxRSS of 12.0G against 12G in a 16Nov2026 timing run. (CLIMATE-36)
- `cdrun extract era5` no longer refills the extracts ERF deleted. Two guards, both
  overridable. A year floor (`cdc.EXTRACT_YEAR_FLOOR`, 1980) refuses a run reaching below
  it unless `--allow-pre-1980` is passed: `--year` defaults to ALL over `HISTORY_YEARS`,
  which starts in 1950, and `build_task_lists` treats a missing output file as work to do,
  so after ERF's Sep2026 reclamation the bare invocation saw 3,238 deleted files as gaps
  and would have re-downloaded them -- days of Copernicus queue. Guarding the resolved
  year list rather than the option default also catches an explicitly typed `--year ALL`.
  And `--era5-variable ALL` now expands to the variables the pipeline actually reads,
  dropping `cdc.EXTRACT_UNUSED_VARIABLES`: `surface_pressure` has no `TRANSFORM_MAP`
  source entry and is not an `AGGREGATION_MEASURES` member, yet was downloaded and stored
  every month of every year, roughly 3.1 TB never opened. Naming a variable explicitly
  still extracts it, so a deliberate backfill of either kind is one flag away. (CLIMATE-27)
- `aggregate pixel` task memory raised 6G -> 12G. Observed MaxRSS on the 17Aug run was
  6.0G against a 6G request on *every* sampled task, and the LSAE hierarchies carry more
  locations per block, so 6G would OOM there with `max_attempts=3` masking it as a retry.
  Confirmed on real data 01Sep: MaxRSS ~8.5 GiB.
- `extract cmip6` fans out one job per ensemble member instead of one per
  (source, experiment). Member counts are very uneven — MIROC6 publishes 50 `pr` members
  where most sources publish one — so three jobs carried fifty times the work of a typical
  one. More importantly `extract_cmip6_main` re-raises inside the member loop, so a member
  the encoding guard rejects abandoned every member behind it in the same job, with
  `max_attempts=1` and no resume; per-member jobs contain a rejection to the member that
  caused it. The runner now also skips members already on disk unless `--overwrite`, so a
  resumed run does not redo whole groups. A `pr` re-extract is 295 jobs, up from 66. The
  member space is not a cartesian product, so it is enumerated from the metadata and passed
  as `flat_node_args`, the pattern `generate scenario_daily` already uses. (CLIMATE-29)
- `draws` now prefers historical ERA5 over scenario data for overlapping years.
  (CLIMATE-22)
- Moved the storage root (`MODEL_ROOT`) to `/mnt/share/geospatial/climate/`. (CLIMATE-22)
- Moved CI workflows off a departed maintainer's personal `GH_TOKEN` to the built-in
  `GITHUB_TOKEN`. Auto dependency-bump PRs no longer trigger CI, and the cookiecutter
  template-sync workflow is retired (daily schedule removed); reviving it needs a
  non-personal token. (CLIMATE-24)
- `cdrun special temperature_person_days` now caps concurrency at 1500 by default
  instead of inheriting jobmon's 10000 (effectively unthrottled), matching what
  production runs actually used. Pass `--concurrency-limit` to override. (CLIMATE-25)
### Fixed
- Raking shapes with a vertex a hair past the antimeridian were wrapped across the whole
  projected map. `shapes_lsae_1578_a2.parquet` stores some vertices at 180.0000000001°, which
  PROJ maps to the far edge of ESRI:54034, so a polygon 0.1° wide became a band 40,075 km wide.
  Rasterized with `MergeAlg.replace`, the bands overwrote neighbouring units: 3,490 people
  moved from Bua to Cakaudrove (Fiji) and 85 from Anadyrskiy to Iyul'tinskiy (Chukotka), and
  the block filter took 33 blocks no shape touches. `build_location_masks` and
  `blocks_with_shapefile_intersections` now clip geographic coordinates into
  [-180, 180] x [-90, 90] (`aggregate.utils.clip_to_lon_lat_range`) before reprojecting.
  (CLIMATE-36)
- `utils.to_raster` put the first cell **centre** on the raster's corner, so `aggregate pixel`
  read the 0.1° climate grid half a cell (0.05°) east and north of where it belongs, and the
  nearest-neighbour resample took a neighbouring cell for about 75% of population pixels. The
  transform now starts at the outer cell edge (`lon[0] - dlon / 2`, `lat[-1] + dlat / 2`).
  Measured on a full `gbd_2023` forecast run: mean temperature moves by a median of 0.07 °C
  (95th percentile 0.59, max 2.24) at most-detailed locations; days over 30 °C by up to 34
  days a year under ssp585. Existing aggregates carry the bias until rebuilt. (CLIMATE-49)
- ERA5-Land history from new-format CDS extracts was placed one 0.1 degree cell west.
  `historical_daily.load_variable` wrapped the raw 0 ... 359.9 longitudes and then
  overwrote them by position. New-format files (float64, `valid_time`; 1950-1989 for
  2 m temperature and precipitation, 1980-1989 for dewpoint, wind and pressure, plus
  1996-03 and 2024 precipitation) store index 1800 as `179.99999999999406`, which did not
  wrap to -180, so every column was labelled 0.1 degrees west of its data. Up to ~6 C in
  steep cells; it also reaches 1990-1998 through the 10-year temperature zone.
  `align_era5_land_grid` now rounds the raw coordinates to 4 decimals before wrapping,
  checks both axes against `cdc.ERA5_LAND_*` and raises on a miss, and only then assigns
  them. All 3,889 ERA5-Land extracts pass the check. The affected history needs
  regenerating. (CLIMATE-51)
- `aggregate hierarchy` failed every job with `ZeroDivisionError`.
  `aggregate_climate_to_hierarchy` divided `weighted_climate` by `population` with no
  zero guard, and because block-level results carry object dtype the division raised from
  Python scalar arithmetic rather than producing `inf`. Now coerces to float64 and divides
  only where `population > 0`, leaving NaN elsewhere and printing the masked count.
  Zero-population locations are real and split two ways: genuinely uninhabited
  (Antarctica, Bouvet, the Spratlys) and inhabited places the population model has no
  estimate for (Aland, Svalbard, Norfolk, Christmas, Cocos, Pitcairn), which ~400 LSAE
  level-3 units inherit. Measured on `2026_08_21_PRECIP_TEST`, draw 000, ssp245:
  `gbd_2023` 2,718 of 138,618 rows NaN (1.96%), 0 inf.
- Temperature person-days put about 99% of population in the climate cell one row (0.1°)
  north. `special.utils.get_temperature_coordinates` binned latitude with lower cell edges,
  which is right only for ascending latitude, and the daily files store latitude descending;
  it also used pixel corners rather than centres. The new `_cell_index` finds the cell holding
  each pixel's centre for either order. Production's `temperature_person_days` uses the same
  function, so its output moves too: about +0.12 °C in the US and +0.09 °C globally, up to
  2 °C for some countries (Bhutan, Monaco). Person-days built before this fix, including the
  July 2026 production files, carry the defect until rebuilt. (CLIMATE-48)
- `total_precipitation` was inflated ~1.5-1.6x across the whole historical record.
  ERA5 stamps an accumulation window by its **end**, so day D's window (forecast steps
  01-24) has its closing sample timestamped `00:00` of day D+1 — these are interval
  labels, not instants. The `groupby("time.date")` buckets therefore straddled two
  windows: each opened with the *previous* day's completed total and never saw its own.
  Collapsing ERA5-Land with `daily_max` consequently returned `max(yesterday's total,
  today's 23-hour partial)`. Both ERA5 datasets now collapse with an interval-aware
  `resample(closed="right", label="left")`, which bins on `(D 00:00, D+1 00:00]` labelled
  `D` — one whole window per day — via the new `utils.daily_accumulation_last` (ERA5-Land,
  cumulative) and `utils.daily_accumulation_sum` (single-levels, hourly increments).
  `last` rather than `max` because the two agree only while the window rises
  monotonically, which int16 packing does not guarantee. Reported by Anna Rutherford
  (EOD/WASH). (CLIMATE-29)
- The encoding guard rejected values the writer would have stored correctly. It compared
  the **unrounded** `(value - offset) / scale` against the dtype's limits, but `to_netcdf`
  packs with round-half-to-even, so anything within half a quantum of a limit rounds back
  into range. Floating-point noise in the source GCM fields — CMCC-CM2-SR5, CMCC-ESM2 and
  GISS-E2-1-G all report a `pr` minimum a few times 1e-17 kg m-2 s-1 below zero, which is
  -6.19e-11 stored and rounds to `0` — tripped it, and eight `pr` members failed to extract
  with the guard reporting a stored value of `-0` as out of range. The guard now rounds
  before comparing, so its cut sits where the writer's behaviour actually changes: half a
  quantum below zero, where the code rounds to `-1` and casts to 65535, which is
  `_FillValue`. That is the wrap worth refusing, and it is still refused, as is the
  symmetric case half a quantum above the ceiling. Non-finite bounds bypass the rounding so
  an all-NaN field still fails with the guard's own message rather than a bare
  `cannot convert float NaN to integer`. (CLIMATE-29)
- CMIP6 `pr` is now encoded **unsigned**. At `int16`/`1e-6` the ceiling was 2831 mm/day, and
  a real member exceeded it: `ACCESS-CM2 ssp585 r1i1p1f1` peaks at 3108 mm/day, needing code
  35978 against 32767, and failed the guard partway through a re-extract. Precipitation is
  never negative, so half the signed range was never usable; `uint16` reaches **5662 mm/day
  at the same 0.0864 mm/day quantum**. Coarsening `encoding_scale` instead was rejected —
  `2e-6` gives a 0.173 mm/day quantum, worse than the 0.1 mm/day the daily product
  downstream stores, which would make the input the limiting factor. `_FillValue` moves to
  the top of the unsigned range (65535), so zero rainfall encodes as `0` and cannot be
  decoded as missing — the trap in the alternative of shifting `add_offset` on a signed
  dtype, where zero would land adjacent to `-32767`. `CMIP6Variable` carries an
  `encoding_dtype` (default `int16`; only `pr` overrides it) and the guard checks the
  bounds of the declared dtype, so an unsigned variable now rejects negatives outright
  rather than wrapping them. The other seven variables are unchanged — temperatures need
  the sign. Both readers of these files (`scenario_daily`, `scenario_inclusion`) go through
  xarray, which decodes native unsigned types transparently. (CLIMATE-29)
- CMIP6 `pr` was extracted as int16 with `scale_factor=1e-9`. `pr` is a flux in
  kg m-2 s-1, so that put the representable ceiling at **2.83 mm/day**: anything wetter
  wrapped modulo 65536 and decoded as garbage, including negative precipitation. Measured
  on a sampled year, 26.4% of cells were wrong and 12.4% were negative, across all 295
  `pr_*.nc` files. `scenario_daily` reads these files directly and precipitation is
  multiplicative, so the anomaly was a ratio of two corrupted quantities. The scale is now
  `1e-6` (ceiling 2831 mm/day) and the extract refuses to write values its encoding cannot
  represent instead of wrapping them silently. **The existing extracted files are not
  repaired by this change** — they stay corrupt until re-extracted. (CLIMATE-29)
- `extract cmip6` wrote its output path with the experiment and variable transposed, so a
  re-extract would have produced `ssp126_pr_<member>.nc` while the generate stage looks up
  `pr_ssp126_<member>.nc` — new files invisible to the pipeline consuming them. Present
  since the `source` parameter was dropped in `0de5beb0`. (CLIMATE-29)
- The ERA5-Land collapse silently accepted a day whose closing sample was missing.
  `Resample.last` defaults to `skipna=True`, so it stepped back to hour 23 and returned
  the 23-hour partial — the incomplete window the collapse exists to remove — one pixel at
  a time. It now passes `skipna=False`. **This is not detectable in the output:**
  ERA5-Land NaNs are filled from the interpolated single-level field, which is the
  mechanism that supplies ocean pixels, so such a pixel ends up carrying a complete 0.25°
  value rather than a truncated 0.1° one and never reaches `validate_output`. Preferring
  the coarse-but-whole value is the intent; detecting the substitution would need a
  separate check against the sea mask. A survey of all 1778 `total_precipitation` extracts
  found every day 1950–2023 in possession of its closing *timestamp*, so the remaining
  exposure is a transient NaN at a land pixel. (CLIMATE-29)
- `extract cmip6` dropped the source from its output filename. When `0de5beb0` collapsed
  `extracted_cmip6_path` from `(variable, experiment, source, member)` to
  `(variable, experiment, gcm_member)`, the reader was updated to match —
  `ClimateData.get_gcms` returns `<source>_<variant>` — but the writer kept passing the bare
  `member_id`. A CMIP6 `member_id` is unique only *within* a source, so `r1i1p1f1` is shared
  by 24 of the extracted sources in ssp126 and 30 in ssp585: a `pr` re-extract's 295
  extractions would have collapsed onto **171 filenames, 124 of them overwriting each
  other**, concurrently at `concurrency_limit=50` — and not one of those names is what
  `scenario_daily` looks up, so every file would have been invisible to the stage consuming
  it. `88b3dc7` fixed that commit's transposed arguments but not its dropped source. The key
  is now built by a shared `data.gcm_member_id`, called by both the writer and
  `get_gcms`. The 295 files on disk predate `0de5beb0` and are named correctly. Caught by a
  one-member validation extract, before the full re-extract ran. (CLIMATE-29)
- `extract cmip6` deleted the file it had failed to replace. The failure handler unlinked
  `out_path` unconditionally, but the encoding guard raises *before* the write begins, so
  a rejected extract destroyed the previous file and wrote nothing in its place — leaving
  neither a corrected file nor the one it was meant to supersede. It now clears only a
  file the invocation actually started writing. A live risk for the 295-file `pr`
  re-extract with `--overwrite`, where one too-wet GCM would have taken its old file with
  it. (CLIMATE-29)
- Because an accumulation window is closed by the following hour, generating a month now
  also reads the first sample of the *next* month — for December, of the next year's
  January — and trims the out-of-month bins the collapse produces at each end. A missing
  look-ahead extract raises rather than silently shortening the final day, so
  regenerating **2023 requires an ERA5 January 2024 extract**. One exists in the GBD-2025
  pull at `/mnt/share/geospatial/climate/extracted_data/era5/` (both datasets, all of 2024
  and 2025, `expver='0001'` final ERA5). Files pulled through the newer CDS API carry
  `number` and `expver` coordinates and are stored float32 rather than packed int16, so the
  look-ahead now normalises coordinates before concatenating — `xr.concat` refuses to join
  datasets whose coordinates differ. That format split is **not** chronological, as this
  entry first described it: it tracks download date. `valid_time` covers 1950–1989 and
  2024, `time` covers 1990–2023, so there are two seams — 1989→1990 and 2023→2024 — and the
  full 1950–2023 regeneration crossed both, in opposite directions. (CLIMATE-29)
- The look-ahead sample was accepted on trust. `.isel(time=[0])` assumed the next month
  opens on midnight — ERA5-Land `1950_01` opens at 01:00, so a file of that shape exists in
  the archive, and accepting one leaves the month's final day on its 23-hour partial. And
  `xr.concat` defaulted to `join="outer"`, so a look-ahead on a different grid would have
  widened both months onto a union grid and NaN-filled the difference, which the
  single-level fill then hides from `validate_output`. A non-midnight stamp now raises and
  the concat is `join="exact"`. That guards the single-level datasets; `load_variable`
  overwrites ERA5-Land's coordinates from `cdc.ERA5_LAND_*`, so a genuine land-grid change
  would still be relabelled first — the real land files differ by ~1e-5° across the format
  change, which is why that overwrite exists. (CLIMATE-29)
- That look-ahead could not be produced through either CLI. Both ERA5 extract tasks bound
  `--year` to `HISTORY_YEARS`, which stops at the last history year, so the year the
  look-ahead needs was rejected by click and the failure message named a command nothing
  would accept; the 2024 files that let the first full run succeed came from a separate
  GBD-2025 pull, not from this repo. The single-job tasks now span a new
  `cdc.EXTRACT_YEARS` — the history range plus the following year — and the message prints
  the two commands to run. `cdrun extract era5` deliberately keeps the narrower range:
  `-y ALL` resolves to every choice and the runner decides what to fetch by file
  existence, so widening it would add a year of downloads to a step that already
  re-downloads terabytes when run with its defaults. (CLIMATE-29)
- docs: the ERA5 spatial-harmonization section claimed the 0.25° single-level data is
  upsampled with nearest-neighbor interpolation. It is bilinear — the two
  `interpolate_to_target_latlon(..., method="linear")` calls in
  `generate_historical_daily_main`; nearest is used only for sea-surface temperature, on
  the `method="nearest"` branch of the same function, which has no ERA5-Land counterpart.
  The stale wording appears to come from `interpolate_to_target_latlon`'s default, which
  both call sites override. Also documented that ocean pixels are therefore supplied entirely by the
  upsampled 0.25° field, so the product's effective resolution is 0.1° only over land.
- `cdrun special temperature_person_days --dry-run` no longer creates
  `<output-dir>/<hierarchy>/` and a `logs/` child on shared storage: the aggregate-data
  manager was constructed before `dry_run` was consulted, so a preview wrote. (CLIMATE-25)
- person-days: zero-fill gridded-population nodata (NaN) before `compute_person_days`,
  so NaN pixels no longer poison output cells and zero out small/coastal locations
  (e.g. American Samoa). Latent bug exposed by a population-model nodata-encoding
  change. (CLIMATE-22)
- Retyped for the newer `pandas-stubs`/`numpy`/`numba` pulled in by the monthly
  dependency bump: dropped three `type: ignore`s the improved stubs made redundant,
  cast the `rioxarray` `write_crs` result, the `unstack` result, and the unstacked
  `MultiIndex` columns (passing `droplevel(0)` explicitly, 0 being its existing
  default), and coerced the CMIP6 `member_id` key to `str`. No runtime behavior
  change. The three dropped ignores are still required by the *previous* lock, so
  these fixes only type-check alongside the updated `poetry.lock`.
- Cleared accumulated mypy/ruff/formatting debt so the `pre-commit` CI job passes
  again. Also removed a dead post-submit serial loop in `grid_plots` whose
  `Path.exists()` misuse (positional arg → `TypeError`) had masked that it was a
  no-op: the parallel workers already write every page, and its one live branch
  regenerated figures with `write=False` and discarded them.
- Docs deployment: `build_docs` now authenticates with the built-in `GITHUB_TOKEN`
  (+ `contents: write`) instead of a dead personal token, so `mkdocs gh-deploy` can push
  `gh-pages` again; also fixed a malformed job `if:` expression. (CLIMATE-24)
- `precipitation_days` was inflated in every leap year for members on a `noleap` calendar.
  `scenario_daily.load_and_shift_longitude_and_correct_time` put each year onto the real
  Gregorian calendar with `interp_calendar`, which resamples by **linear interpolation of
  values**. Whenever the source calendar's year length differed from the target's — 365
  against 366 — every target day became a blend of two source days. That is nearly harmless
  for a total, since interpolation redistributes precipitation mass roughly conservatively,
  but not for a threshold count: a dry day beside a wet one picked up a share of the wet
  day's rain and crossed the 0.1 mm wet-day cut. Measured on the raw ssp245 fields, the
  2024-minus-2025 step was +28.2 d (BCC-CSM2-MR), +23.3 d (NorESM2-MM) and +19.2 d
  (GFDL-ESM4), against 0.2 d and 1.7 d for real-calendar members; in shipped output it was
  ~13.5 d per noleap member and ~4.5 d in the 100-draw ensemble, in all 19 leap years
  2024-2096 — 2024, the product's first year, included. The conversion is now by date:
  `convert_calendar` keeps each source day's value at its own date, a `reindex` holds the
  output axis to exactly that year's days whatever the source calendar, and the existing
  nearest-neighbour `interpolate_na` fills 29 February from 28 February. It is bit-exact
  for the members already on a real calendar, and for every member in a year whose lengths
  already agreed.

  Scope, since the blending ran for **every** variable rather than precipitation alone.
  What it cost depends on the field. Temperature is smooth, so it barely moved: the annual
  mean shifts ~0.005 K, and on `days_over_30C` the cos-lat global mean moves 0.08 d because
  cells are knocked both ways and cancel — though three quarters of the cells with any hot
  day are off by a day or more, worst case 15 d, so it is cancelling noise rather than no
  effect. Precipitation is spiky and mostly zero against a threshold sitting on the floor,
  so the smear could only push dry days UP over the line: that one-way ratchet is why
  `precipitation_days` alone took a coherent bias. `total_precipitation` is near-neutral
  globally (area-weighted 0.03%) but not per cell — median 0.3%, p99 4.3% — so the earlier
  claim that it is simply "unaffected" holds only for the global mean. Figures are from the
  raw GCM grid, ahead of the ERA5 anchor and the regrid, which halved the effect for
  precipitation and can be expected to damp these similarly.

  Roots built before this fix carry the artifact and are not regenerated here. (CLIMATE-35)
- The 2100 fallback relabelled 2099 by adding `date.size` days to every stamp, using the
  axis **count** as a calendar **duration**. The two agree only while 2099 comes back as a
  complete 365-day run, and `assign_coords` validates nothing, so a longer axis would have
  slid the year onto 2100-01-02..2101-01-01 and `annual_sum`'s `groupby("date.year")` would
  have filed a day under 2101 in silence. It now assigns 2100's own date range, which makes
  a mismatched day count raise instead.

  This is hardening against a latent fault, not a fix for an observed one. No shipped output
  changes — 2099 is 365 days on every calendar present in the extracts, so the arithmetic
  was right for the right years by coincidence rather than by construction — and the
  mismatch cannot arise today, because the `reindex` above already pins the day count. The
  guard is there so that a future change to the calendar conversion fails loudly instead of
  silently misfiling a year. (CLIMATE-35)
