# Google Earth Engine products

Products such as Dynamic World, CHIRPS and ERA5-Land are read from Google Earth Engine (GEE) by
`soberana_toolkit.gee`. This needs a Google account with Earth Engine access and a Google Cloud
project that is registered for Earth Engine.

## Credentials

Credentials are never stored in the repository or in a project config file.

1. Install the optional extra: `pip install "soberana-toolkit[gee]"`.
2. Log in once on the machine: `earthengine authenticate`. This writes a token to
   `~/.config/earthengine/` on Linux and macOS, or `%USERPROFILE%\.config\earthengine\` on Windows.
   Keep that folder out of git and out of shared drives.
3. Set the cloud project id in your shell, not in a file:
   `export EE_PROJECT=<your-cloud-project-id>`. Use the project number or id shown in the GEE console.

Configs refer to the id as `${EE_PROJECT}`, which the loader expands from the environment.

The import name `ee` belongs to the `earthengine-api` distribution, which the `gee` extra installs.
There is an unrelated `ee` package on PyPI; installing that one produces `module 'ee' has no
attribute 'Initialize'`. If you see that, run `pip uninstall ee` and
`pip install "soberana-toolkit[gee]"`.

Grids are looked up under `config/grids/` in the project. A climate config also needs its native
grid file there; copy `examples/config/grids/chirps_005.yaml` or `era5_land_01.yaml` from the
toolkit if the project does not have it yet.

## Running

From the project root:

    python -m soberana_toolkit.gee --config config/datasets/dynamic_world.yaml

The example config is `examples/config/datasets/dynamic_world.yaml`. Outputs go to the `output.dir`
in the config, and each one carries the source collection and window in its attributes.

## Climate series (CHIRPS and ERA5-Land)

`soberana_toolkit.gee.climate` reads rainfall and reanalysis variables over the project AOI. It
writes one native-grid monthly raster per variable, plus a daily AOI table and a monthly AOI table
per source. The AOI tables are small and are meant for time-series inspection and later model
features; the rasters keep the source resolution instead of being upsampled to the project grid.

Examples:

    python -m soberana_toolkit.gee.climate --config config/datasets/chirps_monthly.yaml
    python -m soberana_toolkit.gee.climate --config config/datasets/era5_land_monthly.yaml

The example configs are `examples/config/datasets/chirps_monthly.yaml` and
`examples/config/datasets/era5_land_monthly.yaml`, with native grids `chirps_005` and
`era5_land_01`. Both examples use the `monthly_2016_2025` timeline. In Earth Engine at retrieval on
2026-12-04, CHIRPS v2.0 daily reaches 2026-09-30 and ERA5-Land hourly reaches 2026-11-28. Extend the
config's `time_start` and `time_end` when later data becomes available.

Each variable states its own aggregation:

- `sum` for amounts and accumulations, such as precipitation, potential evaporation, runoff,
  radiation and heat fluxes;
- `mean` for state variables, such as temperature, soil water and wind components.

This is why rainfall is a monthly total, not a monthly median: daily rainfall adds up, whereas a
monthly NDVI composite is a representative observation. A monthly sum is left as NaN when any day
in the month is missing, because a partial accumulation reported as a total would understate
rainfall. Monthly means skip missing days.

Units are converted to practical values in the output: precipitation, evaporation and runoff in
mm, temperature in °C, radiation and fluxes in MJ m⁻², pressure in hPa, soil water as volume
fraction, and wind components in m s⁻¹. The source band and conversion are recorded in
`run_metadata.json`, and every output carries its units, description and monthly reducer.

The monthly AOI table is what the browser's **Climate series · AOI** panel reads. The daily table is
kept so antecedent windows, dekads or custom periods can be derived without another Earth Engine
fetch.

## Sharing

Do not commit `~/.config/earthengine/`, `EE_PROJECT` values in shell history you publish, or screenshots
that show them. If a token leaks, revoke it from your Google account and run `earthengine authenticate`
again.
