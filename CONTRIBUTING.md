# Contributing

## Working rules

- Land work one piece at a time: one small module, one entry point, its tests. Speculative
  scaffolding stays out until something uses it.
- Keep the toolkit generic. Code tied to one site, campaign, or paper belongs in the project that
  needs it, and that project imports from here.
- `main` is protected. Every change goes through a pull request, and GitHub Actions runs the test
  suite on every push and pull request.

## Development environment

Use Python 3.10 or later (CI runs 3.12). Install into a project-local virtual environment, never
into the system Python:

```sh
python3.12 -m venv soberana-toolkit-venv
./soberana-toolkit-venv/bin/python -m pip install -e ".[dev,serve]"
```

`soberana-toolkit-venv/` is git-ignored and is the interpreter `pyproject.toml` points Pyright at.

Dependencies live in `pyproject.toml` only; there is no `requirements.txt`. Add a new dependency
in the same change as the code that needs it, with a lower bound. Put it under an extra
(`serve`, `dev`, …) if the core package doesn't need it.

## Tests

```sh
./soberana-toolkit-venv/bin/python -m pytest              # everything
./soberana-toolkit-venv/bin/python -m pytest tests/test_verify.py -k time
./soberana-toolkit-venv/bin/ruff check .
```

The suite runs fully offline in about 20 seconds. Nothing connects to openEO, needs
credentials, or downloads data.

| File | Covers |
|------|--------|
| `tests/test_grid.py` | Grid loading, validation, CRS parsing, lookup by name and `SOBERANA_TOOLKIT_GRIDS`. |
| `tests/test_verify.py` | Each verifier check, dataset-config validation, and the CLI (exit codes, `--strict`, `--json`). |
| `tests/test_s2_l2a_processing.py` | Formula parser, each pipeline stage, `build_cube` graph contents, NetCDF splitting, metadata, and `main` with `--check` and `--run`. |
| `tests/test_serve.py` | Product discovery and fractional SCL-class statistics. |
| `tests/test_serve_app.py` | Runs the Streamlit page headlessly with `AppTest`. Skipped without the `serve` extra. |
| `tests/test_examples.py` | Builds and verifies the example project in `examples/`. |

Shared fixtures are in `tests/conftest.py`:

- `write_grid(name=..., directory=..., **overrides)` writes a grid YAML, and `grid` gives you a
  loaded default `utm28_30m` grid.
- `s2_config` is a complete Sentinel-2 dataset config (a plain dict) that tests mutate as needed.
- `offline_connection` / `OfflineConnection` stands in for `openeo.Connection`.
  `load_collection` returns real client-side `DataCube`s with band metadata, so band math works
  and `cube.flat_graph()` can be inspected. `list_processes()` returns whatever process ids you
  give it.

Conventions:

- Assert on the process graph (`used_processes(cube.flat_graph())`, or the arguments of a
  specific node), not on internal objects.
- Build NetCDF fixtures in `tmp_path` with xarray and `rioxarray.write_crs`. Don't commit
  binary test data.
- Code that resolves paths against the working directory should be tested with
  `monkeypatch.chdir(tmp_path)` and a small project tree under `tmp_path`.
- When you change a configuration key, update `docs/configuration.md` and the example in
  `examples/`. `tests/test_examples.py` fails if the example stops building.

## Documentation

- [`README.md`](README.md): what the toolkit is, installation, and the commands.
- [`docs/configuration.md`](docs/configuration.md): every grid and dataset key.
- [`docs/s2-l2a-configuration.md`](docs/s2-l2a-configuration.md): Sentinel-2 dataset keys.
- [`docs/s2-l2a-pipeline.md`](docs/s2-l2a-pipeline.md): the Sentinel-2 graph, processing order,
  and `run_metadata.json`.
- [`docs/products-and-mathematics.md`](docs/products-and-mathematics.md): product inventory and
  formulas across raster, terrain, classification and analysis components.
- [`docs/using-in-projects.md`](docs/using-in-projects.md): installation and run commands from a
  consuming project root.
- Product-specific guides: [`terrain.md`](docs/terrain.md),
  [`s1-grd-pipeline.md`](docs/s1-grd-pipeline.md), [`earth-engine.md`](docs/earth-engine.md),
  [`geosenegal.md`](docs/geosenegal.md), [`classification.md`](docs/classification.md),
  [`pricos.md`](docs/pricos.md), [`wetness.md`](docs/wetness.md),
  [`phenology.md`](docs/phenology.md), [`browser-analysis.md`](docs/browser-analysis.md),
  [`clustering.md`](docs/clustering.md), and [`risk-map.md`](docs/risk-map.md).
- [`examples/`](examples/): a minimal consuming project, kept working by tests.
