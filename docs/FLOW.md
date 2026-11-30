# Configuration and processing flow

This page shows how a consuming project uses the toolkit. Config, AOI, and product paths are
relative to the consuming project's root. They are not bundled in this repository.

For the Sentinel-2 pipeline's internal steps, process graph, and metadata, see
[`s2-l2a-pipeline.md`](s2-l2a-pipeline.md).

```mermaid
flowchart TD
    subgraph Config["Consuming project configuration"]
        DatasetConfig["config/datasets/&lt;name&gt;.yaml<br/>source, dates, AOI path, processing, indices, output bands"]
        GridConfig["config/grids/&lt;grid&gt;.yaml<br/>CRS, resolution, alignment"]
        AOI["data/aoi/&lt;area&gt;.geojson<br/>area of interest"]
    end

    subgraph Toolkit["Toolkit package"]
        Pipeline["Processing module<br/>for example soberana_toolkit.openeo.s2_l2a_processing"]
        GridModule["soberana_toolkit.grid<br/>load_grid()"]
    end

    subgraph ProjectOutputs["Consuming project outputs"]
        Graph["process_graph.json"]
        Backend["openEO backend"]
        Split["Split downloaded NetCDF<br/>into one file per output band"]
        Outputs["data/derived/&lt;name&gt;/<br/>&lt;band&gt;.nc files"]
        Metadata["run_metadata.json"]
    end

    subgraph Verification["Toolkit verification"]
        Verify["soberana_toolkit.verify"]
        Findings["CRS, pixel size, axes,<br/>and time-axis findings"]
    end

    DatasetConfig --> Pipeline
    AOI --> Pipeline
    GridConfig --> GridModule
    GridModule --> Pipeline
    Pipeline --> Graph
    Pipeline -->|"--run"| Backend
    Backend --> Split
    Split --> Outputs
    Pipeline --> Metadata
    DatasetConfig --> Verify
    GridModule --> Verify
    Outputs --> Verify
    Verify --> Findings
```

The dataset config and grid stay in the consuming project. Both feed the processing module and
the verifier. The dataset config also tells the verifier where to find products.

`process_graph.json` is written when the graph is built. The NetCDF products need `--run`. With
NetCDF output, the module downloads the combined openEO result to a temporary folder and writes
one `.nc` file per output band.
