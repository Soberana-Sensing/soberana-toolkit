"""Streamlit browser for NetCDF products under ``data/derived``."""

from contextlib import ExitStack
from pathlib import Path

import numpy as np
import plotly.graph_objects as go
import rioxarray  # noqa: F401
import streamlit as st
import xarray as xr

from soberana_toolkit.ml.clustering import (
    RasterClusterResult,
    cluster_raster_features,
    raster_elbow_curve,
)
from soberana_toolkit.serve.catalog import (
    count_range,
    discover_dataset_variables,
    discover_datasets,
    find_scene_count_product,
    find_valid_count_product,
    load_dataset_timeline,
    load_variable_formula,
    matching_count_slice,
    spatial_coordinates,
    spatial_variables,
)
from soberana_toolkit.serve.statistics import (
    SCL_CLASS_STYLES,
    cluster_class_statistics,
    fractional_class_statistics,
)
from soberana_toolkit.timeline import expected_period_starts


@st.cache_data(show_spinner="Calculating SCL-class statistics...")
def _cached_scl_class_statistics(
    product_path: str,
    variable: str,
    product_signature: tuple[int, int],
    class_signatures: tuple[tuple[str, str, int, int], ...],
    time_index: int | None,
    include_histograms: bool,
) -> dict:
    with ExitStack() as stack:
        product = stack.enter_context(xr.open_dataset(product_path, decode_coords="all"))
        class_data = {}
        for class_name, class_path, _, _ in class_signatures:
            class_dataset = stack.enter_context(
                xr.open_dataset(class_path, decode_coords="all")
            )
            if class_name not in class_dataset.data_vars:
                raise ValueError(f"{class_path}: missing {class_name!r} data variable")
            class_data[class_name] = class_dataset[class_name]
        if variable not in product.data_vars:
            raise ValueError(f"{product_path}: missing {variable!r} data variable")
        return fractional_class_statistics(
            product[variable],
            class_data,
            time_index=time_index,
            include_histograms=include_histograms,
        )


def _load_clustering_features(
    variable_names: list[str],
    variable_files: dict[str, Path],
    selected_time: object | None,
) -> dict[str, xr.DataArray]:
    features = {}
    with ExitStack() as stack:
        datasets = {}
        for name in variable_names:
            path = variable_files[name]
            if path not in datasets:
                datasets[path] = stack.enter_context(
                    xr.open_dataset(path, decode_coords="all")
                )
            dataset = datasets[path]
            if name not in dataset.data_vars:
                raise ValueError(f"{path}: missing {name!r} data variable")
            feature = dataset[name]
            time_dim = next((dim for dim in ("t", "time") if dim in feature.dims), None)
            if time_dim is not None:
                if selected_time is None:
                    raise ValueError(f"{name}: select a date before clustering")
                matches = np.flatnonzero(feature[time_dim].values == selected_time)
                if matches.size != 1:
                    raise ValueError(
                        f"{name}: expected one slice at {selected_time}, found {matches.size}"
                    )
                feature = feature.isel({time_dim: int(matches[0])}, drop=True)
            features[name] = feature.load()
    return features


st.set_page_config(page_title="Derived data browser", layout="wide")
st.title("Derived data browser")

data_root = Path("data/derived")
if not data_root.is_dir():
    st.error(f"Derived-data directory not found: {data_root}. Run this app from the repository root.")
    st.stop()

datasets = discover_datasets(data_root)
if not datasets:
    st.info(f"No NetCDF products found under {data_root}.")
    st.stop()

selected_dataset = st.sidebar.selectbox(
    "Product",
    datasets,
    format_func=lambda path: path.name,
)
variable_files = discover_dataset_variables(selected_dataset)
if not variable_files:
    st.error(f"No spatial variables found in {selected_dataset}.")
    st.stop()
variables = sorted(variable_files)
variable = st.sidebar.selectbox("Variable", variables)
selected_path = variable_files[variable]
class_names = tuple(SCL_CLASS_STYLES)
class_files = {
    name: variable_files[name]
    for name in class_names
    if name in variable_files
}
missing_class_names = sorted(set(class_names) - class_files.keys())

with xr.open_dataset(selected_path, decode_coords="all") as dataset:
    if variable not in spatial_variables(dataset):
        st.error(f"{selected_path}: selected variable {variable!r} is not a spatial raster.")
        st.stop()

    data = dataset[variable]
    axes = spatial_coordinates(data)
    if axes is None:
        st.error(f"Could not identify spatial coordinates for {variable}.")
        st.stop()
    x_name, y_name = axes

    time_dim = next((name for name in ("t", "time") if name in data.dims), None)
    time_label = "Static raster"
    selected_time = None
    time_index = None
    if time_dim is not None:
        time_values = data[time_dim].values
        if len(time_values) == 0:
            st.error(f"{variable} has an empty {time_dim} dimension.")
            st.stop()
        time_dates = time_values.astype("datetime64[D]")
        time_labels = [str(value)[:10] for value in time_values]
        timeline = load_dataset_timeline(selected_dataset.name)
        periods = expected_period_starts(timeline) if timeline is not None else None
        if periods:
            # Slider follows the shared timeline, so gaps stay visible instead of shifting dates.
            if len(periods) == 1:
                chosen = periods[0]
                st.sidebar.caption(f"Time: {chosen}")
            else:
                chosen = st.sidebar.select_slider("Time", options=periods, format_func=str)
            time_label = str(chosen)
            matches = np.flatnonzero(time_dates == np.datetime64(chosen, "D"))
            if matches.size == 0:
                st.warning(
                    f"No {variable} data for {time_label}. "
                    f"This product covers {time_labels[0]} to {time_labels[-1]}."
                )
                st.stop()
            time_index = int(matches[0])
        else:
            if len(time_values) == 1:
                time_index = 0
                st.sidebar.caption(f"Time: {time_labels[time_index]}")
            else:
                time_index = st.sidebar.select_slider(
                    "Time",
                    options=list(range(len(time_values))),
                    format_func=lambda index: time_labels[index],
                )
            time_label = time_labels[time_index]
        selected_time = time_values[time_index]
        data = data.isel({time_dim: time_index})

    count_path = find_valid_count_product(selected_path)
    scene_count_path = find_scene_count_product(selected_path)
    valid_count_data = None
    scene_count = None
    if count_path is not None and selected_time is not None:
        with xr.open_dataset(count_path, decode_coords="all") as count_dataset:
            valid_count_data = matching_count_slice(
                count_dataset, "n_valid", selected_time
            )
    if scene_count_path is not None and selected_time is not None:
        with xr.open_dataset(scene_count_path, decode_coords="all") as count_dataset:
            scene_count_data = matching_count_slice(
                count_dataset, "n_images", selected_time
            )
            if scene_count_data is not None:
                scene_count = count_range(scene_count_data.values)
    elif selected_path.name == "n_images.nc" and selected_time is not None:
        scene_count = count_range(data.values)

    extra_dims = [dim for dim in data.dims if dim not in (x_name, y_name)]
    for dim in extra_dims:
        if data.sizes[dim] != 1:
            st.error(f"Cannot display {variable}: unsupported non-spatial dimension {dim!r}.")
            st.stop()
        data = data.isel({dim: 0}, drop=True)

    data = data.transpose(y_name, x_name).load()
    values = np.asarray(data.values)
    x_values = data[x_name].values
    y_values = data[y_name].values
    description = data.attrs.get("description") or dataset.attrs.get("description")
    formula = data.attrs.get("formula") or load_variable_formula(
        selected_dataset.name, variable
    )
    units = data.attrs.get("units")
    crs = dataset.rio.crs

class_stats = None
class_histograms = None
if time_dim is not None and class_files:
    product_stat = selected_path.stat()
    class_signatures = tuple(
        (
            name,
            str(path),
            path.stat().st_mtime_ns,
            path.stat().st_size,
        )
        for name, path in class_files.items()
    )
    statistics_args = (
        str(selected_path),
        variable,
        (product_stat.st_mtime_ns, product_stat.st_size),
        class_signatures,
    )
    class_stats = _cached_scl_class_statistics(
        *statistics_args,
        time_index=None,
        include_histograms=False,
    )
    class_histograms = _cached_scl_class_statistics(
        *statistics_args,
        time_index=time_index,
        include_histograms=True,
    )

dataset_key = selected_dataset.as_posix().replace("/", "_")
with st.sidebar.expander("K-means clustering"):
    st.caption(
        "Cluster pixels for the selected date using the selected variables. "
        "Choose a temporal variable above to select a date; static rasters need no date. "
        "The model fits on a sample and predicts all valid pixels; no files are written."
    )
    with st.form(f"kmeans_form_{dataset_key}"):
        cluster_variables = st.multiselect(
            "Variables (select at least two)",
            options=variables,
            key=f"kmeans_variables_{dataset_key}",
        )
        n_clusters = st.slider(
            "Number of clusters",
            min_value=2,
            max_value=10,
            value=3,
            key="kmeans_n_clusters",
        )
        action = st.selectbox(
            "Action",
            ("Run clustering", "Estimate k (elbow)"),
        )
        submit_action = st.form_submit_button("Submit")

    feature_signatures = tuple(
        (
            name,
            str(variable_files[name]),
            variable_files[name].stat().st_mtime_ns,
            variable_files[name].stat().st_size,
        )
        for name in cluster_variables
    )
    feature_signature = (
        str(selected_dataset),
        str(selected_time),
        tuple(cluster_variables),
        feature_signatures,
    )
    clustering_signature = (*feature_signature, n_clusters)
    result_key = f"kmeans_result_{dataset_key}"
    elbow_key = f"kmeans_elbow_{dataset_key}"
    if submit_action:
        if len(cluster_variables) < 2:
            st.error("Select at least two variables.")
        elif action == "Estimate k (elbow)":
            st.session_state[elbow_key] = None
            try:
                with st.spinner("Estimating cluster counts..."):
                    features = _load_clustering_features(
                        cluster_variables, variable_files, selected_time
                    )
                    elbow_result = raster_elbow_curve(
                        features,
                        max_clusters=10,
                        time_value=selected_time,
                        max_fit_samples=10_000,
                    )
                st.session_state[elbow_key] = (feature_signature, elbow_result)
            except (OSError, ValueError) as error:
                st.error(f"Could not estimate cluster counts: {error}")
        else:
            st.session_state[result_key] = None
            try:
                with st.spinner("Clustering selected raster variables..."):
                    features = _load_clustering_features(
                        cluster_variables, variable_files, selected_time
                    )
                    cluster_result = cluster_raster_features(
                        features,
                        n_clusters,
                        time_value=selected_time,
                    )
                st.session_state[result_key] = (
                    clustering_signature,
                    cluster_result,
                )
            except (OSError, ValueError) as error:
                st.error(f"Could not cluster these variables: {error}")

stored_result = st.session_state.get(result_key)
clustering_result: RasterClusterResult | None = None
if stored_result is not None and stored_result[0] == clustering_signature:
    clustering_result = stored_result[1]
stored_elbow = st.session_state.get(elbow_key)
elbow_result = None
if stored_elbow is not None and stored_elbow[0] == feature_signature:
    elbow_result = stored_elbow[1]

st.subheader(variable)
st.caption(f"{selected_dataset.name} · {time_label}")
if description or formula:
    with st.expander("Description and formula"):
        if description:
            st.markdown("**Description**")
            st.text(description)
        if formula:
            st.markdown("**Formula**")
            st.code(formula, language="text")
if scene_count_path is not None or selected_path.name == "n_images.nc":
    if scene_count is None:
        st.warning(f"No matching monthly source-image count found for {time_label}.")
    else:
        low, high = scene_count
        counts = f"{low:g}" if low == high else f"{low:g} to {high:g}"
        st.info(f"Source images selected for {time_label}: {counts}.")

finite_values = values[np.isfinite(values)]
if finite_values.size == 0:
    st.warning("This raster slice contains no finite values.")
    st.stop()

lower, upper = np.percentile(finite_values, (2, 98))
if lower == upper:
    lower, upper = float(finite_values.min()), float(finite_values.max())
    if lower == upper:
        lower -= 0.5
        upper += 0.5

figure = go.Figure(
    go.Heatmap(
        x=x_values,
        y=y_values,
        z=values,
        zmin=float(lower),
        zmax=float(upper),
        colorscale="Viridis",
        colorbar={"title": units or variable},
        hovertemplate=f"{x_name}=%{{x}}<br>{y_name}=%{{y}}<br>{variable}=%{{z}}<extra></extra>",
    )
)
figure.update_layout(
    title=f"{variable} — {time_label}",
    xaxis_title=x_name,
    yaxis_title=y_name,
    margin={"l": 20, "r": 20, "t": 50, "b": 20},
)
figure.update_yaxes(scaleanchor="x", scaleratio=1)
st.plotly_chart(figure, width="stretch")

if elbow_result is not None:
    st.subheader("Choosing k · elbow estimate")
    st.caption(
        f"Within-cluster sum of squares for k=2–{max(elbow_result.inertias)}; "
        f"fit on {elbow_result.fit_samples:,} of {elbow_result.valid_pixels:,} valid pixels. "
        "Look for where the curve starts to flatten. This is a heuristic, not a definitive "
        "answer—the best k also depends on whether the clusters are useful for your analysis."
    )
    elbow_figure = go.Figure(
        go.Scatter(
            x=list(elbow_result.inertias),
            y=list(elbow_result.inertias.values()),
            mode="lines+markers",
            hovertemplate="k=%{x}<br>inertia=%{y:.4g}<extra></extra>",
        )
    )
    elbow_figure.update_layout(
        xaxis_title="Number of clusters (k)",
        yaxis_title="Within-cluster sum of squares (inertia)",
        xaxis={"dtick": 1},
        margin={"l": 20, "r": 20, "t": 20, "b": 20},
    )
    st.plotly_chart(elbow_figure, width="stretch")

if clustering_result is not None:
    st.subheader("K-means clusters")
    if len(clustering_result.counts) < n_clusters:
        st.warning(
            f"Requested {n_clusters} clusters, but the data produced only "
            f"{len(clustering_result.counts)} non-empty clusters. Try a smaller k "
            "or different variables."
        )
    st.caption(
        f"Fitted on {clustering_result.fit_samples:,} of "
        f"{clustering_result.valid_pixels:,} valid pixels; predicted labels for all "
        "valid pixels. Invalid pixels are left unclassified."
    )
    cluster_ids = sorted(clustering_result.counts)
    palette = [
        "#636EFA",
        "#EF553B",
        "#00CC96",
        "#AB63FA",
        "#FFA15A",
        "#19D3F3",
        "#FF6692",
        "#B6E880",
        "#FF97FF",
        "#FECB52",
    ]
    display_labels = np.full(clustering_result.labels.shape, np.nan)
    colorscale = []
    for display_index, cluster_id in enumerate(cluster_ids):
        display_labels[clustering_result.labels == cluster_id] = display_index
        color = palette[display_index % len(palette)]
        colorscale.extend(
            [
                [display_index / len(cluster_ids), color],
                [(display_index + 1) / len(cluster_ids), color],
            ]
        )
    cluster_figure = go.Figure(
        go.Heatmap(
            x=clustering_result.x,
            y=clustering_result.y,
            z=display_labels,
            zmin=-0.5,
            zmax=len(cluster_ids) - 0.5,
            customdata=display_labels + 1,
            colorscale=colorscale,
            colorbar={
                "title": "Cluster",
                "tickvals": list(range(len(cluster_ids))),
                "ticktext": [f"Cluster {index + 1}" for index in range(len(cluster_ids))],
            },
            hovertemplate=(
                f"{x_name}=%{{x}}<br>{y_name}=%{{y}}"
                "<br>cluster=%{customdata:.0f}<extra></extra>"
            ),
        )
    )
    cluster_figure.update_layout(
        title=f"Pixel-wise clusters · {time_label}",
        xaxis_title=x_name,
        yaxis_title=y_name,
        margin={"l": 20, "r": 20, "t": 50, "b": 20},
    )
    cluster_figure.update_yaxes(scaleanchor="x", scaleratio=1)
    st.plotly_chart(cluster_figure, width="stretch")

    st.subheader("Feature separation")
    st.caption(
        "K-means has no native feature importance. These scores show each robust-scaled "
        "input's relative contribution to between-cluster separation in the fit sample; "
        "they are descriptive, not causal."
    )
    separation = clustering_result.feature_separation
    if sum(separation.values()) > 0:
        ordered_separation = sorted(
            separation.items(), key=lambda item: item[1], reverse=True
        )
        separation_figure = go.Figure(
            go.Bar(
                x=[name for name, _ in ordered_separation],
                y=[score for _, score in ordered_separation],
                hovertemplate="%{x}<br>relative separation=%{y:.1f}%<extra></extra>",
            )
        )
        separation_figure.update_layout(
            yaxis_title="Relative between-cluster separation (%)",
            margin={"l": 20, "r": 20, "t": 20, "b": 20},
        )
        st.plotly_chart(separation_figure, width="stretch")
    else:
        st.info("The selected features show no measurable separation in the fit sample.")

    summary_rows = []
    for display_index, cluster_id in enumerate(cluster_ids, start=1):
        count = clustering_result.counts[cluster_id]
        summary_rows.append(
            {
                "Cluster": f"Cluster {display_index}",
                "Pixels": count,
                "Share": f"{count / clustering_result.valid_pixels:.1%}",
                **{
                    f"{name} median": medians[cluster_id]
                    for name, medians in clustering_result.medians.items()
                },
            }
        )
    st.dataframe(summary_rows, hide_index=True, width="stretch")

chart_grouping = None
if time_dim is not None or clustering_result is not None:
    st.subheader(f"{variable} by class")
    chart_grouping = st.radio(
        "Class grouping",
        ("SCL classes", "K-means clusters"),
        horizontal=True,
        key=f"class_grouping_{dataset_key}_{variable}",
    )

if chart_grouping == "K-means clusters":
    if clustering_result is None:
        st.info("Run K-means for this date to see the variable grouped by cluster.")
    else:
        try:
            cluster_label_data = xr.DataArray(
                clustering_result.labels,
                dims=(y_name, x_name),
                coords={
                    y_name: clustering_result.y,
                    x_name: clustering_result.x,
                },
                name="kmeans_cluster",
            )
            cluster_stats = cluster_class_statistics(data, cluster_label_data)
        except ValueError as error:
            st.error(f"Cannot compare this variable with the K-means clusters: {error}")
        else:
            if not cluster_stats["classes"]:
                st.info("No finite pixels are shared by this variable and the clusters.")
            else:
                st.caption(
                    "Each valid pixel belongs to one hard K-means cluster, with no fractional "
                    "class weights. Histograms are normalized within each cluster. No time "
                    "series is shown because these labels were fit for this date only."
                )
                histogram = go.Figure()
                cluster_colors = [
                    "#636EFA",
                    "#EF553B",
                    "#00CC96",
                    "#AB63FA",
                    "#FFA15A",
                    "#19D3F3",
                    "#FF6692",
                    "#B6E880",
                    "#FF97FF",
                    "#FECB52",
                ]
                for display_index, (cluster_id, stats) in enumerate(
                    sorted(cluster_stats["classes"].items())
                ):
                    edges = np.asarray(stats["edges"])
                    histogram.add_trace(
                        go.Bar(
                            x=(edges[:-1] + edges[1:]) / 2,
                            y=stats["probability"],
                            width=np.diff(edges),
                            name=(
                                f"Cluster {display_index + 1} "
                                f"(support {stats['support']} px)"
                            ),
                            marker_color=cluster_colors[
                                display_index % len(cluster_colors)
                            ],
                            opacity=0.55,
                            hovertemplate=(
                                f"{variable}=%{{x}}<br>within-cluster probability=%{{y:.3f}}"
                                "<extra>%{fullData.name}</extra>"
                            ),
                        )
                    )
                histogram.update_layout(
                    title=f"Distribution by K-means cluster · {time_label}",
                    xaxis_title=f"{variable}{f' ({units})' if units else ''}",
                    yaxis_title="Within-cluster probability",
                    barmode="overlay",
                    bargap=0,
                    margin={"l": 20, "r": 20, "t": 50, "b": 20},
                )
                st.plotly_chart(histogram, width="stretch")
elif chart_grouping == "SCL classes" and time_dim is None:
    st.info("SCL comparisons need a temporal variable with an available date.")

if chart_grouping == "SCL classes" and time_dim is not None:
    st.caption(
        "Pixels contribute fractionally according to each monthly SCL fraction—no hard "
        "class threshold. Histograms are normalized within each class; values beyond the "
        "1st and 99th percentiles are included in the outer bins. Time-series lines show "
        "fraction-weighted spatial medians, which are less sensitive to isolated outliers. "
        "Legend support is in fractional pixels."
    )
    if missing_class_names:
        st.warning(
            "Missing SCL fraction rasters: "
            + ", ".join(SCL_CLASS_STYLES[name][0] for name in missing_class_names)
        )
    if class_stats is None:
        st.info("Add SCL class-fraction rasters to this dataset to see class comparisons.")
    else:
        histogram_column, series_column = st.columns(2)
        with histogram_column:
            histogram = go.Figure()
            histogram_trace_count = 0
            for class_name, stats in class_stats["classes"].items():
                monthly_histogram = class_histograms["classes"][class_name]["histograms"][0]
                if monthly_histogram is None:
                    continue
                edges = np.asarray(monthly_histogram["edges"])
                histogram.add_trace(
                    go.Bar(
                        x=(edges[:-1] + edges[1:]) / 2,
                        y=monthly_histogram["probability"],
                        width=np.diff(edges),
                        name=(
                            f"{stats['label']} "
                            f"(support {monthly_histogram['support']:.1f} px)"
                        ),
                        marker_color=stats["color"],
                        opacity=0.55,
                        hovertemplate=(
                            f"{variable}=%{{x}}<br>weighted probability=%{{y:.3f}}"
                            "<extra>%{fullData.name}</extra>"
                        ),
                    )
                )
                histogram_trace_count += 1
            if histogram_trace_count:
                histogram.update_layout(
                    title=f"Distribution · {time_label}",
                    xaxis_title=f"{variable}{f' ({units})' if units else ''}",
                    yaxis_title="Weighted probability",
                    barmode="overlay",
                    bargap=0,
                    margin={"l": 20, "r": 20, "t": 50, "b": 20},
                )
                st.plotly_chart(histogram, width="stretch")
            else:
                st.info(f"No class-weighted values are available for {time_label}.")

        with series_column:
            series = go.Figure()
            for stats in class_stats["classes"].values():
                series.add_trace(
                    go.Scatter(
                        x=class_stats["times"],
                        y=stats["medians"],
                        mode="lines+markers",
                        name=stats["label"],
                        line={"color": stats["color"]},
                        customdata=stats["support"],
                        hovertemplate=(
                            "%{x}<br>fraction-weighted median=%{y:.4g}"
                            "<br>fractional pixel support=%{customdata:.1f}"
                            "<extra>%{fullData.name}</extra>"
                        ),
                    )
                )
            series.update_layout(
                title="Time series · fraction-weighted median",
                xaxis_title="Month",
                yaxis_title=f"{variable}{f' ({units})' if units else ''}",
                margin={"l": 20, "r": 20, "t": 50, "b": 20},
            )
            series.update_xaxes(type="date")
            st.plotly_chart(series, width="stretch")

if valid_count_data is not None:
    count_axes = spatial_coordinates(valid_count_data)
    if count_axes is None:
        st.warning("The valid-observation count has no identifiable spatial coordinates.")
    else:
        count_x, count_y = count_axes
        count_data = valid_count_data.transpose(count_y, count_x)
        count_values = np.asarray(count_data.values)
        if np.any(np.isfinite(count_values)):
            count_figure = go.Figure(
                go.Heatmap(
                    x=count_data[count_x].values,
                    y=count_data[count_y].values,
                    z=count_values,
                    colorscale="Viridis",
                    colorbar={"title": "Valid images"},
                    hovertemplate=(
                        f"{count_x}=%{{x}}<br>{count_y}=%{{y}}"
                        "<br>valid images=%{z}<extra></extra>"
                    ),
                )
            )
            count_figure.update_layout(
                title=f"Valid input images per pixel — {time_label}",
                xaxis_title=count_x,
                yaxis_title=count_y,
                margin={"l": 20, "r": 20, "t": 50, "b": 20},
            )
            count_figure.update_yaxes(scaleanchor="x", scaleratio=1)
            st.plotly_chart(count_figure, width="stretch")
        else:
            st.warning(f"No valid-observation counts are available for {time_label}.")

with st.expander("Metadata"):
    st.text(f"Dataset: {selected_dataset.name}")
    st.text(f"Dimensions: {', '.join(data.dims)}")
    st.text(f"CRS: {crs or 'not recorded'}")
    st.text(f"Units: {units or 'not recorded'}")
