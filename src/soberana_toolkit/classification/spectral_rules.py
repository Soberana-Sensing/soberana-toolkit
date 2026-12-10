"""Published-rule salinity proxy classes from Sentinel-2 indices."""

import numpy as np
import xarray as xr

LEGEND = "1=NORMA;2=SALINE;3=SAND"
REFERENCE = (
    "Abdikerimova et al. (2026), A Hybrid Spatio-Temporal Model for Probabilistic Mapping of Soil "
    "Salinity in Arid Regions, IEEE Access 14, 42465-42484, "
    "doi:10.1109/ACCESS.2026.3659988"
)


def abdikerimova2026_spectral_classes(
    ndvi: xr.DataArray,
    bsi: xr.DataArray,
    ndmi: xr.DataArray,
) -> xr.DataArray:
    """Apply the Abdikerimova et al. 2026 NDVI/BSI/NDMI proxy-class rules.

    Code 0 is nodata or unknown (no rule matched). SAND uses NDVI < 0.15,
    operationalizing the paper's shared "low NDVI (< 0.15)" description for
    SALINE and SAND; it does not state a separate numeric SAND cutoff.
    """
    arrays = (ndvi, bsi, ndmi)
    if any(array.dims != ndvi.dims for array in arrays[1:]):
        raise ValueError("NDVI, BSI, and NDMI must use identical dimensions")
    ndvi, bsi, ndmi = xr.align(*arrays, join="exact", copy=False)

    valid = np.isfinite(ndvi) & np.isfinite(bsi) & np.isfinite(ndmi)
    low_ndvi = ndvi < 0.15
    saline = valid & low_ndvi & (bsi > 0.20) & (ndmi < -0.10)
    sand = valid & low_ndvi & (bsi >= 0.0) & (bsi <= 0.20) & (ndmi < 0.0)
    norma = valid & (ndvi >= 0.30) & (bsi < 0.0) & (ndmi >= -0.05)

    classes = xr.zeros_like(ndvi, dtype=np.int16)
    classes = xr.where(sand, 3, classes)
    classes = xr.where(saline, 2, classes)
    classes = xr.where(norma, 1, classes)
    classes = classes.astype(np.int16).rename("class")
    classes.attrs = {
        "long_name": "spectral salinity proxy class",
        "units": "1",
        "legend": LEGEND,
        "reference": REFERENCE,
        "rules": (
            "NORMA: NDVI >= 0.30, BSI < 0, NDMI >= -0.05; "
            "SALINE: NDVI < 0.15, BSI > 0.20, NDMI < -0.10; "
            "SAND: NDVI < 0.15, 0 <= BSI <= 0.20, NDMI < 0"
        ),
        "description": (
            "Deterministic monthly proxy classes from NDVI, BSI, and NDMI. "
            "Code 0 means nodata or no rule matched; this is not measured EC/ECe "
            "or a calibrated probability."
        ),
        "sand_ndvi_cutoff": "NDVI < 0.15, inferred from the paper's low-NDVI description",
    }
    return classes
