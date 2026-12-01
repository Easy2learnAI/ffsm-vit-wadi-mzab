# data/external/

Large inputs that are **not stored in git**. They are needed only for the basin-wide
susceptibility scores (`ffsm.mapping.predict_basin`) and, through them, for the zonation
shares computed by `ffsm.evaluation.audit_runs`. Copy the file here under exactly this
name:

| File | Size | What it is |
| --- | --- | --- |
| `All_Datapoints.csv` | ≈293 MB | every 30 m cell of the basin, with the factor columns of `data/raw/features.csv` (the lithology column is truncated to `lithology_` by the shapefile export) plus `X`, `Y` in UTM 31N. Cells with a missing factor are dropped. |

It was produced in GIS from the factor rasters (DEM, slope, aspect, curvature, hillshade,
TPI, TWI, STI, distance to channel, NDVI, rainfall, lithology, LULC) by sampling every
raster at the cell centres.

To keep it elsewhere, set `FFSM_DATA_DIR` to a folder containing `raw/`, `splits/` and
`external/`.
