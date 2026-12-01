# data/

Inputs of the study. The code only reads from this folder; every output goes to `results/`.

```
data/
├── raw/
│   ├── features.csv        597 inventory points: target + 16 conditioning factors
│   ├── flood_n_flood.csv   same points (row-aligned) with projected coordinates
│   └── Scores.csv          information gain ratio of the 14 candidate factors
├── splits/
│   ├── fixed_split.json    row indices of the shared 70/30 split (seed 42)
│   ├── train_fixed.csv     417 development rows (features + target + coordinates)
│   └── test_fixed.csv      180 held-out test rows
└── external/               large inputs kept out of git (see external/README.md)
```

## Study area and inventory

Wadi M'Zab catchment, Ghardaïa, Algeria (≈1,642 km², UTM zone 31N). The 597 GPS-surveyed
points (299 flood, 298 non-flood) come from the 2008 and 2014 flood events (DRE, civil
protection, OPVM). All factors were sampled on a 30 m grid.

## Columns of `features.csv`

| Column | Factor | Type | Used |
| --- | --- | --- | --- |
| `fld_n_fld` | target: 1 = flood, 0 = non-flood | binary | target |
| `DEM` | elevation (SRTM 30 m), m | continuous | yes |
| `Slope1` | slope gradient, degrees | continuous | yes |
| `Aspect1` | terrain aspect, degrees | continuous | yes |
| `Curvature1` | plan curvature | continuous | yes |
| `HillShade1` | topographic hillshade | continuous | yes |
| `TPI` | topographic position index | continuous | yes |
| `TWI1` | topographic wetness index | continuous | yes |
| `STI` | sediment transport index | continuous | yes |
| `Hdistance1` | horizontal distance to the channel network, m | continuous | yes |
| `NDVI0` | normalised difference vegetation index | continuous | yes |
| `rainfall1` | rainfall proxy: mean precipitation 2001–2020 (GPM IMERG), resampled to 30 m | continuous | yes |
| `lithology_raster` | lithology class (codes 1–3) | categorical | yes (one-hot) |
| `LULC1` | land use / land cover (codes 2, 5, 7, 8, 11; Esri 10 m) | categorical | yes (one-hot) |
| `Acc2` | flow accumulation | continuous | excluded (collinear with TWI) |
| `SPI` | stream power index | continuous | excluded (VIF pre-screen) |
| `TRI` | terrain ruggedness index | continuous | excluded (VIF pre-screen) |

The first, unnamed column of `features.csv` is a row index and is ignored.

`flood_n_flood.csv` repeats these columns and adds `fid`, `id`, `long`, `lat`. Despite
their names, `long`/`lat` are **projected UTM 31N coordinates in metres**. They are used
only to build the spatial cross-validation blocks.

`Scores.csv` uses short factor names (`H_distance` = `Hdistance1`, `Accumualtion` =
`Acc2`, ...). `ffsm.preprocessing.screening_by_partition` maps them to the column names.

## Where the split comes from

`ffsm.preprocessing.make_fixed_split` creates the split with a stratified, shuffled
`train_test_split` (test size 0.30, seed 42). Every model reads `fixed_split.json`, so the
ViT, FTT and RF are trained and tested on exactly the same rows.
