# OceanTraceAI

**AI-powered maritime intelligence platform for oil-spill detection, drift reconstruction and vessel attribution.**

OceanTraceAI detects oil spills in Sentinel-1 SAR imagery with a U-Net, backtracks the spill to a probable source using ocean-current and wind data, and ranks candidate vessels from AIS tracks using an explainable, multi-factor evidence score. Results are shown on an interactive map dashboard and exported as an investigation report.

**Stack:** PyTorch · U-Net · Sentinel-1 SAR · AIS · Copernicus ocean/wind data · FastAPI · Leaflet

## Screenshots

### Interactive dashboard
Detected slick, backward drift path to the estimated origin, candidate vessel positions and a ranked suspect list.

![Dashboard](docs/dashboard.png)

### Investigation report
Per-factor evidence scores for each candidate vessel, the six-stage pipeline, and the investigative conclusion.

![Investigation report](docs/report.png)

*Both screenshots use synthetic AIS data for attribution testing.*

---

## Project status

OceanTraceAI is a **working prototype**. Please read this before relying on any output:

- **Spill detection** runs on real Sentinel-1 SAR scenes.
- **Vessel attribution has been tested with synthetic AIS data.** The vessel names, MMSI numbers and scores in the demo dashboard and report are generated for testing the scoring logic. They do not describe real ships.
- Attribution output is a **ranked list of candidate vessels**, meant as an *investigative lead*. It is **not** a definitive finding of responsibility.

---

## Features

- **SAR spill segmentation:** a U-Net model segments probable oil-slick regions in Sentinel-1 backscatter imagery.
- **Spill geometry:** the predicted mask is converted into spatial information: area, perimeter and centroid coordinates.
- **Environmental backtracking:** historical Copernicus ocean-current and wind data are used to estimate the probable spill origin by backward drift modelling, and to estimate forward drift.
- **AIS candidate filtering:** vessel tracks are filtered by the spatial and temporal window around the estimated source.
- **Explainable evidence scoring:** each candidate receives sub-scores for proximity, temporal alignment, trajectory behaviour, AIS anomalies (for example transponder switched off, or sudden speed drop and loitering) and environmental consistency, combined into a final evidence score.
- **Interactive dashboard:** a Leaflet map shows the detected slick, the backward drift path, the estimated origin and candidate vessel positions, alongside a ranked suspect list.
- **Investigation report:** a generated report summarizes the ranking and the pipeline for a human investigator.

---

## How it works

```
Sentinel-1 SAR scene
        │
        ▼
 01  Satellite detection ── U-Net segmentation ──► spill mask
        │
        ▼
 02  Geometry ── area, perimeter, centroid
        │
        ▼
 03  Environmental backtracking ── Copernicus currents + wind
        │        ├─► probable source location (backward drift)
        │        └─► forward drift estimate
        ▼
 04  AIS filtering ── spatial + temporal window around the source
        │
        ▼
 05  Evidence scoring ── proximity · temporal · trajectory · AIS anomaly · environmental
        │
        ▼
 06  Investigator output ── ranked candidates, dashboard, report
```

---

## Results

| Metric | Score |
|---|---|
| Dice | 0.81 |
| IoU | 0.68 |

Measured on an unseen validation scene. Validation was done on a single scene, so these numbers should not be read as general performance across all sea and weather conditions.

---

## Tech stack

| Area | Libraries |
|---|---|
| Deep learning | PyTorch, torchvision |
| SAR / raster processing | rasterio, OpenCV, NumPy, SciPy |
| Geospatial analysis | GeoPandas, Shapely, pyproj, pyogrio |
| Ocean and wind data (NetCDF) | xarray, netCDF4, cftime |
| Data handling and ML utilities | pandas, scikit-learn, h5py |
| API | FastAPI, Uvicorn, Pydantic |
| Visualization | Matplotlib, Leaflet (dashboard) |

All Python dependencies are pinned in `requirements.txt`.

---

## Project structure

```
OceanTraceAI/
├── backend/          # detection, geometry, drift reconstruction, AIS attribution, FastAPI API
├── frontend/         # interactive Leaflet dashboard
├── requirements.txt  # pinned Python dependencies
├── .gitignore
└── README.md
```

---

## Setup

Python 3.11+ is recommended.

```bash
git clone https://github.com/vartikaa49/OceanTraceAI.git
cd OceanTraceAI
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

### Data you need

Large data and model files are not stored in this repository.

- **Sentinel-1 SAR scenes:** free from the Copernicus Data Space Ecosystem. VV and VH backscatter bands are used.
- **Ocean currents and wind:** free from Copernicus (Marine Service and Climate Data Store), downloaded as NetCDF.
- **AIS data:** the prototype uses synthetic AIS tracks for attribution testing. Real AIS data can be plugged in by providing vessel positions with MMSI, timestamp, latitude, longitude, speed and course.
- **Model weights:** place the trained U-Net weights where the backend expects them (see `backend/`).

---

## Usage

Start the backend API:

```bash
uvicorn backend.main:app --reload
```

Open the dashboard from the `frontend/` folder in your browser. It reads the results served by the API.

Typical workflow:

1. Run U-Net inference on a Sentinel-1 scene to produce a spill mask.
2. Compute spill geometry (area, perimeter, centroid).
3. Run environmental backtracking to estimate the probable source.
4. Run AIS attribution to rank candidate vessels.
5. View the map and ranked list in the dashboard, or export the investigation report.

---

## Example output

For a processed scene, the system produces:

- a predicted spill mask (GeoTIFF and PNG)
- a geometry summary (area, perimeter, centroid) as CSV
- a validation figure comparing SAR bands and the predicted mask
- a ranked candidate vessel table with per-factor evidence scores
- an HTML investigation report

---

## Future work

- Evaluate on more Sentinel-1 scenes across different sea and weather conditions.
- Integrate real AIS data for attribution.
- Add uncertainty estimates for the backtracked source location.
- Deploy the platform as a hosted service.

---

## Authors

- **Vartika Tiwari** ([@vartikaa49](https://github.com/vartikaa49)): B.Tech CSE (Data Science)




---

## Disclaimer

OceanTraceAI is a research and educational prototype. Its outputs are computational leads for human investigators and must not be treated as legal evidence or a definitive attribution of responsibility.
