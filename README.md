# CubeSat Mission Simulator
### Autonomous spacecraft operations and fault management

**Tate Thomas | Independent aerospace engineering portfolio project | December 2026**

A Python-based systems simulation integrating five real-satellite reference orbits, hypothetical spacecraft hardware, battery and solar degradation, thermal behavior, ground contact, data storage and rule-based autonomous fault protection. The simulations are not operational satellite telemetry or flight-qualified hardware predictions.

[Open the live interactive Mission Control dashboard](https://tatethom.github.io/cubesat-mission-simulator/) · [Engineering technical report (PDF)](docs/CubeSat_Technical_Report.pdf) · [Validation results](results/validation_report.csv)

The dashboard is published through GitHub Pages. For offline use, download `docs/index.html` and open it in a current Chrome or Edge browser. GitHub's ordinary file viewer does not execute the dashboard. Internet connectivity may be needed for geographic map outlines.

## Results at a glance

| Metric | Result |
|---|---:|
| Reference orbits | 5 |
| Designs | 5 |
| Hardware ages | 0–5 years |
| Scenarios | 400 |
| Telemetry samples (including endpoints) | 576,400 |
| Output consistency checks | 69 passed, 0 failed, 1 skipped |
| Unprotected / protected failures | 81 / 1 |
| Failure rate | 40.5% → 0.5% |
| Relative reduction in failures | 98.77% |

| Controller | PASS | WARNING | FAIL | Mean payload-equivalent hours | Mean downlink (MB) |
|---|---:|---:|---:|---:|---:|
| Unprotected | 56 | 63 | 81 | 19.21 | 1.35 |
| Protected | 56 | 143 | 1 | 13.09 | 1.27 |

Protection changes many failures into warnings by shedding loads; it does not increase the number of passes. It reduces payload availability on average, and one protected reduced-solar case still fails. Neither failure frequency nor reduction is a field-reliability estimate.

![Integrated comparison of protected and unprotected CO-65 high-demand missions at year five](results/operations_analysis.png)

## System design

- **Orbital reference:** Skyfield/SGP4 using cached CelesTrak OMM elements for CO-65, SwissCube, XI-IV, GRBBeta and CroCube. Common 24-hour epoch starts 2026-12-30 23:06:14 UTC; 60-second spacecraft integration and 10-second contact geometry. The snapshots are stored in `data/`.
- **Power:** sunlight/eclipses, battery charge/discharge efficiencies of 90%/95%, 75% initial state of charge, 3% annual compounded solar degradation, 5% annual calendar battery loss and an assumed cycle-aging model.
- **Thermal:** single lumped thermal mass, solar/albedo/Earth and internal heating, radiative heat rejection; not a component-level thermal model.
- **Communications:** hypothetical ground station at College Station (30.61° N, 96.34° W, 100 m), 10° elevation mask, 9.6 kb/s ideal link, 16 MB storage; downlink also requires available energy and stored data.
- **Control:** safe mode, thermal protection, power saving, heater hysteresis, and load prioritization. The advanced controller is deterministic and rule-based, not machine learning. Both controller variants retain Configuration E's original smart scheduling logic.
- **Faults:** year-five-only 50% solar generation loss or 30% battery capacity and accessible stored energy loss at mission hour 8.
- **Matrix:** 5 orbits × 5 designs × 6 ages × 2 controller variants = 300 nominal cases; 5 × 5 × 2 × 2 = 100 single-fault cases.

| Design | Solar area (cm²) | Battery (Wh) | Payload rating (W) |
|---|---:|---:|---:|
| A — Baseline | 400 | 20 | 1.5 |
| B — Reduced Solar | 200 | 20 | 1.5 |
| C — Larger Battery | 400 | 30 | 1.5 |
| D — High Demand | 400 | 20 | 7 |
| E — Smart Management | 400 | 20 | 7 |

## Run locally (Windows PowerShell)

Python 3.11 was used for the original project. The supplied dependency snapshot has been retained in UTF-8.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python test_setup.py
```

The release includes the validated input and output CSVs, so you can immediately recheck the exported simulation and rebuild the dashboard without fetching orbital data:

```powershell
python src/validation_v2.py
python src/dashboard_v2.py
```

The dashboard generator opens `results/mission_control_v2.html`. To update the GitHub Pages copy after regeneration:

```powershell
Copy-Item results/mission_control_v2.html docs/index.html -Force
```

To rerun the integrated model from the bundled fleet and design outputs, then validate it:

```powershell
python src/operations_validated.py
python src/validation_v2.py
python src/dashboard_v2.py
```

Close matplotlib windows after each plotting stage. If desired, rebuild all stages in this order:

```powershell
python src/orbit.py
python src/power.py
python src/communications.py
python src/trade_study.py
python src/fleet.py
python src/lifetime.py
python src/thermal.py
python src/operations_validated.py
python src/validation_v2.py
python src/dashboard_v2.py
```

The first full rebuild downloads the DE421 solar ephemeris through Skyfield if it is not cached. Cached orbital elements preserve the original comparison epoch. Deleting them fetches a different snapshot and changes the results.

## Repository layout

```text
data/          Cached orbital element snapshots
docs/          Publishable standalone dashboard and technical report
src/           Simulation, visualization, and validation scripts
results/       Validated data, summary tables, and analysis graphics
test_setup.py  Dependency check
```

`operations_validated.py` and `validation_v2.py` are the final integrated pipeline. The earlier `operations.py`, `validation.py` and `dashboard.py` are retained for development history; use the final versions for reproducible analysis. Large intermediate lifetime/thermal timelines are excluded and regenerated by their scripts.

## Validation and limitations

The validator checks scenario completeness, state bounds, geometry, summary reconciliation, energy and data conservation, aging monotonicity, fault timing and classification rules. One check remains skipped: independent battery aging calibration requires measured cell test data. A scenario classified FAIL is an expected simulation finding, not necessarily a validation-test failure.

The same reference-day illumination and contact geometry is reused at every hardware age. This is not continuous five-year orbit or thermal propagation. Battery cycle aging is extrapolated from representative-day withdrawal. No detailed RF link budget, attitude dynamics, battery chemistry, hardware test, uncertainty distribution, or flight qualification is claimed. The assumed mission thresholds and faults are engineering study parameters rather than requirements from actual spacecraft.

## Data and tools

- Orbital element snapshots: CelesTrak, `https://celestrak.org/NORAD/elements/`; see cached OMM records for epoch and NORAD identifiers.
- Solar ephemeris: NASA/JPL DE421 through Skyfield's loader.
- Libraries: Skyfield, SGP4, NumPy, pandas, Matplotlib, Plotly and Requests.
- Source of all reported metrics: `results/operations_summary.csv`, `results/operations_timeseries.csv.gz`, and `results/validation_report.csv`.

This is an independent student portfolio project, not sponsored or endorsed by the satellite operators or Texas A&M. No project license has been selected.
