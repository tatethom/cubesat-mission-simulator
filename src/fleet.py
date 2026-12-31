
import json
import webbrowser
from pathlib import Path

import numpy as np
import pandas as pd
import requests
import plotly.graph_objects as go

from skyfield.api import EarthSatellite, Loader, wgs84

# PROJECT DIRECTORIES

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
RESULTS = ROOT / "results"

RESULTS.mkdir(exist_ok=True)

# REFERENCE SATELLITES

SATELLITES = {
    32785: "CO-65",
    35932: "SwissCube",
    27848: "XI-IV",
    60237: "GRBBeta",
    62394: "CroCube"
}

COLORS = [
    "#38bdf8",
    "#34d399",
    "#fbbf24",
    "#a78bfa",
    "#f87171"
]

# LOAD ASTRONOMICAL DATA

loader = Loader(str(DATA))
ts = loader.timescale()
eph = loader("de421.bsp")

# PRESERVE ORIGINAL REFERENCE ORBIT

with open(DATA / "satellite_elements.json") as file:
    original = json.load(file)[0]

reference = EarthSatellite.from_omm(ts, original)

# DOWNLOAD AND CACHE SATELLITE ELEMENTS

cache = DATA / "fleet_elements.json"

if cache.exists():

    records = json.loads(
        cache.read_text(encoding="utf-8")
    )

else:

    print("Downloading CubeSat orbital elements...")

    url = (
        "https://celestrak.org/NORAD/elements/"
        "gp.php?GROUP=cubesat&FORMAT=JSON"
    )

    response = requests.get(url, timeout=60)
    response.raise_for_status()

    records = [
        record for record in response.json()
        if int(record["NORAD_CAT_ID"]) in SATELLITES
    ]

    # Preserve the original CO-65 orbital snapshot

    records = [
        record for record in records
        if int(record["NORAD_CAT_ID"]) != 32785
    ]

    records.append(original)

    cache.write_text(
        json.dumps(records, indent=2),
        encoding="utf-8"
    )

record_lookup = {
    int(record["NORAD_CAT_ID"]): record
    for record in records
}

# COMMON SIMULATION TIMELINE

seconds = np.arange(0, 86401, 10)

times = ts.tt_jd(
    reference.epoch.tt + seconds / 86400
)

# HYPOTHETICAL GROUND STATION

station = wgs84.latlon(
    30.61,
    -96.34,
    elevation_m=100
)

MIN_ELEVATION = 10

orbit_results = []
communications_results = []
summaries = []

fig = go.Figure()

# SIMULATE ALL SATELLITES

for color, (catalog_id, name) in zip(
    COLORS, SATELLITES.items()
):

    if catalog_id not in record_lookup:

        print(f"WARNING: No orbital data for {name}")
        continue

    satellite = EarthSatellite.from_omm(
        ts,
        record_lookup[catalog_id]
    )

    age_days = abs(
        satellite.epoch.tt - reference.epoch.tt
    )

    if age_days > 7:

        print(
            f"WARNING: {name} has an orbital element "
            f"epoch {age_days:.1f} days from mission start."
        )

    print(f"\nSimulating {name}...")

    position = satellite.at(times)

    geographic = wgs84.geographic_position_of(
        position
    )

    latitude = geographic.latitude.degrees
    longitude = geographic.longitude.degrees
    altitude = geographic.elevation.km

    speed = np.linalg.norm(
        position.velocity.km_per_s,
        axis=0
    )

    sunlit = position.is_sunlit(eph)

    # GROUND STATION GEOMETRY

    relative = (satellite - station).at(times)

    elevation, azimuth, distance = relative.altaz()

    visible = elevation.degrees >= MIN_ELEVATION

    # SAVE ONE-MINUTE ORBIT DATA

    sample = slice(None, None, 6)

    orbit_df = pd.DataFrame({
        "satellite": name,
        "norad_id": catalog_id,
        "time_utc": times[sample].utc_iso(),
        "elapsed_minutes": seconds[sample] / 60,
        "latitude_deg": latitude[sample],
        "longitude_deg": longitude[sample],
        "altitude_km": altitude[sample],
        "speed_km_s": speed[sample],
        "sunlit": sunlit[sample]
    })

    orbit_results.append(orbit_df)

    # SAVE TEN-SECOND COMMUNICATION DATA

    comm_df = pd.DataFrame({
        "satellite": name,
        "norad_id": catalog_id,
        "time_utc": times.utc_iso(),
        "elapsed_minutes": seconds / 60,
        "elevation_deg": elevation.degrees,
        "azimuth_deg": azimuth.degrees,
        "range_km": distance.km,
        "communication_available": visible
    })

    communications_results.append(comm_df)

    # CALCULATE SUMMARY STATISTICS

    period = (
        2 * np.pi / satellite.model.no_kozai
    )

    sunlight_hours = np.sum(
        sunlit[:-1]
    ) * 10 / 3600

    contact_minutes = np.sum(
        visible[:-1]
    ) * 10 / 60

    summaries.append({
        "satellite": name,
        "norad_id": catalog_id,
        "epoch_utc": satellite.epoch.utc_iso(),
        "orbital_period_minutes": period,
        "inclination_deg": np.degrees(
            satellite.model.inclo
        ),
        "min_altitude_km": altitude.min(),
        "max_altitude_km": altitude.max(),
        "average_speed_km_s": speed.mean(),
        "sunlight_hours": sunlight_hours,
        "eclipse_hours": 24 - sunlight_hours,
        "contact_minutes": contact_minutes
    })

    # ADD SATELLITE TO FLEET MAP

    fig.add_trace(go.Scattergeo(
        lat=latitude[sample],
        lon=longitude[sample],
        mode="markers",
        name=name,
        marker=dict(
            size=3,
            color=color,
            opacity=0.5
        )
    ))

# EXPORT DATA

if not orbit_results:
    raise RuntimeError("No satellites were simulated.")

pd.concat(
    orbit_results,
    ignore_index=True
).to_csv(
    RESULTS / "fleet_orbit_data.csv",
    index=False
)

pd.concat(
    communications_results,
    ignore_index=True
).to_csv(
    RESULTS / "fleet_communications_data.csv",
    index=False
)

summary = pd.DataFrame(summaries)

summary.to_csv(
    RESULTS / "fleet_summary.csv",
    index=False
)

# FORMAT FLEET MAP

fig.update_layout(
    title="CubeSat Fleet — 24-Hour Orbital Ground Tracks",
    template="plotly_dark",
    paper_bgcolor="#080f1c",
    geo=dict(
        projection_type="natural earth",
        showland=True,
        landcolor="#30475e",
        showocean=True,
        oceancolor="#101b2c",
        showcountries=True,
        countrycolor="#64748b",
        bgcolor="#080f1c"
    ),
    legend=dict(
        orientation="h",
        x=0,
        y=-0.05
    )
)

output = RESULTS / "fleet_ground_track.html"

fig.write_html(output)

# PRINT RESULTS

print("\nCUBESAT FLEET ANALYSIS")
print("----------------------------------")
print(f"Satellites simulated: {len(summary)}")
print(f"Mission start: {reference.epoch.utc_iso()}")

print("\n" + summary[[
    "satellite",
    "orbital_period_minutes",
    "inclination_deg",
    "average_speed_km_s",
    "sunlight_hours",
    "contact_minutes"
]].round(2).to_string(index=False))

print("\nFleet simulation complete!")

webbrowser.open(
    output.resolve().as_uri()
)
