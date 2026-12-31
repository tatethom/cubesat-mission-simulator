
from pathlib import Path
import json
import requests
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import plotly.graph_objects as go
from skyfield.api import EarthSatellite, load, wgs84

# Project directories
ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
RESULTS = ROOT / "results"

DATA.mkdir(exist_ok=True)
RESULTS.mkdir(exist_ok=True)

# Download real CubeSat orbital data
SATELLITE_ID = 32785
URL = (
    "https://celestrak.org/NORAD/elements/gp.php"
    f"?CATNR={SATELLITE_ID}&FORMAT=JSON"
)

data_file = DATA / "satellite_elements.json"

if not data_file.exists():
    response = requests.get(URL, timeout=30)
    response.raise_for_status()

    records = response.json()

    if not isinstance(records, list) or not records:
        raise ValueError("No satellite data received.")

    data_file.write_text(
        json.dumps(records, indent=2),
        encoding="utf-8"
    )
else:
    records = json.loads(
        data_file.read_text(encoding="utf-8")
    )

# Initialize satellite
ts = load.timescale()
satellite = EarthSatellite.from_omm(ts, records[0])

# Simulate 24 hours in 60-second intervals
duration_hours = 24
step_seconds = 60

seconds = np.arange(
    0, duration_hours * 3600 + 1, step_seconds
)

times = ts.tt_jd(
    satellite.epoch.tt + seconds / 86400
)

# Calculate satellite position and velocity
position = satellite.at(times)
geographic = wgs84.geographic_position_of(position)

latitude = geographic.latitude.degrees
longitude = geographic.longitude.degrees
altitude = geographic.elevation.km

speed = np.linalg.norm(
    position.velocity.km_per_s, axis=0
)

# Store simulation results
df = pd.DataFrame({
    "time_utc": times.utc_iso(),
    "elapsed_minutes": seconds / 60,
    "latitude_deg": latitude,
    "longitude_deg": longitude,
    "altitude_km": altitude,
    "speed_km_s": speed
})

df.to_csv(RESULTS / "orbit_data.csv", index=False)

# Calculate orbital characteristics
period = 2 * np.pi / satellite.model.no_kozai
inclination = np.degrees(satellite.model.inclo)

print("\nCUBESAT ORBITAL ANALYSIS")
print("-" * 35)
print(f"Satellite: {satellite.name}")
print(f"Epoch: {satellite.epoch.utc_iso()}")
print(f"Orbital period: {period:.2f} minutes")
print(f"Inclination: {inclination:.2f} degrees")
print(f"Minimum altitude: {altitude.min():.2f} km")
print(f"Maximum altitude: {altitude.max():.2f} km")
print(f"Average speed: {speed.mean():.2f} km/s")
print(f"Data points: {len(df)}")

# Generate altitude graph
plt.figure(figsize=(12, 5))
plt.plot(seconds / 3600, altitude)
plt.title("CubeSat Altitude vs Time")
plt.xlabel("Mission Time (hours)")
plt.ylabel("Altitude (km)")
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(RESULTS / "altitude.png", dpi=200)
plt.close()

# Generate interactive ground track
fig = go.Figure(go.Scattergeo(
    lat=latitude,
    lon=longitude,
    mode="markers",
    marker=dict(
        size=4,
        color=seconds / 3600,
        colorscale="Viridis",
        colorbar=dict(title="Hours"),
        showscale=True
    )
))

fig.update_geos(
    projection_type="natural earth",
    showland=True,
    showcountries=True,
    showocean=True
)

fig.update_layout(
    title="CubeSat Ground Track — 24 Hour Simulation"
)

fig.write_html(
    str(RESULTS / "ground_track.html"),
    auto_open=True
)

print("\nOrbital simulation complete!")
print("Results saved in the results folder.")
