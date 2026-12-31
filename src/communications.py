
import json
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from skyfield.api import EarthSatellite, load, wgs84

# PROJECT DIRECTORIES

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
RESULTS = ROOT / "results"

RESULTS.mkdir(exist_ok=True)

# GROUND STATION PARAMETERS

STATION_NAME = "College Station, Texas A&M"

LATITUDE = 30.61
LONGITUDE = -96.34
STATION_ALTITUDE = 100

MIN_ELEVATION = 10
DOWNLINK_RATE = 9600

STEP_SECONDS = 10

# LOAD SATELLITE

ts = load.timescale()

with open(DATA / "satellite_elements.json") as file:
    records = json.load(file)

satellite = EarthSatellite.from_omm(ts, records[0])

station = wgs84.latlon(
    LATITUDE,
    LONGITUDE,
    elevation_m=STATION_ALTITUDE
)

# SIMULATION TIMELINE

seconds = np.arange(0, 86400 + STEP_SECONDS, STEP_SECONDS)
hours = seconds / 3600

times = ts.tt_jd(
    satellite.epoch.tt + seconds / 86400
)

# CALCULATE SATELLITE POSITION RELATIVE TO STATION

relative_position = (satellite - station).at(times)

altitude, azimuth, distance = relative_position.altaz()

elevation_deg = altitude.degrees
azimuth_deg = azimuth.degrees
range_km = distance.km

# DETERMINE COMMUNICATION WINDOWS

visible = elevation_deg >= MIN_ELEVATION

transitions = np.diff(
    np.r_[0, visible.astype(int), 0]
)

starts = np.where(transitions == 1)[0]
ends = np.where(transitions == -1)[0] - 1

passes = []

for pass_number, (start, end) in enumerate(
    zip(starts, ends), start=1
):

    # Interpolate threshold crossings
    if start > 0:
        fraction = (
            (MIN_ELEVATION - elevation_deg[start - 1])
            / (elevation_deg[start] - elevation_deg[start - 1])
        )

        aos_seconds = seconds[start - 1] + fraction * STEP_SECONDS

    else:
        aos_seconds = seconds[0]

    if end < len(seconds) - 1:
        fraction = (
            (MIN_ELEVATION - elevation_deg[end])
            / (elevation_deg[end + 1] - elevation_deg[end])
        )

        los_seconds = seconds[end] + fraction * STEP_SECONDS

    else:
        los_seconds = seconds[-1]

    duration_seconds = los_seconds - aos_seconds

    peak_index = start + np.argmax(
        elevation_deg[start:end + 1]
    )

    max_elevation = elevation_deg[peak_index]

    min_range = np.min(
        range_km[start:end + 1]
    )

    # Idealized downlink capacity in decimal MB
    data_mb = (
        DOWNLINK_RATE * duration_seconds
        / 8 / 1_000_000
    )

    aos = ts.tt_jd(
        satellite.epoch.tt + aos_seconds / 86400
    )

    los = ts.tt_jd(
        satellite.epoch.tt + los_seconds / 86400
    )

    passes.append({
        "pass_number": pass_number,
        "aos_utc": aos.utc_iso(),
        "los_utc": los.utc_iso(),
        "start_hour": aos_seconds / 3600,
        "end_hour": los_seconds / 3600,
        "duration_minutes": duration_seconds / 60,
        "max_elevation_deg": max_elevation,
        "min_range_km": min_range,
        "estimated_data_mb": data_mb,
        "boundary_clipped": (
            start == 0 or end == len(seconds) - 1
        )
    })

# SAVE COMMUNICATION DATA

pass_columns = [
    "pass_number",
    "aos_utc",
    "los_utc",
    "start_hour",
    "end_hour",
    "duration_minutes",
    "max_elevation_deg",
    "min_range_km",
    "estimated_data_mb",
    "boundary_clipped"
]

pass_df = pd.DataFrame(passes, columns=pass_columns)

pass_df.to_csv(
    RESULTS / "ground_station_passes.csv",
    index=False
)

tracking_df = pd.DataFrame({
    "time_utc": times.utc_iso(),
    "elapsed_minutes": seconds / 60,
    "elevation_deg": elevation_deg,
    "azimuth_deg": azimuth_deg,
    "range_km": range_km,
    "communication_available": visible
})

tracking_df.to_csv(
    RESULTS / "communications_data.csv",
    index=False
)

# GENERATE COMMUNICATION GRAPHS

fig, axes = plt.subplots(
    3, 1,
    figsize=(14, 10),
    constrained_layout=True
)

fig.suptitle(
    "CubeSat Ground Station Communications — Texas A&M",
    fontsize=16,
    fontweight="bold"
)

# GRAPH 1: ELEVATION ANGLE

axes[0].plot(
    hours,
    elevation_deg,
    color="royalblue",
    linewidth=1.2
)

axes[0].axhline(
    MIN_ELEVATION,
    color="red",
    linestyle="--",
    label="Minimum elevation"
)

axes[0].fill_between(
    hours,
    MIN_ELEVATION,
    elevation_deg,
    where=visible,
    interpolate=True,
    color="green",
    alpha=0.3
)

axes[0].set_xlim(0, 24)
axes[0].set_ylim(-90, 90)
axes[0].set_ylabel("Elevation (degrees)")
axes[0].set_xlabel("Mission time (hours)")
axes[0].set_title("Satellite Elevation Over Ground Station")
axes[0].legend(loc="upper right")

# GRAPH 2: COMMUNICATION WINDOWS

for _, row in pass_df.iterrows():

    axes[1].axvspan(
        row["start_hour"],
        row["end_hour"],
        color="seagreen",
        alpha=0.85
    )

axes[1].set_xlim(0, 24)
axes[1].set_ylim(0, 1)
axes[1].set_yticks([])
axes[1].set_xlabel("Mission time (hours)")
axes[1].set_title("Available Communication Windows")

# GRAPH 3: LONGEST COMMUNICATION WINDOW

if not pass_df.empty:

    best_pass = pass_df.loc[
        pass_df["duration_minutes"].idxmax()
    ]

    selected = (
        (hours >= best_pass["start_hour"] - 0.05)
        & (hours <= best_pass["end_hour"] + 0.05)
    )

    relative_minutes = (
        hours[selected] - best_pass["start_hour"]
    ) * 60

    axes[2].plot(
        relative_minutes,
        elevation_deg[selected],
        color="royalblue",
        linewidth=2
    )

    axes[2].axhline(
        MIN_ELEVATION,
        color="red",
        linestyle="--",
        label="Minimum elevation"
    )

    axes[2].axvspan(
        0,
        best_pass["duration_minutes"],
        color="green",
        alpha=0.15
    )

    axes[2].set_title(
        f'Longest Pass — Pass {int(best_pass["pass_number"])}'
    )

    axes[2].set_ylabel("Elevation (degrees)")
    axes[2].set_xlabel("Time from start of window (minutes)")
    axes[2].legend()

else:
    axes[2].text(
        0.5, 0.5,
        "No communication windows detected",
        ha="center",
        va="center",
        transform=axes[2].transAxes
    )

for ax in axes:
    ax.grid(alpha=0.25)

fig.savefig(
    RESULTS / "communications_analysis.png",
    dpi=200
)

# PRINT MISSION RESULTS

total_contact = pass_df["duration_minutes"].sum()
total_data = pass_df["estimated_data_mb"].sum()

print("\nCUBESAT COMMUNICATIONS ANALYSIS")
print("----------------------------------")

print(f"Ground station: {STATION_NAME}")
print(f"Satellite: {satellite.name}")
print(f"Minimum elevation: {MIN_ELEVATION} degrees")

print(f"\nCommunication windows: {len(pass_df)}")
print(f"Total contact time: {total_contact:.2f} minutes")
print(f"Contact percentage: {total_contact / 1440 * 100:.2f}%")
print(f"Ideal data downlink: {total_data:.2f} MB")

if not pass_df.empty:

    print(
        f"Longest pass: "
        f"{pass_df['duration_minutes'].max():.2f} minutes"
    )

    print(
        f"Maximum elevation: "
        f"{pass_df['max_elevation_deg'].max():.2f} degrees"
    )

    print(
        f"Closest range: "
        f"{pass_df['min_range_km'].min():.2f} km"
    )

    print("\nINDIVIDUAL COMMUNICATION WINDOWS")
    print("----------------------------------")

    print(pass_df[[
        "pass_number",
        "aos_utc",
        "los_utc",
        "duration_minutes",
        "max_elevation_deg",
        "estimated_data_mb"
    ]].round(2).to_string(index=False))

print("\nResults saved in the results folder.")

plt.show()
