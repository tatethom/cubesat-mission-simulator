
import json
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from skyfield.api import EarthSatellite, Loader

# PROJECT DIRECTORIES

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
RESULTS = ROOT / "results"

DATA.mkdir(exist_ok=True)
RESULTS.mkdir(exist_ok=True)

# SPACECRAFT DESIGN PARAMETERS

SOLAR_IRRADIANCE = 1361
PANEL_AREA = 0.04
PANEL_EFFICIENCY = 0.28
ILLUMINATION_FACTOR = 0.55

BATTERY_CAPACITY = 20.0
INITIAL_SOC = 0.75
CHARGE_EFFICIENCY = 0.90
DISCHARGE_EFFICIENCY = 0.95

BASE_POWER = 2.0
PAYLOAD_POWER = 1.5
LOW_BATTERY = 20.0

# LOAD SATELLITE AND SOLAR EPHEMERIS

loader = Loader(str(DATA))
ts = loader.timescale()

with open(DATA / "satellite_elements.json") as file:
    records = json.load(file)

satellite = EarthSatellite.from_omm(ts, records[0])

ephemeris = loader("de421.bsp")

# SIMULATION TIMELINE

orbit = pd.read_csv(RESULTS / "orbit_data.csv")

seconds = orbit["elapsed_minutes"].to_numpy() * 60
hours = seconds / 3600

times = ts.tt_jd(
    satellite.epoch.tt + seconds / 86400
)

positions = satellite.at(times)

# SUNLIGHT AND ECLIPSE

sunlit = positions.is_sunlit(ephemeris)

max_solar_power = (
    SOLAR_IRRADIANCE
    * PANEL_AREA
    * PANEL_EFFICIENCY
    * ILLUMINATION_FACTOR
)

solar_power = np.where(sunlit, max_solar_power, 0.0)

power_demand = np.full(
    len(seconds),
    BASE_POWER + PAYLOAD_POWER
)

net_power = solar_power - power_demand

# BATTERY SIMULATION

battery = np.zeros(len(seconds))
unmet_energy = np.zeros(len(seconds))
curtailed_energy = np.zeros(len(seconds))

battery[0] = BATTERY_CAPACITY * INITIAL_SOC

for i in range(len(seconds) - 1):

    dt = (seconds[i + 1] - seconds[i]) / 3600
    available = battery[i]

    if net_power[i] >= 0:

        potential_charge = (
            net_power[i] * dt * CHARGE_EFFICIENCY
        )

        stored_charge = min(
            potential_charge,
            BATTERY_CAPACITY - available
        )

        battery[i + 1] = available + stored_charge

        curtailed_energy[i + 1] = (
            net_power[i] * dt
            - stored_charge / CHARGE_EFFICIENCY
        )

    else:

        required_energy = -net_power[i] * dt

        battery_withdrawal = min(
            available,
            required_energy / DISCHARGE_EFFICIENCY
        )

        battery[i + 1] = available - battery_withdrawal

        unmet_energy[i + 1] = max(
            0,
            required_energy
            - battery_withdrawal * DISCHARGE_EFFICIENCY
        )

soc = battery / BATTERY_CAPACITY * 100

# MISSION STATISTICS

interval_hours = np.diff(hours)

sunlight_hours = np.sum(
    sunlit[:-1] * interval_hours
)

eclipse_hours = hours[-1] - sunlight_hours

energy_generated = np.sum(
    solar_power[:-1] * interval_hours
)

energy_demanded = np.sum(
    power_demand[:-1] * interval_hours
)

eclipse_entries = np.sum(
    sunlit[:-1] & ~sunlit[1:]
)

# SAVE SIMULATION DATA

output = orbit.copy()

output["sunlit"] = sunlit
output["solar_power_w"] = solar_power
output["power_demand_w"] = power_demand
output["net_power_w"] = net_power
output["battery_energy_wh"] = battery
output["battery_soc_pct"] = soc
output["unmet_energy_wh"] = unmet_energy
output["curtailed_energy_wh"] = curtailed_energy

output.to_csv(
    RESULTS / "power_data.csv",
    index=False
)

# GENERATE PLOTS

fig, axes = plt.subplots(
    3, 1,
    figsize=(14, 10),
    sharex=True,
    constrained_layout=True
)

fig.suptitle(
    "CubeSat Electrical Power System — 24 Hour Simulation",
    fontsize=16,
    fontweight="bold"
)

# Sunlight and eclipse

axes[0].fill_between(
    hours,
    0,
    sunlit.astype(int),
    step="post",
    color="orange",
    alpha=0.8
)

axes[0].set_yticks([0, 1])
axes[0].set_yticklabels(["Eclipse", "Sunlight"])
axes[0].set_title("Orbital Illumination")

# Generated power and consumption

axes[1].step(
    hours,
    solar_power,
    where="post",
    label="Solar generation",
    color="darkorange"
)

axes[1].plot(
    hours,
    power_demand,
    label="Power consumption",
    color="crimson",
    linewidth=2
)

axes[1].set_ylabel("Power (W)")
axes[1].set_title("Spacecraft Power Budget")
axes[1].legend(loc="upper right")

# Battery state of charge

axes[2].plot(
    hours,
    soc,
    color="teal",
    linewidth=2,
    label="Battery charge"
)

axes[2].axhline(
    LOW_BATTERY,
    color="red",
    linestyle="--",
    label="Low battery threshold"
)

axes[2].set_ylim(0, 105)
axes[2].set_ylabel("Battery charge (%)")
axes[2].set_xlabel("Elapsed mission time (hours)")
axes[2].set_title("Battery State of Charge")
axes[2].legend(loc="lower right")

for ax in axes:
    ax.set_xlim(hours[0], hours[-1])
    ax.grid(alpha=0.25)

fig.savefig(
    RESULTS / "power_analysis.png",
    dpi=200
)

# PRINT RESULTS

print("\nCUBESAT POWER SYSTEM ANALYSIS")
print("----------------------------------")

print(f"Solar generation: {max_solar_power:.2f} W")
print(f"Power consumption: {BASE_POWER + PAYLOAD_POWER:.2f} W")
print(f"Battery capacity: {BATTERY_CAPACITY:.2f} Wh")

print(f"\nTime in sunlight: {sunlight_hours:.2f} hours")
print(f"Time in eclipse: {eclipse_hours:.2f} hours")
print(f"Eclipse entries: {eclipse_entries}")

print(f"\nEnergy generated: {energy_generated:.2f} Wh")
print(f"Energy demanded: {energy_demanded:.2f} Wh")

print(f"\nInitial battery charge: {soc[0]:.2f}%")
print(f"Minimum battery charge: {soc.min():.2f}%")
print(f"Maximum battery charge: {soc.max():.2f}%")
print(f"Final battery charge: {soc[-1]:.2f}%")

print(f"Unserved energy: {unmet_energy.sum():.4f} Wh")
print(f"Discarded solar energy: {curtailed_energy.sum():.2f} Wh")

if unmet_energy.sum() > 1e-8:
    print("\nMISSION STATUS: POWER FAILURE")
elif soc.min() < LOW_BATTERY:
    print("\nMISSION STATUS: LOW BATTERY WARNING")
else:
    print("\nMISSION STATUS: POWER SYSTEM PASS")

print("\nResults saved in the results folder.")

plt.show()
