
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# PROJECT DIRECTORIES

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"

# LOAD EXISTING SIMULATION DATA

fleet = pd.read_csv(
    RESULTS / "fleet_orbit_data.csv"
)

designs = pd.read_csv(
    RESULTS / "trade_study_summary.csv"
)

# AGING ASSUMPTIONS

SOLAR_ANNUAL_LOSS = 0.03
BATTERY_CALENDAR_LOSS = 0.05

CYCLE_LIFE = 1500
CYCLE_RETENTION = 0.80

MISSION_YEARS = range(6)

INITIAL_SOC = 0.75
LOW_BATTERY = 20

# ELECTRICAL SYSTEM PARAMETERS

SOLAR_IRRADIANCE = 1361
PANEL_EFFICIENCY = 0.28
ILLUMINATION_FACTOR = 0.55

BASE_POWER = 2.0

CHARGE_EFFICIENCY = 0.90
DISCHARGE_EFFICIENCY = 0.95

# DEGRADATION MODEL

def degradation(year, cycles):

    solar_health = (
        1 - SOLAR_ANNUAL_LOSS
    ) ** year

    calendar_health = (
        1 - BATTERY_CALENDAR_LOSS
    ) ** year

    cycle_health = (
        CYCLE_RETENTION
        ** (cycles / CYCLE_LIFE)
    )

    battery_health = (
        calendar_health * cycle_health
    )

    return solar_health, battery_health


# DAILY POWER SIMULATION

def simulate_day(orbit, design, year, cycles):

    minutes = orbit["elapsed_minutes"].to_numpy()
    hours = minutes / 60
    dt = np.diff(hours)

    sunlit = (
        orbit["sunlit"]
        .astype(str)
        .str.lower()
        .eq("true")
        .to_numpy()
    )

    solar_health, battery_health = degradation(
        year, cycles
    )

    nominal_capacity = float(
        design["battery_capacity_wh"]
    )

    usable_capacity = (
        nominal_capacity * battery_health
    )

    panel_area = (
        design["solar_area_cm2"] / 10000
    )

    payload_rating = float(
        design["payload_rating_w"]
    )

    smart_management = str(
        design["configuration"]
    ).startswith("E")

    # Solar output after aging

    max_solar = (
        SOLAR_IRRADIANCE
        * PANEL_EFFICIENCY
        * ILLUMINATION_FACTOR
        * panel_area
        * solar_health
    )

    solar_power = np.where(
        sunlit, max_solar, 0.0
    )

    battery = np.zeros(len(hours))

    battery[0] = (
        usable_capacity * INITIAL_SOC
    )

    demand = np.zeros(len(dt))
    unmet = np.zeros(len(dt))
    discarded = np.zeros(len(dt))

    withdrawn = np.zeros(len(dt))
    losses = np.zeros(len(dt))
    payload_energy = np.zeros(len(dt))

    enabled = False

    for i in range(len(dt)):

        soc = battery[i] / usable_capacity

        # SMART POWER MANAGEMENT

        if smart_management:

            if not sunlit[i] or soc <= 0.85:
                enabled = False

            elif soc >= 0.95:
                enabled = True

            payload = (
                payload_rating if enabled else 0.0
            )

        else:

            payload = payload_rating

        demand[i] = BASE_POWER + payload

        net = solar_power[i] - demand[i]

        # CHARGING

        if net >= 0:

            excess = net * dt[i]

            stored = min(
                excess * CHARGE_EFFICIENCY,
                usable_capacity - battery[i]
            )

            battery[i + 1] = battery[i] + stored

            discarded[i] = max(
                0,
                excess - stored / CHARGE_EFFICIENCY
            )

            losses[i] = (
                stored / CHARGE_EFFICIENCY - stored
            )

        # DISCHARGING

        else:

            required = -net * dt[i]

            withdrawal = min(
                battery[i],
                required / DISCHARGE_EFFICIENCY
            )

            battery[i + 1] = (
                battery[i] - withdrawal
            )

            withdrawn[i] = withdrawal

            supplied = (
                withdrawal * DISCHARGE_EFFICIENCY
            )

            unmet[i] = max(
                0,
                required - supplied
            )

            losses[i] = withdrawal - supplied

        # ESSENTIAL SYSTEMS HAVE PRIORITY

        delivered = (
            demand[i] * dt[i] - unmet[i]
        )

        payload_energy[i] = max(
            0,
            delivered - BASE_POWER * dt[i]
        )

    # BATTERY STATE OF CHARGE

    soc = battery / usable_capacity * 100

    # CALCULATE BATTERY CYCLING

    daily_cycles = (
        withdrawn.sum() / nominal_capacity
    )

    # ENERGY ACCOUNTING

    generated_wh = np.sum(
        solar_power[:-1] * dt
    )

    demanded_wh = np.sum(demand * dt)

    delivered_wh = (
        demanded_wh - unmet.sum()
    )

    balance_error = (
        generated_wh
        + battery[0]
        - delivered_wh
        - discarded.sum()
        - losses.sum()
        - battery[-1]
    )

    assert abs(balance_error) < 1e-6, (
        f"Energy balance error: {balance_error}"
    )

    # MISSION STATUS

    if unmet.sum() > 1e-8:

        status = "FAIL"

    elif soc.min() < LOW_BATTERY:

        status = "WARNING"

    else:

        status = "PASS"

    summary = {
        "satellite": orbit["satellite"].iloc[0],
        "configuration": design["configuration"],
        "mission_age_years": year,
        "solar_health_pct": solar_health * 100,
        "battery_health_pct": battery_health * 100,
        "usable_battery_wh": usable_capacity,
        "max_solar_power_w": max_solar,
        "accumulated_cycles": cycles,
        "daily_equivalent_cycles": daily_cycles,
        "energy_generated_wh": generated_wh,
        "energy_demanded_wh": demanded_wh,
        "unserved_energy_wh": unmet.sum(),
        "discarded_energy_wh": discarded.sum(),
        "conversion_losses_wh": losses.sum(),
        "minimum_soc_pct": soc.min(),
        "final_soc_pct": soc[-1],
        "payload_energy_delivered_wh": (
            payload_energy.sum()
        ),
        "payload_equivalent_hours": (
            payload_energy.sum() / payload_rating
        ),
        "status": status
    }

    timeline = pd.DataFrame({
        "satellite": orbit["satellite"].iloc[0],
        "configuration": design["configuration"],
        "mission_age_years": year,
        "elapsed_hours": hours,
        "battery_soc_pct": soc,
        "battery_energy_wh": battery,
        "solar_power_w": solar_power,
        "power_demand_w": np.r_[demand, np.nan]
    })

    return summary, timeline, daily_cycles


# RUN ALL MISSION SCENARIOS

summaries = []
timelines = []

for satellite, orbit in fleet.groupby(
    "satellite", sort=False
):

    orbit = orbit.sort_values(
        "elapsed_minutes"
    ).reset_index(drop=True)

    print(f"\nTesting {satellite}...")

    for _, design in designs.iterrows():

        accumulated_cycles = 0.0

        for year in MISSION_YEARS:

            summary, timeline, daily_cycles = (
                simulate_day(
                    orbit,
                    design,
                    year,
                    accumulated_cycles
                )
            )

            summaries.append(summary)
            timelines.append(timeline)

            # Estimate the next year's battery cycling
            # using the representative orbital day.

            accumulated_cycles += (
                daily_cycles * 365.25
            )

        print(
            f"Completed {design['configuration']}"
        )

# EXPORT RESULTS

summary_df = pd.DataFrame(summaries)

timeline_df = pd.concat(
    timelines,
    ignore_index=True
)

summary_df.to_csv(
    RESULTS / "lifetime_summary.csv",
    index=False
)

timeline_df.to_csv(
    RESULTS / "lifetime_timeseries.csv",
    index=False,
    float_format="%.5f"
)

# GENERATE LIFETIME ANALYSIS GRAPHS

selected = summary_df[
    summary_df["satellite"] == "CO-65"
]

colors = [
    "#2563eb",
    "#f59e0b",
    "#8b5cf6",
    "#dc2626",
    "#16a34a"
]

fig, axes = plt.subplots(
    2, 2,
    figsize=(15, 10),
    constrained_layout=True
)

fig.suptitle(
    "CubeSat Five-Year Lifetime Analysis — CO-65",
    fontsize=17,
    fontweight="bold"
)

# SOLAR DEGRADATION

solar = selected[
    selected["configuration"].str.startswith("A")
]

axes[0, 0].plot(
    solar["mission_age_years"],
    solar["solar_health_pct"],
    color="darkorange",
    marker="o",
    linewidth=2
)

axes[0, 0].set_title("Solar Panel Performance")
axes[0, 0].set_ylabel("Remaining performance (%)")
axes[0, 0].set_ylim(0, 105)

# CONFIGURATION COMPARISONS

for color, (name, group) in zip(
    colors,
    selected.groupby("configuration", sort=False)
):

    years = group["mission_age_years"]

    axes[0, 1].plot(
        years,
        group["battery_health_pct"],
        marker="o",
        color=color,
        label=name
    )

    axes[1, 0].plot(
        years,
        group["minimum_soc_pct"],
        marker="o",
        color=color,
        label=name
    )

    axes[1, 1].plot(
        years,
        group["payload_equivalent_hours"],
        marker="o",
        color=color,
        label=name
    )

axes[0, 1].set_title("Battery Health")
axes[0, 1].set_ylabel("Remaining capacity (%)")
axes[0, 1].set_ylim(0, 105)

axes[1, 0].set_title("Minimum Battery Charge")
axes[1, 0].set_ylabel("State of charge (%)")
axes[1, 0].set_ylim(0, 105)

axes[1, 0].axhline(
    LOW_BATTERY,
    color="black",
    linestyle="--"
)

axes[1, 1].set_title("Payload Availability")
axes[1, 1].set_ylabel("Equivalent full-power hours")
axes[1, 1].set_ylim(0, 25)

for ax in axes.flat:

    ax.set_xlabel("Mission age (years)")
    ax.set_xticks(list(MISSION_YEARS))
    ax.grid(alpha=0.25)

axes[0, 1].legend(fontsize=8)

fig.savefig(
    RESULTS / "lifetime_analysis.png",
    dpi=200
)

# PRINT RESULTS

print("\nCUBESAT LIFETIME ANALYSIS")
print("----------------------------------")

print(f"Total scenarios: {len(summary_df)}")

print("\nMISSION OUTCOMES")
print(
    summary_df["status"].value_counts().to_string()
)

print("\nCO-65 — YEAR 5 RESULTS")

year_five = selected[
    selected["mission_age_years"] == 5
]

print(year_five[[
    "configuration",
    "solar_health_pct",
    "battery_health_pct",
    "usable_battery_wh",
    "minimum_soc_pct",
    "payload_equivalent_hours",
    "status"
]].round(2).to_string(index=False))

print("\nAll simulated energy balance checks passed.")
print("Lifetime analysis complete!")
print("Results saved in the results folder.")

plt.show()
