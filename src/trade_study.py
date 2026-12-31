
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# PROJECT DIRECTORIES

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"

# LOAD EXISTING ORBIT AND ILLUMINATION DATA

orbit = pd.read_csv(RESULTS / "power_data.csv")

hours = orbit["elapsed_minutes"].to_numpy() / 60

sunlit = (
    orbit["sunlit"]
    .astype(str)
    .str.lower()
    .eq("true")
    .to_numpy()
)

# CONSTANT DESIGN PARAMETERS

SOLAR_IRRADIANCE = 1361
PANEL_EFFICIENCY = 0.28
ILLUMINATION_FACTOR = 0.55

BASE_POWER = 2.0
INITIAL_SOC = 0.75

CHARGE_EFFICIENCY = 0.90
DISCHARGE_EFFICIENCY = 0.95

LOW_BATTERY = 20

# SPACECRAFT CONFIGURATIONS

configurations = [
    {
        "name": "A - Baseline",
        "area": 0.04,
        "capacity": 20,
        "payload": 1.5,
        "smart": False
    },
    {
        "name": "B - Reduced Solar",
        "area": 0.02,
        "capacity": 20,
        "payload": 1.5,
        "smart": False
    },
    {
        "name": "C - Larger Battery",
        "area": 0.04,
        "capacity": 30,
        "payload": 1.5,
        "smart": False
    },
    {
        "name": "D - High Demand",
        "area": 0.04,
        "capacity": 20,
        "payload": 7.0,
        "smart": False
    },
    {
        "name": "E - Smart Management",
        "area": 0.04,
        "capacity": 20,
        "payload": 7.0,
        "smart": True
    }
]

# SIMULATION FUNCTION

def simulate(config):

    capacity = config["capacity"]
    payload_rating = config["payload"]

    solar_max = (
        SOLAR_IRRADIANCE
        * config["area"]
        * PANEL_EFFICIENCY
        * ILLUMINATION_FACTOR
    )

    generation = np.where(sunlit, solar_max, 0.0)

    battery = np.zeros(len(hours))
    battery[0] = capacity * INITIAL_SOC

    demand = np.zeros(len(hours) - 1)
    unmet = np.zeros(len(hours) - 1)
    discarded = np.zeros(len(hours) - 1)
    payload_delivered = np.zeros(len(hours) - 1)

    payload_enabled = False

    dt = np.diff(hours)

    for i in range(len(hours) - 1):

        current_soc = battery[i] / capacity

        # SMART PAYLOAD MANAGEMENT

        if config["smart"]:

            if not sunlit[i] or current_soc <= 0.85:
                payload_enabled = False

            elif current_soc >= 0.95:
                payload_enabled = True

            payload_power = (
                payload_rating if payload_enabled else 0.0
            )

        else:
            payload_power = payload_rating

        demand[i] = BASE_POWER + payload_power

        net = generation[i] - demand[i]

        # CHARGING

        if net >= 0:

            possible_charge = (
                net * dt[i] * CHARGE_EFFICIENCY
            )

            stored = min(
                possible_charge,
                capacity - battery[i]
            )

            battery[i + 1] = battery[i] + stored

            discarded[i] = max(
                0,
                net * dt[i] - stored / CHARGE_EFFICIENCY
            )

        # DISCHARGING

        else:

            required = -net * dt[i]

            withdrawal = min(
                battery[i],
                required / DISCHARGE_EFFICIENCY
            )

            battery[i + 1] = battery[i] - withdrawal

            unmet[i] = max(
                0,
                required - withdrawal * DISCHARGE_EFFICIENCY
            )

        # ASSUME ESSENTIAL SYSTEMS RECEIVE POWER FIRST

        delivered = demand[i] * dt[i] - unmet[i]

        payload_delivered[i] = max(
            0,
            delivered - BASE_POWER * dt[i]
        )

    soc = battery / capacity * 100

    generated_wh = np.sum(generation[:-1] * dt)

    demanded_wh = np.sum(demand * dt)

    total_unmet = unmet.sum()

    payload_wh = payload_delivered.sum()

    full_power_equivalent_hours = (
        payload_wh / payload_rating
    )

    if total_unmet > 1e-8:

        status = "FAIL"

    elif soc.min() < LOW_BATTERY:

        status = "WARNING"

    else:

        status = "PASS"

    summary = {
        "configuration": config["name"],
        "solar_area_cm2": config["area"] * 10000,
        "battery_capacity_wh": capacity,
        "payload_rating_w": payload_rating,
        "energy_generated_wh": generated_wh,
        "energy_demanded_wh": demanded_wh,
        "minimum_soc_pct": soc.min(),
        "final_soc_pct": soc[-1],
        "unserved_energy_wh": total_unmet,
        "discarded_energy_wh": discarded.sum(),
        "payload_energy_delivered_wh": payload_wh,
        "payload_equivalent_hours": full_power_equivalent_hours,
        "status": status
    }

    timeline = pd.DataFrame({
        "configuration": config["name"],
        "elapsed_hours": hours,
        "battery_soc_pct": soc,
        "battery_energy_wh": battery,
        "solar_power_w": generation,
        "power_demand_w": np.r_[demand, np.nan]
    })

    return summary, timeline


# RUN ALL CONFIGURATIONS
summaries = []
timelines = []

for config in configurations:
    summary, timeline = simulate(config)
    summaries.append(summary)
    timelines.append(timeline)

summary_df = pd.DataFrame(summaries)

timeline_df = pd.concat(
    timelines,
    ignore_index=True
)
# SAVE RESULTS

summary_df.to_csv(
    RESULTS / "trade_study_summary.csv",
    index=False
)

timeline_df.to_csv(
    RESULTS / "trade_study_timeseries.csv",
    index=False
)

# CREATE COMPARISON GRAPHS

colors = [
    "#2563eb",
    "#f59e0b",
    "#8b5cf6",
    "#dc2626",
    "#16a34a"
]

labels = [
    "Baseline",
    "Reduced Solar",
    "Larger Battery",
    "High Demand",
    "Smart Management"
]

fig, axes = plt.subplots(
    3, 1,
    figsize=(14, 13),
    constrained_layout=True
)

fig.suptitle(
    "CubeSat Engineering Design Trade Study",
    fontsize=17,
    fontweight="bold"
)

# GRAPH 1: BATTERY CHARGE OVER TIME

for i, timeline in enumerate(timelines):

    axes[0].plot(
        timeline["elapsed_hours"],
        timeline["battery_soc_pct"],
        color=colors[i],
        label=labels[i],
        linewidth=2
    )

axes[0].axhline(
    LOW_BATTERY,
    color="black",
    linestyle="--",
    label="Low battery threshold"
)

axes[0].set_xlim(0, 24)
axes[0].set_ylim(0, 105)
axes[0].set_xlabel("Mission time (hours)")
axes[0].set_ylabel("Battery charge (%)")
axes[0].set_title("Battery Performance by Configuration")
axes[0].legend(loc="lower left", ncol=2)

# GRAPH 2: ENERGY GENERATION VS DEMAND

x = np.arange(len(labels))
width = 0.35

bars1 = axes[1].bar(
    x - width / 2,
    summary_df["energy_generated_wh"],
    width,
    color="royalblue",
    label="Generated"
)

bars2 = axes[1].bar(
    x + width / 2,
    summary_df["energy_demanded_wh"],
    width,
    color="darkorange",
    label="Demanded"
)

axes[1].bar_label(bars1, fmt="%.1f", padding=3)
axes[1].bar_label(bars2, fmt="%.1f", padding=3)

axes[1].set_xticks(x, labels)
axes[1].set_ylabel("Energy (Wh)")
axes[1].set_title("24-Hour Energy Budget")
axes[1].legend()
axes[1].margins(y=0.2)

# GRAPH 3: ENERGY DELIVERED TO PAYLOAD

bars3 = axes[2].bar(
    labels,
    summary_df["payload_energy_delivered_wh"],
    color=colors
)

axes[2].bar_label(
    bars3,
    fmt="%.1f",
    padding=3
)

axes[2].set_ylabel("Payload energy delivered (Wh)")
axes[2].set_title("Useful Payload Energy by Configuration")
axes[2].margins(y=0.2)

for ax in axes:
    ax.grid(axis="y", alpha=0.25)
    ax.set_axisbelow(True)

fig.savefig(
    RESULTS / "trade_study_analysis.png",
    dpi=200
)

# PRINT RESULTS

print("\nCUBESAT ENGINEERING TRADE STUDY")
print("-----------------------------------")

for result in summaries:

    print(f"\n{result['configuration']}")

    print(
        f"Solar panel area: "
        f"{result['solar_area_cm2']:.0f} cm2"
    )

    print(
        f"Minimum battery: "
        f"{result['minimum_soc_pct']:.2f}%"
    )

    print(
        f"Final battery: "
        f"{result['final_soc_pct']:.2f}%"
    )

    print(
        f"Unserved energy: "
        f"{result['unserved_energy_wh']:.2f} Wh"
    )

    print(
        f"Payload energy delivered: "
        f"{result['payload_energy_delivered_wh']:.2f} Wh"
    )

    print(
        f"Equivalent full-power payload hours: "
        f"{result['payload_equivalent_hours']:.2f}"
    )

    print(f"MISSION STATUS: {result['status']}")

print("\nResults saved in the results folder.")

plt.show()
