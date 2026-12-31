"""Integrated simulations with additional validation ledger exports.
Original dynamics and existing output columns are unchanged.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"

# LOAD DATA

fleet = pd.read_csv(
    RESULTS / "fleet_orbit_data.csv"
)

comms = pd.read_csv(
    RESULTS / "fleet_communications_data.csv"
)

designs = pd.read_csv(
    RESULTS / "trade_study_summary.csv"
)

# ENGINEERING PARAMETERS

DT = 1 / 60
DT_SECONDS = 60

CHARGE_EFF = 0.90
DISCHARGE_EFF = 0.95

SOLAR_LOSS = 0.03
CALENDAR_LOSS = 0.05
CYCLE_LIFE = 1500

THERMAL_CAPACITY = 1.5 * 900

SIGMA = 5.670374419e-8
EMISSIVITY = 0.80
RADIATING_AREA = 0.06

STORAGE_CAPACITY = 16.0
DATA_PER_WH = 0.20

DOWNLINK_MB_HOUR = 9600 * 3600 / 8_000_000
TRANSMITTER_POWER = 2.0

FAULT_HOUR = 8

# INTEGRATED SIMULATION

def simulate(
    orbit, contact, design, age,
    cycles, protected, fault
):

    config = design["configuration"]

    name = orbit["satellite"].iloc[0]

    hours = orbit["elapsed_minutes"].to_numpy() / 60

    sunlit = (
        orbit["sunlit"].astype(str)
        .str.lower().eq("true").to_numpy()
    )

    nominal_capacity = float(
        design["battery_capacity_wh"]
    )

    capacity = (
        nominal_capacity
        * (1 - CALENDAR_LOSS) ** age
        * 0.80 ** (cycles / CYCLE_LIFE)
    )

    solar_health = (1 - SOLAR_LOSS) ** age

    area = float(
        design["solar_area_cm2"]
    ) / 10000

    solar_max = (
        1361 * area * 0.28 * 0.55
        * solar_health
    )

    payload_rating = float(
        design["payload_rating_w"]
    )

    capacity_before_fault = capacity

    energy = capacity * 0.75
    starting_energy = energy

    temperature = 20.0
    storage = 0.0

    safe = False
    saving = False
    thermal_protect = False
    heater_on = False
    smart_enabled = False
    fault_applied = False

    solar_multiplier = 1.0

    total_generated = 0.0
    total_demanded = 0.0
    total_delivered = 0.0
    total_unserved = 0.0
    essential_unserved = 0.0
    total_losses = 0.0
    total_discarded = 0.0
    fault_energy_loss = 0.0

    payload_total = 0.0
    total_withdrawn = 0.0

    data_generated = 0.0
    data_downlinked = 0.0
    data_dropped = 0.0

    safe_minutes = 0

    rows = []

    for i, hour in enumerate(hours[:-1]):

        # HARDWARE FAULT INJECTION

        if hour >= FAULT_HOUR and not fault_applied:

            if fault == "Solar loss":

                solar_multiplier = 0.50

            elif fault == "Battery loss":

                # Capacity and accessible stored energy
                # are both reduced by the assumed fault.

                old_energy = energy

                capacity *= 0.70
                energy *= 0.70

                fault_energy_loss += (
                    old_energy - energy
                )

            fault_applied = True

        soc = energy / capacity

        # ORIGINAL CONFIGURATION E CONTROLLER

        if str(config).startswith("E"):

            if not sunlit[i] or soc <= 0.85:

                smart_enabled = False

            elif soc >= 0.95:

                smart_enabled = True

            payload = (
                payload_rating
                if smart_enabled else 0.0
            )

        else:

            payload = payload_rating

        # ADVANCED PROTECTION CONTROLLER

        mode = "NORMAL"
        base_power = 2.0

        if protected:

            # SAFE MODE HYSTERESIS

            if (
                soc <= 0.15
                or temperature >= 55
                or temperature <= -10
            ):

                safe = True

            elif (
                soc >= 0.40
                and 5 <= temperature <= 48
            ):

                safe = False

            # POWER SAVING HYSTERESIS

            if soc <= 0.35:

                saving = True

            elif soc >= 0.55:

                saving = False

            # THERMAL PROTECTION HYSTERESIS

            if temperature >= 45:

                thermal_protect = True

            elif temperature <= 42:

                thermal_protect = False

            # HEATER HYSTERESIS

            if temperature <= 2:

                heater_on = True

            elif temperature >= 5:

                heater_on = False

            if safe:

                mode = "SAFE MODE"
                base_power = 1.0
                payload = 0.0

                safe_minutes += 1

            elif thermal_protect:

                mode = "THERMAL PROTECTION"
                payload = 0.0

            elif saving:

                mode = "POWER SAVE"
                payload *= 0.25

        heater_power = (
            2.0 if heater_on else 0.0
        )

        essential_power = (
            base_power + heater_power
        )

        # COMMUNICATIONS AND DATA STORAGE

        # Calculate the available transmit duration,
        # including partial one-minute contact windows.

        contact_hours = contact[i] * DT

        if not safe and storage > 0:

            transmit_hours = min(
                contact_hours,
                storage / DOWNLINK_MB_HOUR
            )

        else:

            transmit_hours = 0.0

        tx_energy_requested = (
            TRANSMITTER_POWER * transmit_hours
        )

        tx_average_power = (
            tx_energy_requested / DT
        )

        # SOLAR GENERATION

        generation = (
            solar_max * solar_multiplier
            if sunlit[i] else 0.0
        )

        demand = (
            essential_power
            + tx_average_power
            + payload
        )

        generated_wh = generation * DT
        demanded_wh = demand * DT

        energy_start = energy

        # BATTERY CHARGING AND DISCHARGING

        net = generated_wh - demanded_wh

        unmet = 0.0
        loss = 0.0
        discarded = 0.0

        if net >= 0:

            stored = min(
                net * CHARGE_EFF,
                capacity - energy
            )

            energy += stored

            discarded = max(
                0,
                net - stored / CHARGE_EFF
            )

            loss = stored / CHARGE_EFF - stored

        else:

            withdrawal = min(
                energy,
                -net / DISCHARGE_EFF
            )

            energy -= withdrawal

            total_withdrawn += withdrawal

            supplied = withdrawal * DISCHARGE_EFF

            unmet = max(
                0,
                -net - supplied
            )

            loss = withdrawal - supplied

        delivered = demanded_wh - unmet

        # PRIORITIZE ESSENTIAL SYSTEMS

        essential_requested = essential_power * DT

        essential_delivered = min(
            delivered,
            essential_requested
        )

        essential_unserved += (
            essential_requested - essential_delivered
        )

        remaining = max(
            0,
            delivered - essential_delivered
        )

        tx_delivered = min(
            remaining,
            tx_energy_requested
        )

        payload_delivered = min(
            payload * DT,
            max(0, remaining - tx_delivered)
        )

        # TRANSMIT STORED DATA

        if tx_energy_requested > 0:

            transmitted = min(
                storage,
                DOWNLINK_MB_HOUR
                * transmit_hours
                * tx_delivered
                / tx_energy_requested
            )

        else:

            transmitted = 0.0

        storage -= transmitted

        # GENERATE NEW PAYLOAD DATA

        generated_data = (
            payload_delivered * DATA_PER_WH
        )

        accepted_data = min(
            generated_data,
            STORAGE_CAPACITY - storage
        )

        dropped = generated_data - accepted_data

        storage += accepted_data

        # COUPLED THERMAL MODEL

        projected_area = 0.01 + area * 0.55

        solar_heat = (
            max(
                0,
                1361 * projected_area * 0.65
                - generation
            )
            if sunlit[i] else 0.0
        )

        albedo_heat = (
            0.30 * 1361 * 0.007 * 0.65
            if sunlit[i] else 0.0
        )

        earth_heat = 237 * 0.02 * EMISSIVITY

        internal_heat = (
            delivered / DT * 0.90
            + loss / DT
        )

        kelvin = temperature + 273.15

        radiated_heat = (
            EMISSIVITY * SIGMA
            * RADIATING_AREA
            * kelvin ** 4
        )

        thermal_net = (
            solar_heat
            + albedo_heat
            + earth_heat
            + internal_heat
            - radiated_heat
        )

        # RECORD START-OF-INTERVAL TELEMETRY

        rows.append({
            "elapsed_hours": hour,
            "battery_soc_pct": soc * 100,
            "battery_energy_wh": energy_start,
            # Start-of-interval ledgers. A fault applied at this
            # timestamp is included immediately in capacity and losses.
            "battery_capacity_wh": capacity,
            "cumulative_solar_energy_wh": total_generated,
            "cumulative_demanded_energy_wh": total_demanded,
            "cumulative_unserved_energy_wh": total_unserved,
            "cumulative_discarded_energy_wh": total_discarded,
            "cumulative_energy_losses_wh": total_losses + fault_energy_loss,
            "cumulative_fault_energy_loss_wh": fault_energy_loss,
            "cumulative_data_generated_mb": data_generated,
            "cumulative_data_dropped_mb": data_dropped,
            "temperature_c": temperature,
            "solar_power_w": generation,
            "power_demand_w": demand,
            "payload_power_delivered_w": (
                payload_delivered / DT
            ),
            "storage_mb": (
                storage - accepted_data + transmitted
            ),
            "data_downlinked_mb": data_downlinked,
            "mode": mode
        })

        # UPDATE TEMPERATURE AND TOTALS

        temperature += (
            thermal_net * DT_SECONDS
            / THERMAL_CAPACITY
        )

        total_generated += generated_wh
        total_demanded += demanded_wh
        total_delivered += delivered
        total_unserved += unmet

        total_losses += loss
        total_discarded += discarded

        payload_total += payload_delivered

        data_generated += generated_data
        data_downlinked += transmitted
        data_dropped += dropped

    # FINAL TELEMETRY SAMPLE

    rows.append({
        "elapsed_hours": hours[-1],
        "battery_soc_pct": energy / capacity * 100,
        "battery_energy_wh": energy,
        "battery_capacity_wh": capacity,
        "cumulative_solar_energy_wh": total_generated,
        "cumulative_demanded_energy_wh": total_demanded,
        "cumulative_unserved_energy_wh": total_unserved,
        "cumulative_discarded_energy_wh": total_discarded,
        "cumulative_energy_losses_wh": total_losses + fault_energy_loss,
        "cumulative_fault_energy_loss_wh": fault_energy_loss,
        "cumulative_data_generated_mb": data_generated,
        "cumulative_data_dropped_mb": data_dropped,
        "temperature_c": temperature,
        "solar_power_w": (
            solar_max * solar_multiplier
            if sunlit[-1] else 0.0
        ),
        "power_demand_w": np.nan,
        "payload_power_delivered_w": np.nan,
        "storage_mb": storage,
        "data_downlinked_mb": data_downlinked,
        "mode": "END"
    })

    timeline = pd.DataFrame(rows)

    timeline["satellite"] = name
    timeline["configuration"] = config
    timeline["mission_age_years"] = age
    timeline["fault"] = fault

    timeline["controller"] = (
        "Protected" if protected
        else "Unprotected"
    )

    # ENERGY CONSERVATION CHECK

    energy_error = (
        starting_energy + total_generated
        - total_delivered
        - total_discarded
        - total_losses
        - fault_energy_loss
        - energy
    )

    assert abs(energy_error) < 1e-6

    # DATA CONSERVATION CHECK

    data_error = (
        data_generated
        - data_downlinked
        - data_dropped
        - storage
    )

    assert abs(data_error) < 1e-6

    # DETERMINE MISSION STATUS

    min_soc = timeline["battery_soc_pct"].min()
    min_temp = timeline["temperature_c"].min()
    max_temp = timeline["temperature_c"].max()

    if (
        total_unserved > 1e-8
        or min_temp < -15
        or max_temp > 60
    ):

        status = "FAIL"

    elif (
        min_soc < 20
        or min_temp < 0
        or max_temp > 45
        or data_dropped > 1e-8
        or energy + 1e-8 < starting_energy
    ):

        status = "WARNING"

    else:

        status = "PASS"

    daily_cycles = (
        total_withdrawn / nominal_capacity
    )

    summary = {
        "satellite": name,
        "configuration": config,
        "mission_age_years": age,
        "controller": (
            "Protected" if protected
            else "Unprotected"
        ),
        "fault": fault,
        "solar_health_pct": solar_health * 100,
        "battery_health_pct": (
            capacity_before_fault
            / nominal_capacity * 100
        ),
        "usable_battery_wh": capacity,
        "minimum_soc_pct": min_soc,
        "final_soc_pct": energy / capacity * 100,
        "min_temp_c": min_temp,
        "max_temp_c": max_temp,
        "energy_generated_wh": total_generated,
        "energy_demanded_wh": total_demanded,
        "energy_discarded_wh": total_discarded,
        "energy_losses_wh": total_losses + fault_energy_loss,
        "initial_battery_energy_wh": starting_energy,
        "final_battery_energy_wh": energy,
        "unserved_energy_wh": total_unserved,
        "essential_unserved_wh": essential_unserved,
        "payload_energy_wh": payload_total,
        "payload_equivalent_hours": (
            payload_total / payload_rating
        ),
        "data_generated_mb": data_generated,
        "data_downlinked_mb": data_downlinked,
        "data_dropped_mb": data_dropped,
        "final_storage_mb": storage,
        "safe_mode_minutes": safe_minutes,
        "fault_energy_loss_wh": fault_energy_loss,
        "status": status
    }

    return summary, timeline, daily_cycles


# RUN ALL MISSION COMBINATIONS

summaries = []
timelines = []

for name, orbit in fleet.groupby(
    "satellite", sort=False
):

    orbit = orbit.sort_values(
        "elapsed_minutes"
    ).reset_index(drop=True)

    tracking = comms[
        comms["satellite"] == name
    ].sort_values("elapsed_minutes")

    visible = (
        tracking["communication_available"]
        .astype(str).str.lower().eq("true")
        .to_numpy()
    )

    # Convert six ten-second samples into
    # fractional one-minute contact availability.

    contact = visible[:-1].reshape(-1, 6).mean(axis=1)

    assert len(contact) == len(orbit) - 1

    print(f"\nTesting {name}...")

    for _, design in designs.iterrows():

        for protected in [False, True]:

            cycles = 0.0

            for age in range(6):

                summary, timeline, daily_cycles = (
                    simulate(
                        orbit,
                        contact,
                        design,
                        age,
                        cycles,
                        protected,
                        "Nominal"
                    )
                )

                summaries.append(summary)
                timelines.append(timeline)

                # Fault tests at year five only

                if age == 5:

                    for fault in [
                        "Solar loss",
                        "Battery loss"
                    ]:

                        s, t, _ = simulate(
                            orbit,
                            contact,
                            design,
                            age,
                            cycles,
                            protected,
                            fault
                        )

                        summaries.append(s)
                        timelines.append(t)

                cycles += daily_cycles * 365.25

        print(
            f"Completed {design['configuration']}"
        )

# EXPORT INTEGRATED RESULTS

summary_df = pd.DataFrame(summaries)

timeline_df = pd.concat(
    timelines,
    ignore_index=True
)

summary_df.to_csv(
    RESULTS / "operations_summary.csv",
    index=False
)

timeline_df.to_csv(
    RESULTS / "operations_timeseries.csv.gz",
    index=False,
    compression="gzip",
    float_format="%.5f"
)

# COMPARE PROTECTED AND UNPROTECTED MISSIONS

selected = timeline_df[
    (timeline_df["satellite"] == "CO-65")
    & (
        timeline_df["configuration"]
        .str.startswith("D")
    )
    & (timeline_df["mission_age_years"] == 5)
    & (timeline_df["fault"] == "Nominal")
]

fig, axes = plt.subplots(
    2, 2,
    figsize=(15, 10),
    constrained_layout=True
)

fig.suptitle(
    "Integrated Autonomous Spacecraft Operations",
    fontsize=17,
    fontweight="bold"
)

colors = {
    "Protected": "seagreen",
    "Unprotected": "crimson"
}

metrics = [
    (
        "battery_soc_pct",
        "Battery State of Charge",
        "Charge (%)"
    ),
    (
        "temperature_c",
        "Spacecraft Temperature",
        "Temperature (°C)"
    ),
    (
        "storage_mb",
        "Onboard Data Storage",
        "Storage (MB)"
    ),
    (
        "data_downlinked_mb",
        "Cumulative Data Downlinked",
        "Data (MB)"
    )
]

for ax, (column, title, unit) in zip(
    axes.flat, metrics
):

    for controller, group in selected.groupby(
        "controller"
    ):

        ax.plot(
            group["elapsed_hours"],
            group[column],
            label=controller,
            color=colors[controller],
            linewidth=2
        )

    ax.set_title(title)
    ax.set_ylabel(unit)
    ax.set_xlabel("Mission time (hours)")
    ax.set_xlim(0, 24)
    ax.grid(alpha=0.25)
    ax.legend()

axes[0, 0].axhline(
    20, color="black", linestyle="--"
)

axes[0, 1].axhline(
    45, color="orange", linestyle="--"
)

axes[0, 1].axhline(
    60, color="red", linestyle="--"
)

axes[1, 0].axhline(
    STORAGE_CAPACITY,
    color="black",
    linestyle="--"
)

fig.savefig(
    RESULTS / "operations_analysis.png",
    dpi=200
)

# PRINT RESULTS

print("\nINTEGRATED MISSION ANALYSIS")
print("----------------------------------")

print(f"Total scenarios: {len(summary_df)}")

print("\nOUTCOMES BY CONTROLLER")

print(pd.crosstab(
    summary_df["controller"],
    summary_df["status"]
).to_string())

print("\nCO-65 YEAR 5 — HIGH DEMAND")

results = summary_df[
    (summary_df["satellite"] == "CO-65")
    & (
        summary_df["configuration"]
        .str.startswith("D")
    )
    & (summary_df["mission_age_years"] == 5)
]

print(results[[
    "controller",
    "fault",
    "minimum_soc_pct",
    "max_temp_c",
    "unserved_energy_wh",
    "data_downlinked_mb",
    "safe_mode_minutes",
    "status"
]].round(2).to_string(index=False))

print("\nAll energy and data conservation checks passed.")
print("Integrated mission simulation complete!")

plt.show()
