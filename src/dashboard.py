
import json
import webbrowser
from pathlib import Path

import numpy as np
import pandas as pd

from plotly.offline import get_plotlyjs

# PROJECT DIRECTORIES

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"

# LOAD SIMULATION RESULTS

orbit = pd.read_csv(RESULTS / "power_data.csv")
comms = pd.read_csv(RESULTS / "communications_data.csv")
trade = pd.read_csv(RESULTS / "trade_study_timeseries.csv")
summary = pd.read_csv(RESULTS / "trade_study_summary.csv")

hours = orbit["elapsed_minutes"].to_numpy() / 60

# PREPARE DASHBOARD DATA

data = {
    "hours": hours.tolist(),
    "time": orbit["time_utc"].tolist(),
    "lat": orbit["latitude_deg"].tolist(),
    "lon": orbit["longitude_deg"].tolist(),
    "altitude": orbit["altitude_km"].tolist(),
    "speed": orbit["speed_km_s"].tolist(),
    "sunlit": (
        orbit["sunlit"].astype(str).str.lower()
        .eq("true").tolist()
    ),
    "commHours": (
        comms["elapsed_minutes"] / 60
    ).tolist(),
    "commElevation": comms["elevation_deg"].tolist(),
    "stationElevation": np.interp(
        hours,
        comms["elapsed_minutes"] / 60,
        comms["elevation_deg"]
    ).tolist(),
    "configurations": {}
}

for name, group in trade.groupby(
    "configuration", sort=False
):

    result = summary.loc[
        summary["configuration"] == name
    ].iloc[0]

    data["configurations"][name] = {
        "soc": group["battery_soc_pct"].tolist(),
        "solar": group["solar_power_w"].tolist(),
        "demand": [
            None if pd.isna(v) else float(v)
            for v in group["power_demand_w"]
        ],
        "status": str(result["status"]),
        "payloadEnergy": float(
            result["payload_energy_delivered_wh"]
        ),
        "unserved": float(
            result["unserved_energy_wh"]
        )
    }

# DASHBOARD HTML

html = """
<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>CubeSat Mission Control</title>

<style>
* { box-sizing: border-box; }

body {
    margin: 0;
    background: #080f1c;
    color: #e2e8f0;
    font-family: Arial, sans-serif;
    padding: 24px;
}

header {
    display: flex;
    justify-content: space-between;
    align-items: center;
    flex-wrap: wrap;
    gap: 16px;
    margin-bottom: 20px;
}

h1 {
    margin: 0 0 6px;
    font-size: 26px;
    letter-spacing: 1px;
}

.subtitle {
    color: #94a3b8;
    font-size: 13px;
}

.controls, .panel, .metric {
    background: #101b2c;
    border: 1px solid #26364d;
    border-radius: 9px;
}

.controls {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 12px;
    padding: 15px;
    margin-bottom: 16px;
}

button, select {
    background: #1c3049;
    color: white;
    border: 1px solid #395570;
    border-radius: 5px;
    padding: 10px 14px;
    cursor: pointer;
}

button:hover {
    background: #284a69;
}

input[type=range] {
    flex: 1;
    min-width: 160px;
    accent-color: #38bdf8;
    cursor: pointer;
}

.metrics {
    display: grid;
    grid-template-columns:
        repeat(auto-fit, minmax(150px, 1fr));
    gap: 12px;
    margin-bottom: 16px;
}

.metric {
    padding: 16px;
    min-width: 0;
}

.label {
    font-size: 11px;
    letter-spacing: 1px;
    color: #94a3b8;
    margin-bottom: 10px;
}

.value {
    font-size: 24px;
    font-weight: bold;
    color: #38bdf8;
}

.small {
    font-size: 12px;
    margin-top: 8px;
    color: #94a3b8;
}

.dashboard {
    display: grid;
    grid-template-columns: 1.3fr 1fr;
    gap: 16px;
}

.panel {
    min-width: 0;
    overflow: hidden;
}

.panel h2 {
    font-size: 13px;
    letter-spacing: 1px;
    font-weight: normal;
    margin: 15px 18px 0;
    color: #e2e8f0;
}

.chart {
    height: 320px;
    width: 100%;
}

#map, #powerChart {
    height: 390px;
}

footer {
    margin-top: 20px;
    color: #94a3b8;
    font-size: 12px;
    line-height: 1.6;
}

#clock {
    color: #38bdf8;
    font-family: monospace;
    font-size: 16px;
}

@media (max-width: 900px) {
    .dashboard {
        grid-template-columns: 1fr;
    }

    body {
        padding: 12px;
    }
}
@media (min-width: 1100px) and (min-height: 720px) {

    body {
        height: 100vh;
        display: flex;
        flex-direction: column;
        padding: 14px 18px;
        gap: 10px;
    }

    header, .controls, .metrics {
        margin-bottom: 0;
        flex-shrink: 0;
    }

    .metric {
        padding: 12px;
    }

    .value {
        font-size: 21px;
    }

    .dashboard {
        flex: 1;
        min-height: 0;
        grid-template-rows: repeat(2, minmax(0, 1fr));
        gap: 10px;
    }

    .panel {
        display: flex;
        flex-direction: column;
        min-height: 0;
    }

    .panel h2 {
        flex-shrink: 0;
        margin: 10px 14px 0;
    }

    .chart, #map, #powerChart {
        height: auto;
        flex: 1;
        min-height: 0;
    }

    footer {
        margin-top: 0;
        flex-shrink: 0;
    }
}
</style>

<script>__PLOTLY_JS__</script>
</head>

<body>

<header>
    <div>
        <h1>CUBESAT MISSION CONTROL</h1>
        <div class="subtitle">
            CO-65 reference orbit |
            Texas A&amp;M ground station simulation |
            Tate Thomas
        </div>
    </div>

    <div id="clock"></div>
</header>

<div class="controls">
    <button id="play">Play</button>
    <button id="reset">Reset</button>

    <input id="timeline" type="range" min="0"
        value="0" step="1">

    <select id="speed">
        <option value="1">1 min / step</option>
        <option value="5" selected>5 min / step</option>
        <option value="15">15 min / step</option>
    </select>

    <select id="configuration"></select>
</div>

<div class="metrics">

    <div class="metric">
        <div class="label">BATTERY CHARGE</div>
        <div class="value" id="battery">--</div>
    </div>

    <div class="metric">
        <div class="label">SOLAR POWER</div>
        <div class="value" id="solar">--</div>
    </div>

    <div class="metric">
        <div class="label">POWER DEMAND</div>
        <div class="value" id="demand">--</div>
    </div>

    <div class="metric">
        <div class="label">ORBITAL ALTITUDE</div>
        <div class="value" id="altitude">--</div>
    </div>

    <div class="metric">
        <div class="label">ORBITAL SPEED</div>
        <div class="value" id="velocity">--</div>
    </div>

    <div class="metric">
        <div class="label">GROUND STATION</div>
        <div class="value" id="contact">--</div>
        <div class="small" id="elevation"></div>
    </div>

    <div class="metric">
        <div class="label">ILLUMINATION</div>
        <div class="value" id="light">--</div>
    </div>

    <div class="metric">
        <div class="label">24-HOUR POWER RESULT</div>
        <div class="value" id="status">--</div>
        <div class="small" id="unserved"></div>
    </div>
</div>

<div class="dashboard">

    <div class="panel">
        <h2>ORBITAL GROUND TRACK</h2>
        <div class="chart" id="map"></div>
    </div>

    <div class="panel">
        <h2>ELECTRICAL POWER SYSTEM</h2>
        <div class="chart" id="powerChart"></div>
    </div>

    <div class="panel">
        <h2>BATTERY STATE OF CHARGE</h2>
        <div class="chart" id="batteryChart"></div>
    </div>

    <div class="panel">
        <h2>GROUND STATION ELEVATION</h2>
        <div class="chart" id="commChart"></div>
    </div>

</div>

<footer>
    Engineering simulation — not live spacecraft telemetry.
    Orbital elements are based on CO-65.
    Electrical hardware and ground station parameters
    are hypothetical design assumptions.
</footer>

<script>

const data = __SIMULATION_DATA__;

const get = id => document.getElementById(id);

let index = 0;
let playing = false;
let timer = null;

let selected = Object.keys(data.configurations)[0];

Object.keys(data.configurations).forEach(name => {
    const option = document.createElement("option");
    option.textContent = name;
    option.value = name;
    get("configuration").appendChild(option);
});

get("timeline").max = data.hours.length - 1;

const plotConfig = {
    responsive: true,
    displayModeBar: false
};

function layout(yLabel, yRange) {

    return {
        paper_bgcolor: "#101b2c",
        plot_bgcolor: "#101b2c",
        font: {color: "#cbd5e1", size: 11},
        margin: {l: 65, r: 25, t: 20, b: 52},
        xaxis: {
            title: {text: "Mission time (hours)", standoff: 8},
            range: [0, 24],
            gridcolor: "#26364d"
        },
        yaxis: {
            title: {text: yLabel, standoff: 8},
            range: yRange,
            gridcolor: "#26364d"
        },
        legend: {
            orientation: "h",
            x: 0,
            y: 1.12
        },
        shapes: [{
            type: "line",
            x0: 0,
            x1: 0,
            y0: 0,
            y1: 1,
            yref: "paper",
            line: {
                color: "#f8fafc",
                width: 1,
                dash: "dot"
            }
        }]
    };
}

function trace(x, y, name, color, dash) {

    return {
        x, y, name,
        type: "scatter",
        mode: "lines",
        line: {
            color: color,
            width: 2,
            dash: dash || "solid"
        }
    };
}

async function initialize() {

    const c = data.configurations[selected];

    await Promise.all([

        Plotly.newPlot("map", [
            {
                type: "scattergeo",
                lat: data.lat,
                lon: data.lon,
                mode: "markers",
                name: "Orbit",
                marker: {
                    size: 3,
                    color: "#38bdf8",
                    opacity: 0.45
                }
            },
            {
                type: "scattergeo",
                lat: [30.61],
                lon: [-96.34],
                mode: "markers",
                name: "Texas A&M",
                marker: {
                    size: 11,
                    color: "#22c55e",
                    symbol: "diamond"
                }
            },
            {
                type: "scattergeo",
                lat: [data.lat[0]],
                lon: [data.lon[0]],
                mode: "markers",
                name: "Satellite",
                marker: {
                    size: 14,
                    color: "#fbbf24",
                    line: {color: "white", width: 1}
                }
            }
        ], {
            paper_bgcolor: "#101b2c",
            font: {color: "#cbd5e1"},
            margin: {l: 10, r: 10, t: 10, b: 40},
            geo: {
                projection: {type: "natural earth"},
                showland: true,
                landcolor: "#30475e",
                showocean: true,
                oceancolor: "#111e32",
                showcountries: true,
                countrycolor: "#52657a",
                coastlinecolor: "#64748b",
                bgcolor: "#101b2c"
            },
            legend: {
                orientation: "h",
                x: 0,
                y: 0
            }
        }, plotConfig),

        Plotly.newPlot("powerChart", [
            trace(
                data.hours, c.solar,
                "Solar generation", "#fbbf24"
            ),
            trace(
                data.hours, c.demand,
                "Power demand", "#f87171"
            )
        ], layout("Power (W)", [0, 10]), plotConfig),

        Plotly.newPlot("batteryChart", [
            trace(
                data.hours, c.soc,
                "Battery charge", "#34d399"
            ),
            trace(
                [0, 24], [20, 20],
                "Minimum charge", "#f87171", "dash"
            )
        ], layout("Battery (%)", [0, 105]), plotConfig),

        Plotly.newPlot("commChart", [
            trace(
                data.commHours, data.commElevation,
                "Satellite elevation", "#38bdf8"
            ),
            trace(
                [0, 24], [10, 10],
                "Contact threshold", "#f87171", "dash"
            )
        ], layout(
            "Elevation (degrees)", [-90, 90]
        ), plotConfig)

    ]);

    update();
}

function update() {

    const c = data.configurations[selected];

    get("timeline").value = index;

    get("clock").textContent =
        "T+" + data.hours[index].toFixed(2) + " h | "
        + data.time[index];

    const soc = c.soc[index];
    const elevation = data.stationElevation[index];

    get("battery").textContent = soc.toFixed(1) + "%";
    get("battery").style.color =
        soc < 20 ? "#f87171" : "#34d399";

    get("solar").textContent =
        c.solar[index].toFixed(2) + " W";

    get("demand").textContent =
        c.demand[index] === null
        ? "End of run"
        : c.demand[index].toFixed(2) + " W";

    get("altitude").textContent =
        data.altitude[index].toFixed(1) + " km";

    get("velocity").textContent =
        data.speed[index].toFixed(2) + " km/s";

    get("light").textContent =
        data.sunlit[index] ? "SUNLIGHT" : "ECLIPSE";

    get("light").style.color =
        data.sunlit[index] ? "#fbbf24" : "#94a3b8";

    get("contact").textContent =
        elevation >= 10 ? "CONTACT" : "NO CONTACT";

    get("contact").style.color =
        elevation >= 10 ? "#34d399" : "#94a3b8";

    get("elevation").textContent =
        "Elevation: " + elevation.toFixed(2) + "°";

    get("status").textContent = c.status;

    get("status").style.color =
        c.status === "PASS" ? "#34d399" :
        c.status === "WARNING" ? "#fbbf24" : "#f87171";

    get("unserved").textContent =
        c.unserved.toFixed(2) + " Wh unserved";

    Plotly.restyle("map", {
        lat: [[data.lat[index]]],
        lon: [[data.lon[index]]]
    }, [2]);

    ["powerChart", "batteryChart", "commChart"]
        .forEach(id => {
            Plotly.relayout(id, {
                "shapes[0].x0": data.hours[index],
                "shapes[0].x1": data.hours[index]
            });
        });
}

function pause() {
    clearInterval(timer);
    playing = false;
    get("play").textContent = "Play";
}

get("play").onclick = () => {

    if (playing) {
        pause();
        return;
    }

    if (index >= data.hours.length - 1) {
        index = 0;
    }

    playing = true;
    get("play").textContent = "Pause";

    timer = setInterval(() => {

        index = Math.min(
            index + Number(get("speed").value),
            data.hours.length - 1
        );

        update();

        if (index === data.hours.length - 1) {
            pause();
        }

    }, 220);
};

get("reset").onclick = () => {

    pause();
    index = 0;
    update();
};

get("timeline").oninput = event => {

    index = Number(event.target.value);
    update();
};

get("configuration").onchange = event => {

    selected = event.target.value;

    const c = data.configurations[selected];

    Plotly.restyle(
        "powerChart", {y: [c.solar, c.demand]}, [0, 1]
    );

    Plotly.restyle(
        "batteryChart", {y: [c.soc]}, [0]
    );

    update();
};

initialize();

</script>

</body>
</html>
"""

# EMBED PLOTLY AND SIMULATION RESULTS

html = html.replace(
    "__PLOTLY_JS__",
    get_plotlyjs()
)

html = html.replace(
    "__SIMULATION_DATA__",
    json.dumps(data, allow_nan=False).replace("</", "<\\/")
)

# EXPORT THE DASHBOARD

output = RESULTS / "mission_control.html"

output.write_text(
    html,
    encoding="utf-8"
)

print("\nCUBESAT MISSION CONTROL")
print("----------------------------------")
print("Dashboard generated successfully!")
print(f"Saved to: {output}")

webbrowser.open(output.resolve().as_uri())
