"""Output-based engineering validation for CubeSat Mission Simulator V2.

Run from any directory: python src/validation_v2.py
Writes results/validation_report.csv and results/validation_report.txt.
PASS = tested condition satisfied; FAIL = discrepancy; SKIP = evidence missing.
This is not flight qualification or independent validation against telemetry.
"""
from pathlib import Path
import sys
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
KEYS = ["satellite", "configuration", "mission_age_years", "controller", "fault"]
REPORT = []
TOL = 0.03  # accommodates rounding in exported summary tables


def record(area, name, status, detail):
    REPORT.append(dict(area=area, check=name, result=status, detail=str(detail)))


def check(area, name, ok, detail):
    record(area, name, "PASS" if bool(ok) else "FAIL", detail)


def skip(area, name, detail):
    record(area, name, "SKIP", detail)


def read(name):
    path = RESULTS / name
    if not path.exists():
        record("Inputs", name, "FAIL", "Missing required file")
        return None
    try:
        df = pd.read_csv(path)
        record("Inputs", name, "PASS", f"{len(df):,} rows")
        return df
    except Exception as exc:
        record("Inputs", name, "FAIL", str(exc))
        return None


def cols(df, names, area, label):
    if df is None:
        skip(area, label, "Input unavailable")
        return False
    missing = sorted(set(names) - set(df.columns))
    if missing:
        skip(area, label, "Missing columns: " + ", ".join(missing))
        return False
    return True


def numeric(df, name):
    return pd.to_numeric(df[name], errors="coerce").to_numpy(dtype=float)


def finite(a):
    return np.isfinite(a).all()


def approx(a, b, atol=TOL):
    return finite(a) and finite(b) and np.allclose(a, b, atol=atol, rtol=0)


def in_range(a, lo, hi):
    return finite(a) and np.all((a >= lo) & (a <= hi))


def audit_orbits(orbit, comm, fleet):
    area = "Orbit and communications"
    needed = ["satellite", "elapsed_minutes", "latitude_deg", "longitude_deg",
              "altitude_km", "speed_km_s", "sunlit"]
    if cols(orbit, needed, area, "Orbit columns"):
        check(area, "Five distinct reference satellites", orbit.satellite.nunique() == 5,
              f"{orbit.satellite.nunique()} satellites")
        if "norad_id" in orbit:
            ids = orbit.groupby("satellite").norad_id.nunique()
            check(area, "Distinct NORAD identifiers", (ids == 1).all() and
                  orbit.norad_id.nunique() == 5, f"{orbit.norad_id.nunique()} distinct IDs")
        for name, g in orbit.groupby("satellite"):
            g = g.sort_values("elapsed_minutes")
            t = numeric(g, "elapsed_minutes")
            check(area, f"{name}: full minute grid", len(t) == 1441 and
                  approx(t, np.arange(1441), .001), f"{len(t)} records")
            check(area, f"{name}: geographic bounds",
                  in_range(numeric(g, "latitude_deg"), -90, 90) and
                  in_range(numeric(g, "longitude_deg"), -180, 180),
                  "Latitude and longitude within valid degrees")
            h = numeric(g, "altitude_km")
            v = numeric(g, "speed_km_s")
            # Broad sanity check, not an independent orbit propagator.
            check(area, f"{name}: LEO altitude and speed", in_range(h, 100, 2000) and
                  in_range(v, 5, 10), f"Altitude {h.min():.1f}–{h.max():.1f} km; speed {v.min():.2f}–{v.max():.2f} km/s")
            check(area, f"{name}: illumination flags", g.sunlit.astype(str).str.lower().isin(
                ["true", "false", "0", "1"]).all(), "Boolean sunlight states")
    if cols(comm, ["satellite", "elapsed_minutes", "elevation_deg",
                   "communication_available"], area, "Communications columns"):
        for name, g in comm.groupby("satellite"):
            g = g.sort_values("elapsed_minutes")
            t, elev = numeric(g, "elapsed_minutes"), numeric(g, "elevation_deg")
            check(area, f"{name}: full 10-second radio grid", len(t) == 8641 and
                  approx(t, np.arange(8641)/6, .001), f"{len(t)} records")
            flags = g.communication_available.astype(str).str.lower()
            visible = flags.isin(["true", "1"]).to_numpy()
            valid = flags.isin(["true", "false", "0", "1"]).all()
            away = np.abs(elev - 10) > .01  # rounding near visibility threshold
            check(area, f"{name}: 10° contact threshold", valid and
                  in_range(elev, -90, 90) and np.all(visible[away] == (elev[away] >= 10)),
                  "Geometric visibility only")
    if cols(fleet, ["satellite", "orbital_period_minutes", "inclination_deg"],
            area, "Fleet summary columns"):
        check(area, "LEO period and inclination sanity", in_range(numeric(fleet, "orbital_period_minutes"), 80, 130)
              and in_range(numeric(fleet, "inclination_deg"), 0, 180),
              "Broad physical bounds; no comparison against independent ephemeris")


def audit_operations(summary, timeline):
    area = "Operations"
    required = KEYS + ["status", "minimum_soc_pct", "max_temp_c", "unserved_energy_wh",
                       "data_downlinked_mb", "solar_health_pct", "battery_health_pct",
                       "usable_battery_wh", "safe_mode_minutes"]
    ts_required = KEYS + ["elapsed_hours", "battery_soc_pct", "temperature_c",
                          "solar_power_w", "power_demand_w", "payload_power_delivered_w",
                          "storage_mb", "data_downlinked_mb", "mode"]
    if not cols(summary, required, area, "Summary schema"):
        return
    if not cols(timeline, ts_required, area, "Timeline schema"):
        return
    check(area, "400 unique scenarios", len(summary) == 400 and
          not summary.duplicated(KEYS).any(), f"{len(summary)} rows; {summary.duplicated(KEYS).sum()} duplicate keys")
    sats = set(summary.satellite)
    configs = set(summary.configuration)
    expected = {(s, c, a, ctrl, fault) for s in sats for c in configs
                for a in range(6) for ctrl in ["Protected", "Unprotected"]
                for fault in (["Nominal", "Solar loss", "Battery loss"] if a == 5 else ["Nominal"])}
    actual = set(summary[KEYS].itertuples(index=False, name=None))
    check(area, "Complete experimental matrix", len(sats) == len(configs) == 5 and actual == expected,
          f"{len(expected - actual)} missing, {len(actual - expected)} unexpected combinations")
    check(area, "Valid status labels", summary.status.isin(["PASS", "WARNING", "FAIL"]).all(),
          summary.status.value_counts().to_dict())
    for c, lo, hi in [("solar_health_pct",0,100), ("battery_health_pct",0,100),
                      ("usable_battery_wh",0,np.inf), ("unserved_energy_wh",0,np.inf),
                      ("safe_mode_minutes",0,1440), ("data_downlinked_mb",0,np.inf)]:
        check(area, f"Summary bounds: {c}", in_range(numeric(summary,c),lo,hi), f"Expected range {lo} to {hi}")
    lookup = {tuple(row[k] for k in KEYS): row for _, row in summary.iterrows()}
    groups = timeline.groupby(KEYS, sort=False, dropna=False)
    check(area, "Timeline matches summary keys", set(groups.groups) == set(lookup),
          f"{len(groups)} timeline scenarios; {len(lookup)} summary keys")
    bad = {}
    def verify(label, ok, key):
        count, examples = bad.setdefault(label, [0, []])
        if not bool(ok):
            bad[label][0] += 1
            if len(examples) < 4:
                examples.append(" / ".join(map(str,key)))
    # Optional ledgers: use only explicitly cumulative quantities with clear units.
    energy_names = ["cumulative_solar_energy_wh", "cumulative_demanded_energy_wh",
                    "cumulative_unserved_energy_wh", "cumulative_discarded_energy_wh",
                    "battery_energy_wh", "cumulative_energy_losses_wh"]
    data_names = ["cumulative_data_generated_mb", "cumulative_data_dropped_mb"]
    has_energy = set(energy_names).issubset(timeline.columns) and "energy_generated_wh" in summary.columns
    has_data = set(data_names).issubset(timeline.columns) and {"data_generated_mb", "data_dropped_mb", "final_storage_mb"}.issubset(summary.columns)
    capacity_names = {"battery_capacity_wh", "battery_energy_wh", "cumulative_fault_energy_loss_wh"}
    has_capacity = capacity_names.issubset(timeline.columns) and "fault_energy_loss_wh" in summary.columns
    status_names = {"min_temp_c", "data_dropped_mb", "initial_battery_energy_wh", "final_battery_energy_wh"}
    has_status = has_energy and has_data and status_names.issubset(summary.columns)
    # The telemetry CSV stores five decimal places: allow rounding, not model discrepancies.
    ledger_tol = 0.0001
    if not has_energy:
        skip("Conservation", "Independent energy ledger",
             "Requires per-sample battery energy plus cumulative solar, demand, unserved, discarded and total loss energy (including conversion and fault losses). Missing: " +
             ", ".join(sorted(set(energy_names)-set(timeline.columns))))
    if not has_data:
        skip("Conservation", "Independent data ledger",
             "Requires generated and dropped data as cumulative counters. Missing: " +
             ", ".join(sorted(set(data_names)-set(timeline.columns))))
    for key, g in groups:
        row = lookup.get(key)
        if row is None:
            continue
        g = g.sort_values("elapsed_hours")
        t = numeric(g,"elapsed_hours")
        soc = numeric(g,"battery_soc_pct")
        temp = numeric(g,"temperature_c")
        solar = numeric(g,"solar_power_w")
        demand = numeric(g,"power_demand_w")
        payload = numeric(g,"payload_power_delivered_w")
        storage = numeric(g,"storage_mb")
        down = numeric(g,"data_downlinked_mb")
        verify("Complete 24-hour timeline", len(t)==1441 and approx(t,np.arange(1441)/60,.0006),key)
        verify("Charge remains within 0–100%", in_range(soc,-.001,100.001),key)
        verify("Temperature values finite", finite(temp),key)
        verify("Nonnegative solar generation", in_range(solar,0,np.inf),key)
        # Final sample has no next integration interval.
        verify("Nonnegative loads and payload ≤ total demand", in_range(demand[:-1],0,np.inf)
               and in_range(payload[:-1],0,np.inf) and np.all(payload[:-1]<=demand[:-1]+.002),key)
        verify("Storage capacity 0–16 MB", in_range(storage,-.001,16.001),key)
        verify("Downlink cumulative and nonnegative", in_range(down,-.001,np.inf)
               and np.all(np.diff(down)>=-.0001),key)
        if len(t)==0:
            continue
        verify("Summary minimum charge matches samples", abs(np.min(soc)-row.minimum_soc_pct)<=TOL,key)
        verify("Summary peak temperature matches samples", abs(np.max(temp)-row.max_temp_c)<=TOL,key)
        verify("Summary final downlink matches samples", abs(down[-1]-row.data_downlinked_mb)<=TOL,key)
        # A PASS must at least avoid hard thermal/charge violations and deprivation.
        if row.status=="PASS":
            verify("PASS scenarios respect hard temperature and charge limits",
                   np.max(temp)<=60+TOL and np.min(temp)>=-15-TOL and np.min(soc)>=20-TOL,key)
            verify("PASS scenarios meet modeled electrical demand", row.unserved_energy_wh<=TOL,key)
        # Finite-energy bound for unserved demand over the modeled day.
        if len(t)==1441 and finite(demand[:-1]):
            energy_demand = np.sum(demand[:-1])/60
            verify("Unserved energy cannot exceed total demanded energy",
                   -.001<=row.unserved_energy_wh<=energy_demand+.1,key)
        if has_energy:
            gen,load,unserved,waste,battery,loss = [numeric(g,c) for c in energy_names]
            delta=lambda x:x-x[0]
            residual=delta(gen)+delta(unserved)-delta(load)-delta(waste)-delta(loss)-delta(battery)
            counters = [gen, load, unserved, waste, loss]
            counter_ok = all(finite(a) and abs(a[0]) <= ledger_tol and
                             np.all(np.diff(a) >= -ledger_tol) for a in counters)
            verify("Independent energy ledger (Wh)", finite(residual)
                   and np.max(np.abs(residual)) <= ledger_tol and counter_ok
                   and approx(np.diff(gen), solar[:-1] / 60, ledger_tol)
                   and approx(np.diff(load), demand[:-1] / 60, ledger_tol)
                   and abs(unserved[-1] - row.unserved_energy_wh) <= ledger_tol
                   and abs(gen[-1] - row.energy_generated_wh) <= ledger_tol, key)
        if has_data:
            generated,dropped=[numeric(g,c) for c in data_names]
            residual=(generated-generated[0])-(dropped-dropped[0])-(down-down[0])-(storage-storage[0])
            verify("Independent data ledger (MB)", finite(residual)
                   and np.max(np.abs(residual)) <= ledger_tol
                   and all(finite(a) and abs(a[0]) <= ledger_tol and
                           np.all(np.diff(a) >= -ledger_tol) for a in [generated, dropped, down])
                   and approx(np.diff(generated), payload[:-1] * .20 / 60, ledger_tol)
                   and abs(generated[-1] - row.data_generated_mb) <= ledger_tol
                   and abs(dropped[-1] - row.data_dropped_mb) <= ledger_tol
                   and abs(storage[-1] - row.final_storage_mb) <= ledger_tol, key)
        if has_status:
            # Recompute status using full-precision exported summary values so
            # the exact 1e-8 Wh/MB limits are not confused with CSV rounding.
            # First reconcile all related state and ledger values to the timeline.
            agreement = (abs(np.min(temp) - row.min_temp_c) <= ledger_tol
                         and abs(np.max(temp) - row.max_temp_c) <= ledger_tol
                         and abs(np.min(soc) - row.minimum_soc_pct) <= ledger_tol
                         and abs(battery[0] - row.initial_battery_energy_wh) <= ledger_tol
                         and abs(battery[-1] - row.final_battery_energy_wh) <= ledger_tol
                         and abs(unserved[-1] - row.unserved_energy_wh) <= ledger_tol
                         and abs(dropped[-1] - row.data_dropped_mb) <= ledger_tol)
            hard_violation = any([row.unserved_energy_wh > 1e-8,
                                  row.min_temp_c < -15, row.max_temp_c > 60])
            caution = any([row.minimum_soc_pct < 20, row.min_temp_c < 0,
                           row.max_temp_c > 45, row.data_dropped_mb > 1e-8,
                           row.final_battery_energy_wh + 1e-8 < row.initial_battery_energy_wh])
            expected_status = "FAIL" if hard_violation else "WARNING" if caution else "PASS"
            verify("Exact mission status logic", agreement and row.status == expected_status, key)
        if has_capacity:
            cap = numeric(g, "battery_capacity_wh")
            stored = numeric(g, "battery_energy_wh")
            fault_loss = numeric(g, "cumulative_fault_energy_loss_wh")
            is_fault = key[-1] == "Battery loss"
            after = t >= 8 - .00001
            start_cap = cap[0]
            expected_cap = np.where(after & is_fault, start_cap * .70, start_cap)
            nominal_key = tuple(key[:-1]) + ("Nominal",)
            ok = (finite(cap) and np.all(cap > 0) and finite(stored)
                  and np.all(stored >= -ledger_tol) and np.all(stored <= cap + ledger_tol)
                  and approx(cap, expected_cap, ledger_tol)
                  and approx(soc, 100 * stored / cap, .001)
                  and abs(cap[-1] - row.usable_battery_wh) <= ledger_tol
                  and abs(fault_loss[-1] - row.fault_energy_loss_wh) <= ledger_tol)
            if is_fault:
                if nominal_key not in groups.groups:
                    ok = False
                else:
                    ng = groups.get_group(nominal_key).sort_values("elapsed_hours")
                    nb = numeric(ng, "battery_energy_wh")
                    nc = numeric(ng, "battery_capacity_wh")
                    fault_index = np.flatnonzero(after)
                    if len(nb) != len(t) or not len(fault_index):
                        ok = False
                    else:
                        j = fault_index[0]
                        expected_loss = np.where(after, .30 * nb[j], 0.0)
                        ok = (ok and approx(cap[:j], nc[:j], ledger_tol)
                              and approx(stored[:j], nb[:j], ledger_tol)
                              and approx(fault_loss, expected_loss, ledger_tol)
                              and abs(stored[j] - .70 * nb[j]) <= ledger_tol)
            else:
                ok = ok and approx(fault_loss, np.zeros_like(fault_loss), ledger_tol)
            verify("Battery capacity step at fault injection", ok, key)
    for label,(count,examples) in bad.items():
        check(area,label,count==0,f"{count} violating scenarios" + ("; examples: "+"; ".join(examples) if examples else ""))

    # Nominal aging snapshots: compare each design on the same reference orbit and controller.
    area = "Lifetime"
    nom = summary[summary.fault=="Nominal"]
    aging_bad = []
    for key,g in nom.groupby(["satellite","configuration","controller"]):
        g=g.sort_values("mission_age_years")
        solar=numeric(g,"solar_health_pct")
        battery=numeric(g,"battery_health_pct")
        cap=numeric(g,"usable_battery_wh")
        age=numeric(g,"mission_age_years")
        ok=(len(age)==6 and approx(age,np.arange(6),.001) and finite(solar) and finite(battery)
            and finite(cap) and abs(solar[0]-100)<=TOL and abs(battery[0]-100)<=TOL
            and np.all(np.diff(solar)<=TOL) and np.all(np.diff(battery)<=TOL)
            and np.all(np.diff(cap)<=TOL) and cap[0]>0
            and approx(cap,cap[0]*battery/100,.04))
        if not ok: aging_bad.append(str(key))
    check(area,"Health starts at 100%, decays monotonically, capacity follows battery health",
          not aging_bad and len(nom)>0, f"{len(aging_bad)} violating groups; {aging_bad[:3]}")
    skip(area,"Independent battery aging-rate calibration",
         "Requires source assumptions, cycling history and external cell test data; monotonicity is not calibration.")

    area="Controller and faults"
    paired=summary.pivot_table(index=["satellite","configuration","mission_age_years","fault"],
                                columns="controller",values="status",aggfunc="first")
    if {"Protected","Unprotected"}.issubset(paired.columns):
        valid=paired.dropna(subset=["Protected","Unprotected"])
        protected=int((valid.Protected=="FAIL").sum())
        unprotected=int((valid.Unprotected=="FAIL").sum())
        check(area,"Paired controller results",len(valid)==200,
              f"{len(valid)} pairs; protected failures {protected}; unprotected failures {unprotected}")
        # A measured outcome, not a universal requirement for every individual scenario.
        check(area,"Protection reduces aggregate modeled failures",protected<unprotected,
              f"{unprotected} → {protected} failures (same modeled scenarios)")
    else:
        skip(area,"Paired controller results","Both controller variants required")
    # Compare the prescribed 50% solar generation reduction to nominal.
    bad_fault=[]; compared=0
    for key,g in groups:
        if key[-1]!="Solar loss": continue
        nomkey=tuple(key[:-1])+("Nominal",)
        if nomkey not in groups.groups: continue
        nominal=groups.get_group(nomkey).sort_values("elapsed_hours")
        fault=g.sort_values("elapsed_hours")
        p=numeric(fault,"solar_power_w"); q=numeric(nominal,"solar_power_w")
        t=numeric(fault,"elapsed_hours")
        if len(p)!=len(q) or len(t)!=len(p): continue
        before=t<8-.00001; after=(t>=8-.00001)&(q>.1)
        if not after.any(): continue
        compared+=1
        if not (approx(p[before],q[before],.0001) and approx(p[~before],.50*q[~before],.0001)):
            bad_fault.append(str(key))
    if compared:
        check(area,"Solar fault acts after hour 8",not bad_fault,
              f"{compared} comparisons; {len(bad_fault)} violations; {bad_fault[:3]}")
    else:
        skip(area,"Solar fault acts after hour 8","No comparable illuminated fault intervals")
    if not has_capacity:
        skip(area,"Battery capacity step at fault injection",
             "Requires time-resolved battery capacity, energy and fault-loss ledger.")
    if not has_status:
        skip(area,"Exact mission status logic",
             "Requires full-precision summary limits and cumulative energy/data ledgers.")


def main():
    RESULTS.mkdir(parents=True,exist_ok=True)
    print("CUBESAT ENGINEERING VALIDATION")
    print("Reading results and checking scenario invariants...")
    orbit=read("fleet_orbit_data.csv")
    comm=read("fleet_communications_data.csv")
    fleet=read("fleet_summary.csv")
    summary=read("operations_summary.csv")
    timeline=read("operations_timeseries.csv.gz")
    for area,call,args in [("Orbit and communications",audit_orbits,(orbit,comm,fleet)),
                           ("Operations",audit_operations,(summary,timeline))]:
        try:
            call(*args)
        except Exception as exc:
            record(area,"Audit execution","FAIL",f"{type(exc).__name__}: {exc}")
    report=pd.DataFrame(REPORT)
    report.to_csv(RESULTS/"validation_report.csv",index=False)
    counts=report.result.value_counts()
    lines=["CUBESAT ENGINEERING VALIDATION","="*46,
           "Output-based consistency checks; not flight qualification.",
           f"PASS: {counts.get('PASS',0)}  FAIL: {counts.get('FAIL',0)}  SKIP: {counts.get('SKIP',0)}",
           "",report.to_string(index=False),"",
           "SKIP means insufficient evidence, not a pass. A scenario FAIL is distinct from a validation FAIL."]
    (RESULTS/"validation_report.txt").write_text("\n".join(lines),encoding="utf-8")
    print("\n".join(lines[:5]))
    flagged=report[report.result!="PASS"]
    if len(flagged):
        for _,r in flagged.iterrows():
            print(f"[{r.result}] {r.check}: {r.detail}")
    print("\nReports saved in results/validation_report.csv and validation_report.txt")
    return 1 if counts.get("FAIL",0) else 0


if __name__=="__main__":
    sys.exit(main())
