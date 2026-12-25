"""Read-only JSON status of a single paired run. No commands or environments logged."""
import datetime as dt
import json
import pathlib
import re
import subprocess
import sys

def number(text, key):
    m = re.search(r":" + re.escape(key) + r"\s+([-+0-9.]+(?:[dDeE][-+]?\d+)?)", text)
    if not m:
        return None
    v = m.group(1).lower().replace("d", "e")
    return float(v) if "." in v or "e" in v else int(v)

def bench(text):
    b = {k.lower(): number(text, k) for k in ["WINS","LOSSES","DRAWS","CAPS","PLIES","SCORE"]}
    if b["wins"] is None:
        return None
    total = sum(b[k] for k in ("wins","losses","draws","caps"))
    b["games"] = total
    b["true_draw_rate"] = b["draws"] / total if total else None
    b["cap_rate"] = b["caps"] / total if total else None
    actual = total - b["caps"]
    b["score_excluding_caps"] = (b["wins"] + .5*b["draws"]) / actual if actual else None
    return b

props = ["ActiveState","SubState","ControlGroup","CPUUsageNSec","MemoryCurrent",
         "MemoryPeak","MemoryHigh","MemoryMax","MemorySwapMax"]

def unit_info(unit):
    r = subprocess.run(["systemctl","--user","show",unit + ".service", *
                        ["--property="+p for p in props]],capture_output=True,text=True)
    result = dict(x.split("=",1) for x in r.stdout.splitlines() if "=" in x)
    cg = result.pop("ControlGroup", "")
    result["worker_affinities"] = []
    try:
        for pid in pathlib.Path("/sys/fs/cgroup"+cg+"/cgroup.procs").read_text().split():
            vals = dict(x.split(":",1) for x in pathlib.Path("/proc",pid,"status").read_text().splitlines()
                        if ":" in x)
            if vals.get("Name","").strip() in ("sbcl","python","python3"):
                result["worker_affinities"].append({"name":vals["Name"].strip(),
                                                    "cpus":vals["Cpus_allowed_list"].strip()})
    except (FileNotFoundError, OSError):
        pass
    return result

def read_arm(unit, path, seed, cpu):
    p = pathlib.Path(path)
    out = {"unit":unit,"path":path,"seed":int(seed),"cpu":int(cpu),"mode":p.name.split("-",1)[1]}
    status = p/"status.tsv"
    out["status"] = status.read_text().strip().split("\t")[-1] if status.exists() else "not-started"
    out["service"] = unit_info(unit)
    checkpoint = p/"checkpoint.sexp"
    if checkpoint.exists():
        with checkpoint.open() as f:
            out["checkpoint_generation"] = number(f.read(4096),"GENERATION")
        out["checkpoint_utc"] = dt.datetime.fromtimestamp(checkpoint.stat().st_mtime, dt.timezone.utc).isoformat()
    keys = ["GAMES","DECISIVE","DRAWS","CAPS","PLIES","UPDATES"]
    totals = dict.fromkeys((k.lower() for k in keys),0)
    latest = None
    initial = None
    final = None
    gen = 0
    for line in (p/"train.log").read_text().splitlines() if (p/"train.log").exists() else []:
        if line.startswith("Initial held-out:"):
            initial = bench(line)
        elif line.startswith("Final held-out:"):
            final = bench(line)
        elif line.startswith("elapsed_seconds="):
            out["timing"] = {k:float(v) for k,v in (x.split("=",1) for x in line.split())}
        elif line.startswith("(:GENERATION ") and line.endswith(")") and number(line,"COMPLETED-GENERATION") is not None:
            gen = number(line,"COMPLETED-GENERATION")
            for k in keys:
                totals[k.lower()] += number(line,k) or 0
            out["latest_topology"] = {k.lower(): number(line,k) for k in
                                       ["ELITE-NODES","ELITE-GENES","POPULATION-MAX-NODES","POPULATION-MAX-GENES","SPECIES"]}
            if ":BENCHMARK " in line:
                latest = bench(line.split(":BENCHMARK ",1)[1]) | {"generation":gen}
    out["logged_generation"] = gen
    out["training_totals"] = totals
    out["training_true_draw_rate"] = totals["draws"]/totals["games"] if totals["games"] else None
    out["training_cap_rate"] = totals["caps"]/totals["games"] if totals["games"] else None
    out["initial_benchmark"] = initial
    out["latest_benchmark"] = final or latest or initial
    out["final_benchmark"] = final
    return out

def main(base):
    arms = []
    for line in (pathlib.Path(base)/"units.tsv").read_text().splitlines():
        arms.append(read_arm(*line.split("\t")))
    pairs = []
    for seed in sorted({a["seed"] for a in arms}):
        a,b = [a for a in arms if a["seed"]==seed]
        if a["mode"]!="lamarckian":
            a,b=b,a
        x,y=a["latest_benchmark"],b["latest_benchmark"]
        pairs.append({"seed":seed,"lamarckian_score":x["score"] if x else None,
                      "control_score":y["score"] if y else None,
                      "difference_percentage_points":100*(x["score"]-y["score"]) if x and y else None,
                      "both_final":bool(a["final_benchmark"] and b["final_benchmark"])})
    mem = {x.split(":")[0]:int(x.split()[1]) for x in pathlib.Path("/proc/meminfo").read_text().splitlines()
           if x.startswith("MemAvailable:")}
    thermal = {}
    for p in pathlib.Path("/sys/class/thermal").glob("thermal_zone*"):
        try:
            thermal[p.name + ":" + (p/"type").read_text().strip()] = int((p/"temp").read_text())/1000
        except (OSError, ValueError):
            pass
    print(json.dumps({"checked_utc":dt.datetime.now(dt.timezone.utc).isoformat(),
                      "arms":arms,"pairs":pairs,"mem_available_kib":mem.get("MemAvailable"),
                      "memory_pressure":pathlib.Path("/proc/pressure/memory").read_text().strip(),
                      "thermal_c":thermal}, indent=2))
if __name__=="__main__":
    main(sys.argv[1])
