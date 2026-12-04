"""Runs all revision analyses (v2_43-v2_47 and the RF PR-AUC interval) on the local machine and logs each step.
Usage (from src/): python run_revision_local.py"""
import subprocess, sys, time, os, json, platform
from pathlib import Path
SRC = Path(__file__).resolve().parent; OUT = SRC.parent / "results" / "revision_v2"; OUT.mkdir(parents=True, exist_ok=True)
py = sys.executable; status = {"started": time.strftime("%Y-%m-%d %H:%M:%S"), "python": py, "platform": platform.platform(), "steps": []}
def save(): json.dump(status, open(OUT / "run_status.json", "w"), indent=1)
def run(args, name):
    t = time.time(); log = open(OUT / f"log_{name}.txt", "w")
    rc = subprocess.call([py] + args, cwd=SRC, stdout=log, stderr=subprocess.STDOUT); log.close()
    status["steps"].append({"step": name, "rc": rc, "seconds": round(time.time() - t, 1)}); save()
    if rc != 0: status["failed"] = name; save(); sys.exit(rc)
save()
run(["v2_43_rf_handpicked_refit.py"], "43_rf_refit")
run(["v2_44_validation_rule_and_evaluation.py"], "44_eval")
run(["v2_45_cost_measurement.py"], "45_cost")
N = 3; t = time.time()
procs = [subprocess.Popen([py, "v2_46_rf_shap.py", str(i), str(N)], cwd=SRC, stdout=open(OUT / f"log_46_part{i}.txt", "w"), stderr=subprocess.STDOUT) for i in range(N)]
rcs = [p.wait() for p in procs]; status["steps"].append({"step": "46_rf_shap", "rc": max(rcs), "seconds": round(time.time() - t, 1)}); save()
if max(rcs) != 0: status["failed"] = "46_rf_shap"; save(); sys.exit(1)
run(["v2_46b_rf_shap_merge.py"], "46b_merge")
run(["v2_41_catboost_bernoulli_prauc.py", str(OUT / "final_test_RandomForest.npy"), str(OUT / "y_test.npy"), str(OUT / "v2_48_rf_final_prauc_ci.json")], "48_rf_prauc")
run(["v2_47_lime_fidelity.py"], "47_lime_fidelity")
status["finished"] = time.strftime("%Y-%m-%d %H:%M:%S"); status["done"] = True; save()
