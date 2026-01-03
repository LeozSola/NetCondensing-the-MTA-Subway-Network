# netCondense.py  –  standalone runner for TKDE-17 NetCondense
# ------------------------------------------------------------
#  • Calls MATLAB getScores() to compute edge/time scores
#  • Calls merge.netCondenseRoutine to perform the merge
#  • Writes   G_flat.txt_edgeScores   and   G_flat.txt_timeScores
#
#  Run:  python netCondense.py
#  Edit the USER CONFIG block as needed.
# ------------------------------------------------------------

import sys
import pathlib
import subprocess
import time

# ---------------- USER CONFIG ---------------------------------
NC_DIR    = pathlib.Path("NetCondense-master")           # repo root
TEMPORAL_FILE = pathlib.Path("Data/synthetic_temporal_edges.txt")              # edge list
ALPHA_N   = 0.40                                         # keep 40 % nodes
ALPHA_T   = 0.20                                         # keep 20 % layers
MATLAB_EXE = r"C:\Program Files\MATLAB\R2024b\bin\win64\matlab.exe"
# --------------------------------------------------------------

# Make sure Python can import "merge" from the repo
sys.path.insert(0, str(NC_DIR))
from merge import netCondenseRoutine

ROOT_DIR = pathlib.Path(__file__).parent.resolve()
start    = time.time()

print("NetCondense wrapper")
print("-------------------")
print("Flat file :", TEMPORAL_FILE.resolve())
print("alphaN    :", ALPHA_N)
print("alphaT    :", ALPHA_T)
print("MATLAB exe:", MATLAB_EXE)
print("Repo root :", ROOT_DIR)
print()

# 1) MATLAB call to getScores
repo_path = NC_DIR.as_posix()          # NetCondense-master path
flat_path = TEMPORAL_FILE.as_posix()

matlab_cmd = (
    f"addpath('{repo_path}');"        # <-- points to getScores.m
    f"getScores('{flat_path}');"
    "quit;"
)


print("Running MATLAB getScores...")
subprocess.check_call([
    MATLAB_EXE, "-nosplash", "-nojvm", "-r", matlab_cmd
])

# 2) Merge routine
print("Running netCondenseRoutine (Python)...")
netCondenseRoutine(
    str(TEMPORAL_FILE),
    ALPHA_N,
    ALPHA_T,
    str(TEMPORAL_FILE) + "_edgeScores",
    str(TEMPORAL_FILE) + "_timeScores"
)

elapsed = time.time() - start
print("\nFinished in %.2f minutes" % (elapsed / 60.0))
print("Outputs:")
print("  ", TEMPORAL_FILE.with_name(TEMPORAL_FILE.name + "_edgeScores"))
print("  ", TEMPORAL_FILE.with_name(TEMPORAL_FILE.name + "_timeScores"))
