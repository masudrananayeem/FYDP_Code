# ============================================================
# BI-EDE | Cell 126K-R
# Independent Single-GPU Recovery Execution
# No runtime restart | No additional training
# ============================================================

from pathlib import Path
from datetime import datetime, timezone

import os
import sys
import json
import hashlib
import subprocess
import ast

# ------------------------------------------------------------
# 1. Recover original Cell 126K source from notebook history
# ------------------------------------------------------------

history126R = get_ipython().user_ns["In"]

matches126R = [

    (index, source)

    for index, source in enumerate(history126R)

    if isinstance(source, str)

    and "# BI-EDE | Cell 126K\n" in source

    and "def verify_state126(" in source

    and "results126 = []" in source

    and "STATUS: CELL 126K COMPLETE" in source

]

assert len(matches126R) >= 1, (
    "Original Cell 126K source not found in notebook history."
)

index126R, source126R = matches126R[-1]

ast.parse(source126R)

print("Original Cell 126K located: PASS")
print("Notebook history index:", index126R)
print("Original source syntax: PASS")

# ------------------------------------------------------------
# 2. Save original recovery code without modifying it
# ------------------------------------------------------------

ROOT126R = Path(
    "/kaggle/working/BI-EDE_Fresh_GPU_Recovery"
)

ROOT126R.mkdir(
    parents=True,
    exist_ok=True
)

stamp126R = datetime.now(
    timezone.utc
).strftime("%Y%m%dT%H%M%S_%fZ")

SCRIPT126R = ROOT126R / (
    f"fresh_gpu_recovery_{stamp126R}.py"
)

SCRIPT126R.write_text(
    source126R,
    encoding="utf-8"
)

source_sha126R = hashlib.sha256(
    source126R.encode("utf-8")
).hexdigest()

assert hashlib.sha256(
    SCRIPT126R.read_bytes()
).hexdigest() == source_sha126R

print("Original recovery script: SAVED")
print("Source SHA256:", source_sha126R)

# ------------------------------------------------------------
# 3. Independent single-GPU process environment
# ------------------------------------------------------------

env126R = os.environ.copy()

env126R["CUDA_VISIBLE_DEVICES"] = "0"
env126R["PYTHONUNBUFFERED"] = "1"

probe126R = subprocess.run(

    [
        sys.executable,
        "-c",
        (
            "import torch; "
            "assert torch.cuda.is_available(); "
            "assert torch.cuda.device_count() == 1; "
            "print('Visible GPUs:', "
            "torch.cuda.device_count()); "
            "print('GPU:', "
            "torch.cuda.get_device_name(0))"
        )
    ],

    env=env126R,

    capture_output=True,

    text=True

)

print(probe126R.stdout)

assert probe126R.returncode == 0, (
    probe126R.stderr
)

print("Independent GPU isolation: PASS")

# ------------------------------------------------------------
# 4. Execute full original Cell 126K automatically
# ------------------------------------------------------------

LOG126R = ROOT126R / (
    f"recovery_execution_{stamp126R}.log"
)

print("\n" + "=" * 65)
print("STARTING INDEPENDENT GPU RECOVERY")
print("=" * 65)

with open(
    LOG126R,
    "w",
    encoding="utf-8"
) as log:

    process126R = subprocess.Popen(

        [
            sys.executable,
            "-u",
            str(SCRIPT126R)
        ],

        env=env126R,

        stdout=subprocess.PIPE,

        stderr=subprocess.STDOUT,

        text=True,

        bufsize=1

    )

    for line in process126R.stdout:

        print(
            line,
            end="",
            flush=True
        )

        log.write(line)
        log.flush()

    exit126R = process126R.wait()

print("\nSubprocess exit code:", exit126R)

assert exit126R == 0, (
    "Recovery subprocess failed. "
    f"See execution log: {LOG126R}"
)

# ------------------------------------------------------------
# 5. Independently verify recovery report
# ------------------------------------------------------------

REPORT126R = ROOT126R / "recovery_report.json"

assert REPORT126R.is_file()

report126R = json.loads(
    REPORT126R.read_text()
)

log_text126R = LOG126R.read_text()

assert "STATUS: CELL 126K COMPLETE" in log_text126R

assert report126R["verified_runs"] == 3
assert report126R["verified_epochs"] == 28

assert report126R[
    "fresh_gpu_checkpoint_recovery"
] is True

assert report126R[
    "full_resume_state_verified"
] is True

assert report126R[
    "fusion_archive_recovery_verified"
] is True

assert report126R[
    "fusion_prediction_rows"
] == 5232

assert report126R[
    "additional_training_epochs"
] == 0

assert report126R[
    "runtime"
]["visible_gpu_count"] == 1

assert report126R[
    "test_data_accessed"
] is False

print("Independent recovery report: PASS")

# ------------------------------------------------------------
# 6. Save execution evidence
# ------------------------------------------------------------

receipt126R = {

    "created_utc": datetime.now(
        timezone.utc
    ).isoformat(),

    "original_source_sha256": source_sha126R,

    "original_source_modified": False,

    "execution_mode": (
        "independent_single_gpu_subprocess"
    ),

    "subprocess_exit_code": exit126R,

    "visible_gpu_count": 1,

    "verified_runs": 3,

    "verified_epochs": 28,

    "fusion_prediction_rows": 5232,

    "recovery_report_sha256": hashlib.sha256(
        REPORT126R.read_bytes()
    ).hexdigest(),

    "execution_log_sha256": hashlib.sha256(
        LOG126R.read_bytes()
    ).hexdigest(),

    "additional_training_epochs": 0,

    "next_epoch_numerical_replay_tested": False,

    "permanent_remote_report_backup": False,

    "test_data_accessed": False

}

RECEIPT126R = ROOT126R / (
    f"subprocess_recovery_receipt_{stamp126R}.json"
)

RECEIPT126R.write_text(
    json.dumps(receipt126R, indent=2)
)

print("\nExecution log:", LOG126R)
print("Recovery report:", REPORT126R)
print("Subprocess receipt:", RECEIPT126R)

print(
    "Receipt SHA256:",
    hashlib.sha256(
        RECEIPT126R.read_bytes()
    ).hexdigest()
)

print("\nSTATUS: CELL 126K-R COMPLETE")
print("SINGLE GPU ISOLATION: PASS")
print("ORIGINAL RECOVERY CODE: UNCHANGED")
print("FRESH GPU CHECKPOINT RECOVERY: 3/3 PASS")
print("FULL RESUME STATE: VERIFIED")
print("VERIFIED EPOCHS: 28")
print("FUSION PREDICTIONS RECOVERED: 5232")
print("ADDITIONAL TRAINING EPOCHS: 0")
print("PERMANENT REPORT BACKUP: PENDING")
print("FORMAL COMPLETION REVIEW: PENDING")
print("TEST DATA: LOCKED")
