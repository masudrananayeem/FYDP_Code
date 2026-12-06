# ============================================================
# BI-EDE | Cell 143K-R
# Corrected remote inventory + automatic training launch
# ============================================================

import csv
import io
import re
import subprocess
import ast

# 1. Recover original launcher.

matches143R = [
    source
    for source in get_ipython().user_ns["In"]
    if isinstance(source, str)
    and "# BI-EDE | Cell 143K\n" in source[:500]
    and "# 6. Automated dual-GPU execution" in source
]

assert matches143R, "Original Cell 143K not found"

original143R = matches143R[-1]

assert not (BASE / ".launcher_active").exists()

print("Original launcher: RECOVERED")
print("Previous preparation: PRESERVED")

# 2. Correct Kaggle inventory parsing.

owned = set()
seen_pages = set()

for page in range(1, 501):

    result = subprocess.run(
        [
            "kaggle", "datasets", "list",
            "--mine", "--csv",
            "--page", str(page)
        ],
        capture_output=True,
        text=True,
        timeout=120
    )

    assert result.returncode == 0, result.stderr

    lines = [
        line.strip()
        for line in result.stdout.lstrip("\ufeff").splitlines()
        if line.strip()
        and not line.strip().lower().startswith("warning:")
    ]

    if not lines:
        break

    # Kaggle may return a plain-text end-of-list
    # message instead of a CSV header.

    if all(
        re.fullmatch(
            r"no datasets found[.!]?",
            line,
            flags=re.IGNORECASE
        )
        for line in lines
    ):
        print("Inventory pagination complete:", page)
        break

    reader = csv.DictReader(
        io.StringIO("\n".join(lines)),
        skipinitialspace=True
    )

    fields = reader.fieldnames or []

    normalized = {
        re.sub(r"[^a-z0-9]", "", field.lower()): field
        for field in fields
    }

    ref_key = next(
        (
            normalized[key]
            for key in [
                "ref",
                "datasetref",
                "reference"
            ]
            if key in normalized
        ),
        None
    )

    if ref_key is None:

        print("Unexpected inventory response:")
        print("\n".join(lines[:5]))

        raise RuntimeError(
            "Unrecognized Kaggle CSV format. "
            "Training remains blocked."
        )

    rows = list(reader)

    if not rows:
        break

    refs = frozenset(
        row[ref_key].strip()
        for row in rows
    )

    assert all(
        re.fullmatch(
            r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+",
            ref
        )
        for ref in refs
    ), "Invalid dataset references"

    assert refs not in seen_pages, (
        "Repeated inventory page"
    )

    seen_pages.add(refs)
    owned.update(refs)

    print(
        "Inventory page:", page,
        "| Datasets:", len(refs),
        flush=True
    )

else:

    raise RuntimeError("Inventory incomplete")

# 3. Verify authentication and private dataset visibility.

assert (
    "mdmahamudulhanhv/"
    "bi-ede-cnext-t1-s42-20261130-213847"
) in owned

print("Authenticated remote inventory: PASS")
print("Private datasets discovered:", len(owned))

# 4. Continue original launcher from the remaining
# duplicate-run safety checks.

marker143R = (
    "# Positive control: known private baseline dataset."
)

assert original143R.count(marker143R) == 1

remaining143R = original143R[
    original143R.index(marker143R):
]

ast.parse(remaining143R)

print("Original duplicate-run guards: PRESERVED")
print("Original training configuration: UNCHANGED")
print("\nCONTINUING AUTOMATED TRAINING\n")

exec(
    compile(
        remaining143R,
        "cell143_recovered_launcher.py",
        "exec"
    ),
    globals()
)
