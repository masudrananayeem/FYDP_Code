
# BI-EDE | Stage 01 | Task S1.09
# Visual Review Cell 01
# Display remaining comparison sheets

from pathlib import Path
from PIL import Image
from IPython.display import display

SHEET_DIR = Path(
    "/kaggle/working/BI-EDE_Research/"
    "manifests/duplicate_audit/"
    "expanded_review/comparison_sheets"
)

for number in [2, 3, 4]:

    path = SHEET_DIR / (
        f"review_sheet_{number:02d}.png"
    )

    assert path.is_file(), f"Missing: {path}"

    print("=" * 60)
    print(f"BI-EDE | COMPARISON SHEET {number:02d}")
    print("=" * 60)

    with Image.open(path) as img:
        display(img.copy())
