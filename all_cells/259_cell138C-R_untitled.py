# BI-EDE | Cell 138C-R
# Automatic corrected execution of Cell 138C

from pathlib import Path
import hashlib
import ast

history138R = get_ipython().user_ns["In"]

matches138R = [
    source for source in history138R
    if isinstance(source, str)
    and "# BI-EDE | Cell 138C\n" in source[:500]
    and "def validate_fusion(" in source
]

assert matches138R, "Original Cell 138C not found"

original138R = matches138R[-1]

old138R = '''clean = cachelib.FixedEvaluationCache(
    CACHE / "fusion_clean"
)

challenge = cachelib.FixedEvaluationCache(
    CACHE / "fusion_challenge"
)'''

new138R = '''
# Fusion-specific read-only cache adapter.
# Original frozen cache files remain unchanged.

class FusionEvaluationCache(torch.utils.data.Dataset):

    def __init__(self, folder):

        self.folder = Path(folder)

        metadata = json.loads(
            (self.folder / "metadata.json").read_text()
        )

        if isinstance(metadata, list):
            self.rows = metadata
        elif isinstance(metadata, dict):
            self.rows = metadata["rows"]
        else:
            raise TypeError("Unsupported metadata format")

        self.array = np.load(
            self.folder / "images.npy",
            mmap_mode="r",
            allow_pickle=False
        )

        assert len(self.rows) == len(self.array)

        assert self.array.shape == (
            len(self.rows), 3, 384, 384
        )

        assert self.array.dtype == np.float32

        self.is_challenge = (
            self.folder.name == "fusion_challenge"
        )

        for row in self.rows:

            assert isinstance(row, dict)

            assert "file_id" in row
            assert "label" in row

            assert int(row["label"]) in [0, 1, 2]

            if self.is_challenge:
                assert "variant_id" in row

        if self.is_challenge:

            assert len({
                row["variant_id"]
                for row in self.rows
            }) == len(self.rows)

        else:

            assert len({
                row["file_id"]
                for row in self.rows
            }) == len(self.rows)

        print(
            self.folder.name,
            "| Metadata format:",
            type(metadata).__name__,
            "| Images:", len(self.rows),
            "| PASS"
        )

    def __len__(self):

        return len(self.rows)

    def __getitem__(self, index):

        row = self.rows[index]

        image = torch.from_numpy(
            np.array(self.array[index], copy=True)
        )

        assert torch.isfinite(image).all()

        item = {
            "file_id": str(row["file_id"]),
            "label": int(row["label"]),
            "image": image
        }

        if self.is_challenge:

            item["variant_id"] = str(row["variant_id"])

        return item

clean = FusionEvaluationCache(
    CACHE / "fusion_clean"
)

challenge = FusionEvaluationCache(
    CACHE / "fusion_challenge"
)
'''

assert original138R.count(old138R) == 1

corrected138R = original138R.replace(
    old138R,
    new138R,
    1
)

ast.parse(corrected138R)

ROOT138R = Path(
    "/content/drive/MyDrive/BI-EDE_Research"
)

SAVE138R = ROOT138R / "cell138_recovery_v1"

SAVE138R.mkdir(exist_ok=True)

SCRIPT138R = SAVE138R / "cell138_corrected.py"

if SCRIPT138R.exists():

    assert SCRIPT138R.read_text() == corrected138R

else:

    SCRIPT138R.write_text(corrected138R)

print("Original Cell 138C: RECOVERED")
print("Fusion cache adapter: CORRECTED")
print("Corrected code syntax: PASS")
print("Permanent corrected script:", SCRIPT138R)

print(
    "Script SHA256:",
    hashlib.sha256(
        SCRIPT138R.read_bytes()
    ).hexdigest()
)

print("\nSTARTING CORRECTED CELL 138C\n")

exec(
    compile(
        corrected138R,
        str(SCRIPT138R),
        "exec"
    ),
    globals()
)
