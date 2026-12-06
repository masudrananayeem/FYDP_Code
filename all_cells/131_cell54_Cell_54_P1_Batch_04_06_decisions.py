# Cell 54: P1 Batch 04-06 decisions

previous.update({
    # Batch 04
    "0230": ("D", "Uncertain stem boundary"),
    "0235": ("D", "Large pale residual region"),
    "0015": ("D", "Additional leaf fragment"),
    "0271": ("D", "Disconnected stem"),
    "0080": ("D", "Residual region near right stem"),
    "0082": ("D", "Pale fragments below stem"),
    "0283": ("D", "Large upper and lateral residual region"),
    "0295": ("D", "Internal white regions require inspection"),

    # Batch 05
    "0304": ("D", "Pale lower boundary"),
    "0019": ("D", "Detached possible plant tissue"),
    "0325": ("A", "Leaf and stem visibly preserved"),
    "0332": ("D", "Attached residual region below leaf"),
    "0365": ("D", "Upper stem and plant fragment"),
    "0369": ("D", "Disconnected pale stem"),
    "0382": ("D", "Detached possible stem"),
    "0384": ("B", "Background remnants beside leaf"),

    # Batch 06
    "0031": ("D", "Uncertain lower stem boundary"),
    "0411": ("B", "Detached background remnant"),
    "0412": ("D", "Internal pale spot and stem ambiguity"),
    "0103": ("D", "Pale fragments above stem"),
    "0417": ("D", "Upper boundary and detached fragments"),
    "0419": ("D", "Left stem ambiguity"),
    "0422": ("D", "Multiple leaves and residual fragments"),
    "0424": ("D", "Uncertain upper boundary")
})

assert len(previous) == 48

expected_ids = set(
    queue.loc[
        queue["review_priority"].str.startswith("P1_")
    ].sort_values("review_order").iloc[:48]["review_id"]
)

assert {
    "MASKQA_" + k for k in previous
} == expected_ids
