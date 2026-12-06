# BI-EDE | Scientific Cell 52
# Save Batch 03 and display Batches 04-06

reviews = {
    "MASKQA_0211": (
        "B", "Detached remnant above leaf"
    ),
    "MASKQA_0064": (
        "D", "Detached fragments near stem"
    ),
    "MASKQA_0214": (
        "A", "Leaf shape and pale regions preserved"
    ),
    "MASKQA_0216": (
        "A", "Leaf structure and thin stem preserved"
    ),
    "MASKQA_0220": (
        "D", "Uncertain upper stem boundary"
    ),
    "MASKQA_0222": (
        "D", "Left stem and background ambiguity"
    ),
    "MASKQA_0224": (
        "D", "Uncertain lower stem fragments"
    ),
    "MASKQA_0008": (
        "D", "Detached pale fragment near right stem"
    )
}

save_mask_reviews(
    reviews,
    priority="P1",
    batch=3
)

for batch in [4, 5, 6]:
    show_mask_batch(
        priority="P1",
        batch=batch,
        batch_size=8
    )

print("\nSTATUS: CELL 52 COMPLETE")
