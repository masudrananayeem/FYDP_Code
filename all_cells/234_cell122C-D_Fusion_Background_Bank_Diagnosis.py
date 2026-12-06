# ============================================================
# BI-EDE | Cell 122C-D
# Fusion Background Bank Diagnosis
# Read-only | No training | No modification
# ============================================================

print("SCHEDULE COLUMNS:")
print(schedule122.columns.tolist())

print("\nVALIDATED BANK COUNTS:")
print(
    schedule122["validated_bank"]
    .value_counts(dropna=False)
)

print("\nVALIDATED PARTITION COUNTS:")
print(
    schedule122["validated_partition"]
    .value_counts(dropna=False)
)

print("\nBACKGROUND MANIFEST BANK COUNTS:")
print(
    banks122["bank"]
    .value_counts(dropna=False)
)

print("\nBANK-PARTITION CROSS TAB:")
print(pd.crosstab(
    schedule122["validated_bank"],
    schedule122["validated_partition"]
))

print("\nACTUAL BACKGROUND ASSET ASSIGNMENT:")

audit122 = schedule122.merge(
    banks122[["asset_id", "bank", "family"]],
    left_on="validated_asset_id",
    right_on="asset_id",
    how="left",
    validate="many_to_one"
)

print(
    audit122.groupby(
        ["validated_bank", "bank"],
        dropna=False
    ).size()
)

print("\nMissing background assets:",
      audit122.asset_id.isna().sum())

print("Unique background assets:",
      audit122.asset_id.nunique())

print("\nSample rows:")

print(
    audit122[[
        "file_id",
        "variant_id",
        "validated_asset_id",
        "validated_bank",
        "validated_partition",
        "bank"
    ]].head(10).to_string(index=False)
)

print("\nSTATUS: DIAGNOSIS COMPLETE")
print("NO FILES MODIFIED")
print("TEST DATA: LOCKED")
