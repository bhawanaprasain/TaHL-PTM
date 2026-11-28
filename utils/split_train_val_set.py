from sklearn.model_selection import StratifiedGroupKFold


def stratified_group_split(
    data,
    validation_size=0.15,
    label_col="Label",
    group_col="UniProtID",
    random_state=42
):
    """
    Split data while approximately preserving label distribution
    and ensuring no overlapping groups between train and validation.
    """

    splitter = StratifiedGroupKFold(
        n_splits=round(1 / validation_size),
        shuffle=True,
        random_state=random_state
    )

    train_idx, val_idx = next(
        splitter.split(
            X=data,
            y=data[label_col],
            groups=data[group_col]
        )
    )

    train_df = data.iloc[train_idx].copy()
    val_df = data.iloc[val_idx].copy()

    # Verify no group overlap
    overlap = set(train_df[group_col]) & set(val_df[group_col])

    assert not overlap, f"Group overlap detected: {len(overlap)}"
    print("Train distribution", train_df['Label'].value_counts())
    print("Validation distribution", val_df['Label'].value_counts())

    return train_df, val_df