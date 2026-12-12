import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


def write_interactions(df, path):
    with open(path, "w", encoding="utf-8") as f:
        for user, group in df.groupby("user_idx", sort=True):
            items = sorted(group["item_idx"].unique())
            line = " ".join(map(str, [user, *items]))
            f.write(line + "\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True)
    parser.add_argument(
        "--out", default="data/steam2025"
    )
    args = parser.parse_args()

    src = Path(args.data)
    dst = Path(args.out)

    cf_dir = dst / "cf_data"
    item_dir = dst / "item_info"

    cf_dir.mkdir(parents=True, exist_ok=True)
    item_dir.mkdir(parents=True, exist_ok=True)

    interactions = pd.read_parquet(
        src / "interactions.parquet"
    )
    items = pd.read_parquet(src / "items.parquet")
    val = pd.read_parquet(src / "val.parquet")
    test = pd.read_parquet(src / "test.parquet")

    items = items.sort_values("appid").reset_index(drop=True)

    assert items["appid"].is_unique
    items["item_idx"] = np.arange(len(items))

    interactions = interactions[
        interactions["appid"].isin(items["appid"])
    ].copy()

    train = interactions[
        (interactions["split"] == "train")
        & (interactions["voted_up"] == True)
    ][["user", "appid"]].drop_duplicates()

    # Preserve the complete training history.
    # User filtering will be handled in the model loader.
    users = pd.DataFrame({
        "user": sorted(train["user"].unique())
    })
    users["user_idx"] = np.arange(len(users))

    user_map = users.set_index("user")["user_idx"]
    item_map = items.set_index("appid")["item_idx"]

    def remap(df):
        df = df.copy()
        df["user_idx"] = df["user"].map(user_map)
        df["item_idx"] = df["appid"].map(item_map)

        assert df["user_idx"].notna().all()
        assert df["item_idx"].notna().all()

        df["user_idx"] = df["user_idx"].astype(int)
        df["item_idx"] = df["item_idx"].astype(int)

        return df

    train = remap(train)
    val = remap(val)
    test = remap(test)

    write_interactions(train, cf_dir / "train.txt")
    write_interactions(val, cf_dir / "valid.txt")
    write_interactions(test, cf_dir / "test.txt")

    # Save all historical interactions for evaluation masking.
    seen_val = remap(interactions[
        interactions["split"].eq("train")
        & interactions["user"].isin(val["user"])
    ])

    seen_test = remap(interactions[
        interactions["split"].isin(["train", "val"])
        & interactions["user"].isin(test["user"])
    ])

    write_interactions(seen_val, cf_dir / "seen_val.txt")
    write_interactions(seen_test, cf_dir / "seen_test.txt")

    # JSON Lines format required by AlphaFree.
    with open(
        item_dir / "item_title.json",
        "w",
        encoding="utf-8"
    ) as f:
        for row in items.itertuples():
            record = {
                "idx": int(row.item_idx),
                "title": (
                    str(row.name)
                    if pd.notna(row.name)
                    else str(row.appid)
                )
            }
            f.write(
                json.dumps(record, ensure_ascii=False) + "\n"
            )

    # Preserve original Steam IDs.
    users.to_parquet(
        dst / "user_mapping.parquet", index=False
    )
    items[["appid", "item_idx"]].to_parquet(
        dst / "item_mapping.parquet", index=False
    )

    stats = {
        "n_users": len(users),
        "n_items": len(items),
        "train_interactions": len(train),
        "val_users": val["user"].nunique(),
        "val_positives": len(val),
        "test_users": test["user"].nunique(),
        "test_positives": len(test),
    }

    (dst / "dataset_stats.json").write_text(
        json.dumps(stats, indent=2)
    )

    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()