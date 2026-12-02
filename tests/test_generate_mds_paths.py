# Copyright (C) Tahoe Therapeutics 2025-2026. All rights reserved.
import json

from datasets import Dataset

from scripts.data_prep.generate_mds import process_data


def test_process_data_accepts_dot_prefixed_source_path(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    dataset_dir = tmp_path / "arrow-input" / "train.dataset"
    Dataset.from_dict({"id": [11, 12, 13, 14]}).save_to_disk(
        str(dataset_dir), num_shards=2
    )
    output_dir = tmp_path / "mds"

    process_data(
        str(output_dir), "./arrow-input/train.dataset", {"id": "int64"}, "", (), 1, None
    )

    index = json.loads((output_dir / "index.json").read_text())
    assert sorted(shard["samples"] for shard in index["shards"]) == [2, 2]
