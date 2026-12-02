# Copyright (C) Tahoe Therapeutics 2025-2026. All rights reserved.
import pytest
from datasets import Dataset
from pyarrow import ArrowInvalid

from scripts.data_prep.generate_mds import process_data


def test_process_data_raises_when_an_arrow_shard_cannot_be_read(tmp_path):
    input_dir = tmp_path / "input.dataset"
    Dataset.from_dict({"id": [1]}).save_to_disk(input_dir)
    (input_dir / "data-00001-of-00002.arrow").write_bytes(b"invalid Arrow")

    output_dir = tmp_path / "output"
    with pytest.raises(ArrowInvalid):
        process_data(str(output_dir), str(input_dir), {"id": "int64"}, "", (), 2, None)

    assert not (output_dir / "index.json").exists()
