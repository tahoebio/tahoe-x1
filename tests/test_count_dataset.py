# Copyright (C) Tahoe Therapeutics 2025-2026. All rights reserved.
import numpy as np
import pytest
from scipy.sparse import csr_matrix

from tahoe_x1.data import CountDataset


@pytest.mark.parametrize(("dtype", "pad_value"), [(np.uint16, -2), (np.int16, -2.5)])
def test_count_dataset_preserves_cls_expression(dtype, pad_value):
    counts = csr_matrix(np.array([[4, 0, 9], [0, 0, 0]], dtype=dtype))
    dataset = CountDataset(
        counts,
        np.array([3, 4, 5]),
        cls_token_id=1,
        pad_value=pad_value,
    )

    first, empty = dataset[0], dataset[1]

    assert first["genes"].tolist() == [1, 3, 5]
    assert first["expressions"].tolist() == [pad_value, 4.0, 9.0]
    assert empty["genes"].tolist() == [1]
    assert empty["expressions"].tolist() == [pad_value]
