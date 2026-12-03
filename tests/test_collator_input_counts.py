# Copyright (C) Tahoe Therapeutics 2025-2026. All rights reserved.
import pytest
import torch

from tahoe_x1.data import DataCollator
from tahoe_x1.tokenizer import GeneVocab


@pytest.mark.parametrize("transform", ["binning", "log", "none"])
def test_reusing_a_cell_preserves_raw_expression_counts(transform):
    vocab = GeneVocab({"<pad>": 0, "<cls>": 1, "A": 3, "B": 4, "C": 5})
    collate = DataCollator(
        vocab,
        pad_token_id=0,
        pad_value=-2,
        max_length=4,
        do_mlm=False,
        do_binning=transform == "binning",
        log_transform=transform == "log",
    )
    expected_counts = torch.tensor([-2.0, 2.0, 7.0, 31.0])
    counts = expected_counts.clone()
    example = {"genes": torch.tensor([1, 3, 4, 5]), "expressions": counts}

    first = collate([example])
    second = collate([example])

    torch.testing.assert_close(first["expr_raw"][0], expected_counts)
    torch.testing.assert_close(second["expr_raw"][0], expected_counts)
    torch.testing.assert_close(counts, expected_counts)
    torch.testing.assert_close(second["expr_target"], first["expr_target"])
