# Copyright (C) Tahoe Therapeutics 2025-2026. All rights reserved.
import torch

from tahoe_x1.data import DataCollator
from tahoe_x1.tokenizer import GeneVocab


def test_mask_counts_cls_and_padding_only_once():
    vocab = GeneVocab({"<pad>": 0, "<cls>": 1, "A": 3, "B": 4, "C": 5, "D": 6})
    collate = DataCollator(
        vocab,
        pad_token_id=0,
        pad_value=-2,
        max_length=5,
        do_binning=False,
        mlm_probability=0.5,
    )
    batch = collate(
        [
            {"genes": [1, 3, 4, 5, 6], "expressions": [-2.0, 3.0, 4.0, 5.0, 6.0]},
            {"genes": [1, 3, 4], "expressions": [-2.0, 3.0, 4.0]},
        ],
    )
    mask = batch["gen_mask"]
    assert mask.sum(dim=1).tolist() == [2, 1]
    assert not mask[:, 0].any()
    assert not mask[1, 3:].any()
    torch.testing.assert_close(
        batch["expr"],
        batch["expr_target"].masked_fill(mask, -1),
    )


def test_mask_uses_positions_of_valid_tokens():
    vocab = GeneVocab({"<pad>": 0, "<cls>": 1, "A": 3, "B": 4, "C": 5, "D": 6})
    collate = DataCollator(
        vocab,
        pad_token_id=0,
        pad_value=-2,
        max_length=6,
        do_binning=False,
        mlm_probability=0.75,
    )
    example = {
        "genes": [1, 0, 3, 4, 5, 6],
        "expressions": [-2.0, -2.0, 3.0, 4.0, 5.0, 6.0],
    }
    batch = collate([example])
    assert batch["gen_mask"].sum(dim=1).tolist() == [3]
    assert not batch["gen_mask"][0, :2].any()
