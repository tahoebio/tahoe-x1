# Copyright (C) Tahoe Therapeutics 2025-2026. All rights reserved.
from unittest.mock import patch

import torch

from tahoe_x1.model.blocks import TXBlock, TXEncoder


@torch.no_grad()
def test_batched_attention_matches_per_cell_attention() -> None:
    encoder = TXEncoder(TXBlock(d_model=16, n_heads=4, expansion_ratio=2), 1).eval()
    embeddings = torch.randn(3, 4, 16, generator=torch.Generator().manual_seed(0))
    gen_mask = torch.tensor(
        [
            [False, False, True, True],
            [False, True, False, True],
            [False, True, True, False],
        ],
    )
    key_padding_mask = torch.tensor(
        [
            [True, True, True, False],
            [True, True, False, False],
            [True, True, True, True],
        ],
    )

    # FlashAttention is optional for the torch backend.
    with patch("tahoe_x1.model.blocks.gen_flash_attn_padding_info", return_value={}):
        actual = encoder(embeddings, key_padding_mask, gen_mask)
        expected = torch.cat(
            [
                encoder(cell, padding, generative)
                for cell, padding, generative in zip(
                    embeddings.split(1),
                    key_padding_mask.split(1),
                    gen_mask.split(1),
                    strict=True,
                )
            ],
        )

    torch.testing.assert_close(actual, expected)
