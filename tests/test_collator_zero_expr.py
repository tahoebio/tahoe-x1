# Copyright (C) Tahoe Therapeutics 2025-2026. All rights reserved.
"""Regression tests for collating cells with zero expressed genes."""

import numpy as np
from anndata import AnnData
from omegaconf import OmegaConf as om

from tahoe_x1.tokenizer import GeneVocab
from tahoe_x1.utils.util import loader_from_adata


def _make_vocab() -> GeneVocab:
    return GeneVocab.from_dict(
        {
            "<pad>": 0,
            "<cls>": 1,
            "<eoc>": 2,
            "ENSG00000000003": 3,
            "ENSG00000000005": 4,
            "ENSG00000000419": 5,
        },
    )


def test_collator_handles_zero_expressed_gene_cells_binning() -> None:
    """Cells with zero in-vocab counts collate cleanly under binning."""
    vocab = _make_vocab()
    adata = AnnData(
        X=np.array([[0.0, 0.0, 0.0], [15.0, 0.0, 40.0]], dtype=np.float32),
    )
    adata.var["id_in_vocab"] = [3, 4, 5]

    collator_cfg = om.create(
        {
            "do_padding": True,
            "pad_token_id": 0,
            "pad_value": -2,
            "do_mlm": False,
            "do_binning": True,
            "log_transform": False,
            "target_sum": 10000,
            "mlm_probability": 0.5,
            "mask_value": -1,
            "sampling": True,
            "num_bins": 51,
            "right_binning": False,
            "keep_first_n_tokens": 1,
            "use_chem_token": False,
        },
    )

    loader = loader_from_adata(
        adata=adata,
        collator_cfg=collator_cfg,
        vocab=vocab,
        batch_size=2,
        max_length=4,
        num_workers=0,
        prefetch_factor=None,
    )
    batch = next(iter(loader))

    expected_shape = (2, 3)
    assert tuple(batch["gene"].shape) == expected_shape
    assert batch["gene"][0].tolist() == [1, 0, 0]
    assert batch["expr"][0].tolist() == [-2.0, -2.0, -2.0]


def test_collator_handles_zero_expressed_gene_cells_log_transform() -> None:
    """Cells with zero in-vocab counts collate cleanly under log_transform."""
    vocab = _make_vocab()
    adata = AnnData(
        X=np.array([[0.0, 0.0, 0.0], [10.0, 20.0, 0.0]], dtype=np.float32),
    )
    adata.var["id_in_vocab"] = [3, 4, 5]

    collator_cfg = om.create(
        {
            "do_padding": True,
            "pad_token_id": 0,
            "pad_value": -2,
            "do_mlm": False,
            "do_binning": False,
            "log_transform": True,
            "target_sum": 10000,
            "mlm_probability": 0.5,
            "mask_value": -1,
            "sampling": True,
            "num_bins": 51,
            "right_binning": False,
            "keep_first_n_tokens": 1,
            "use_chem_token": False,
        },
    )

    loader = loader_from_adata(
        adata=adata,
        collator_cfg=collator_cfg,
        vocab=vocab,
        batch_size=2,
        max_length=4,
        num_workers=0,
        prefetch_factor=None,
    )
    batch = next(iter(loader))

    expected_shape = (2, 3)
    assert tuple(batch["gene"].shape) == expected_shape
    assert batch["gene"][0].tolist() == [1, 0, 0]
    assert batch["expr"][0].tolist() == [-2.0, -2.0, -2.0]
