# Copyright (C) Tahoe Therapeutics 2026. All rights reserved.
import numpy as np
from anndata import AnnData
from omegaconf import OmegaConf

from tahoe_x1.tokenizer import GeneVocab
from tahoe_x1.utils import loader_from_adata


def test_loader_from_adata_without_worker_processes():
    adata = AnnData(np.array([[2, 0], [1, 4], [0, 3]], dtype=np.float32))
    vocab = GeneVocab({"<pad>": 0, "<cls>": 1, "gene_a": 2, "gene_b": 3})
    collator_cfg = OmegaConf.create(
        {
            "pad_token_id": 0,
            "pad_value": -2,
            "mask_value": -1,
            "mlm_probability": 0.15,
            "do_binning": False,
            "sampling": False,
        },
    )

    loader = loader_from_adata(
        adata,
        collator_cfg,
        vocab,
        batch_size=2,
        gene_ids=np.array([2, 3]),
        max_length=3,
        num_workers=0,
    )

    assert loader.num_workers == 0
    assert loader.prefetch_factor is None
    batches = list(loader)
    assert [batch["gene"].tolist() for batch in batches] == [
        [[1, 2, 0], [1, 2, 3]],
        [[1, 3]],
    ]
    assert [batch["expr"].tolist() for batch in batches] == [
        [[-2, 2, -2], [-2, 1, 4]],
        [[-2, 3]],
    ]
