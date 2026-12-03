# Copyright (C) Tahoe Therapeutics 2025-2026. All rights reserved.
import numpy as np
import pytest
from anndata import AnnData
from omegaconf import OmegaConf
from scipy.sparse import csc_array, csc_matrix, csr_array, csr_matrix

from tahoe_x1.tokenizer import GeneVocab
from tahoe_x1.utils import loader_from_adata


@pytest.mark.parametrize("sparse_type", [csr_array, csc_array, csr_matrix, csc_matrix])
def test_anndata_loader_preserves_counts_from_sparse_x(sparse_type):
    adata = AnnData(sparse_type(np.array([[2, 0, 5], [0, 3, 0]], dtype=np.float32)))
    vocab = GeneVocab({"<pad>": 0, "<cls>": 1, "a": 2, "b": 3, "c": 4})
    collator = OmegaConf.create(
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
        collator,
        vocab,
        gene_ids=np.array([2, 3, 4]),
        max_length=4,
        num_workers=0,
        prefetch_factor=None,
    )

    (batch,) = loader
    assert batch["gene"].tolist() == [[1, 2, 4], [1, 3, 0]]
    assert batch["expr_raw"].tolist() == [[-2, 2, 5], [-2, 3, -2]]
