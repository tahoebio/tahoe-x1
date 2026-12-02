import anndata as ad
import numpy as np
import pandas as pd
import pytest
from omegaconf import OmegaConf
from scipy.sparse import csr_matrix

from scripts.data_prep.make_hf_dataset import dataset_generator
from tahoe_x1.tokenizer import GeneVocab


@pytest.mark.parametrize("sparse", [False, True], ids=["dense", "csr"])
def test_dataset_generator_filters_backed_cells_and_genes(tmp_path, sparse):
    counts = np.array([[3, 99, 0], [8, 99, 9], [0, 99, 5]])
    obs = pd.DataFrame(
        {"pass_filter": ["full", "partial", "full"]},
        index=pd.Index(["cell_a", "cell_b", "cell_c"], name="barcode"),
    )
    var = pd.DataFrame(index=pd.Index(["gene_a", "discard", "gene_c"], name="gene"))
    path = tmp_path / "cells.h5ad"
    matrix = csr_matrix(counts) if sparse else counts
    ad.AnnData(matrix, obs=obs, var=var).write_h5ad(path)
    cfg = OmegaConf.create(
        {
            "gene_col": "gene",
            "add_cls_token": False,
            "obs_filter": {"key": "pass_filter", "value": "full"},
        }
    )
    vocab = GeneVocab({"gene_a": 3, "gene_c": 8})

    rows = list(dataset_generator([str(path)], cfg, vocab))

    assert [
        (row["barcode"], row["genes"].tolist(), row["expressions"].tolist())
        for row in rows
    ] == [("cell_a", [3], [3.0]), ("cell_c", [8], [5.0])]
