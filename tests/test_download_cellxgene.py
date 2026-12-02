# Copyright (C) Tahoe Therapeutics 2025-2026. All rights reserved.
from contextlib import nullcontext
from unittest.mock import Mock

import anndata as ad
import numpy as np
import pandas as pd
import pytest
from omegaconf import OmegaConf


def test_download_creates_output_directory(tmp_path, monkeypatch):
    pytest.importorskip("cellxgene_census")
    from scripts.data_prep import download_cellxgene as downloader

    reference = tmp_path / "reference.h5ad"
    data = ad.AnnData(np.array([[2], [4]]))
    data.var["gene_id"] = ["ENSG000001"]
    data.write_h5ad(reference)

    obs = Mock()
    obs.read.return_value.concat.return_value.to_pandas.return_value = pd.DataFrame(
        {
            "is_primary_data": [True, True],
            "soma_joinid": [0, 1],
            "suspension_type": ["cell", "cell"],
        },
    )
    var = Mock()
    var.read.return_value.concat.return_value.to_pandas.return_value = pd.DataFrame(
        {
            "feature_id": ["ENSG000001"],
            "n_measured_obs": [2],
            "nnz": [2],
            "soma_joinid": [0],
        },
    )
    census = {"census_data": {"homo_sapiens": Mock(obs=obs, ms={"RNA": Mock(var=var)})}}
    monkeypatch.setattr(
        downloader.cellxgene_census,
        "open_soma",
        lambda **_: nullcontext(census),
    )
    monkeypatch.setattr(
        downloader.cellxgene_census,
        "get_anndata",
        lambda *_, **__: data.copy(),
    )

    output = tmp_path / "new" / "chunks"
    cfg = OmegaConf.create(
        {
            "cellxgene": {
                "version": "fixture",
                "use_col": "feature_id",
                "chunk_size": 10,
                "min_count_per_gene": 1,
                "min_gene_measured_obs": 1,
                "min_gene_nnz": 1,
                "output_root": str(output),
            },
            "vocab": {"reference_adata": str(reference), "use_col": "gene_id"},
        },
    )

    downloader.main(cfg)

    exported = ad.read_h5ad(output / "chunk_0.h5ad")
    np.testing.assert_array_equal(exported.X, data.X)
