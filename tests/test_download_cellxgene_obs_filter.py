# Copyright (C) Tahoe Therapeutics 2025-2026. All rights reserved.
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock

import anndata as ad
import numpy as np
import pyarrow as pa
import pytest
from omegaconf import OmegaConf


def test_download_filters_observations_before_materializing(tmp_path, monkeypatch):
    soma = pytest.importorskip("tiledbsoma")
    pytest.importorskip("cellxgene_census")
    from scripts.data_prep import download_cellxgene as downloader

    obs_table = pa.table(
        {
            "soma_joinid": [0, 1, 2, 3, 4],
            "is_primary_data": [True, False, True, True, True],
            "suspension_type": ["cell", "cell", "na", "nucleus", "cell"],
        },
    )
    obs_path = str(tmp_path / "obs")
    with soma.DataFrame.create(
        obs_path,
        schema=obs_table.schema,
        index_column_names=["soma_joinid"],
        domain=[(0, 4)],
    ) as obs:
        obs.write(obs_table)

    data = ad.AnnData(np.array([[2]]))
    data.var["gene_id"] = ["ENSG000001"]
    reference = tmp_path / "reference.h5ad"
    data.write_h5ad(reference)
    var = Mock()
    var.read.return_value.concat.return_value = pa.table(
        {
            "feature_id": ["ENSG000001"],
            "n_measured_obs": [5],
            "nnz": [5],
            "soma_joinid": [0],
        },
    )
    output = tmp_path / "chunks"
    output.mkdir()
    cfg = OmegaConf.create(
        {
            "cellxgene": {
                "version": "fixture",
                "use_col": "feature_id",
                "chunk_size": 2,
                "min_count_per_gene": 1,
                "min_gene_measured_obs": 1,
                "min_gene_nnz": 1,
                "output_root": str(output),
            },
            "vocab": {"reference_adata": str(reference), "use_col": "gene_id"},
        },
    )
    get_anndata = Mock(side_effect=lambda *_, **__: data.copy())
    monkeypatch.setattr(downloader.cellxgene_census, "get_anndata", get_anndata)

    read_row_counts = []
    with soma.DataFrame.open(obs_path) as obs:

        def read(**kwargs):
            result = obs.read(**kwargs).concat()
            read_row_counts.append(result.num_rows)
            return SimpleNamespace(concat=lambda: result)

        human = SimpleNamespace(
            obs=SimpleNamespace(read=read),
            ms={"RNA": SimpleNamespace(var=var)},
        )
        census = {"census_data": {"homo_sapiens": human}}
        monkeypatch.setattr(
            downloader.cellxgene_census,
            "open_soma",
            lambda **_: nullcontext(census),
        )
        downloader.main(cfg)

    assert [call.kwargs["obs_coords"] for call in get_anndata.call_args_list] == [
        [0, 3],
        [4],
    ]
    assert read_row_counts == [3]
