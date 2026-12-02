# Copyright (C) Tahoe Therapeutics 2025-2026. All rights reserved.
import json
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock

import anndata as ad
import h5py
import numpy as np
import pyarrow as pa
import pytest
from omegaconf import OmegaConf

from scripts.data_prep import update_vocabulary


@pytest.fixture
def reference_h5ad(tmp_path, monkeypatch):
    reference = tmp_path / "reference.h5ad"
    data = ad.AnnData(np.array([[2, 7], [1, 0]]))
    data.var_names = ["TSPAN6", "TNMD"]
    data.var["gene_id"] = ["ENSG00000000003", "ENSG00000000005"]
    data.write_h5ad(reference)
    read = h5py.Dataset.__getitem__

    def reject_count_read(dataset, index):
        if dataset.file.filename == str(reference) and dataset.name == "/X":
            pytest.fail("The reference count matrix should not be read")
        return read(dataset, index)

    monkeypatch.setattr(h5py.Dataset, "__getitem__", reject_count_read)
    return reference


def test_update_vocabulary_only_needs_reference_annotations(reference_h5ad, tmp_path):
    cfg = OmegaConf.create(
        {
            "vocab": {
                "reference_adata": str(reference_h5ad),
                "use_col": "gene_id",
                "output_root": str(tmp_path),
                "id_to_gene_output_file": "gene_names.json",
                "output_file": "vocab.json",
                "special_tokens": ["<pad>"],
                "add_junk_tokens": False,
            },
        },
    )
    update_vocabulary.main(cfg)

    assert json.loads((tmp_path / "gene_names.json").read_text()) == {
        "ENSG00000000003": "TSPAN6",
        "ENSG00000000005": "TNMD",
    }
    assert json.loads((tmp_path / "vocab.json").read_text()) == {
        "<pad>": 0,
        "ENSG00000000003": 1,
        "ENSG00000000005": 2,
    }


def test_download_cellxgene_only_needs_reference_annotations(
    reference_h5ad,
    tmp_path,
    monkeypatch,
):
    download_cellxgene = pytest.importorskip("scripts.data_prep.download_cellxgene")

    obs = Mock()
    obs.read.return_value.concat.return_value = pa.table(
        {
            "soma_joinid": [0],
            "is_primary_data": [True],
            "suspension_type": ["cell"],
        },
    )
    var = Mock()
    var.read.return_value.concat.return_value = pa.table(
        {
            "feature_id": ["ENSG00000000003", "ENSG00000000419"],
            "n_measured_obs": [1, 1],
            "nnz": [1, 1],
            "soma_joinid": [3, 7],
        },
    )
    human = SimpleNamespace(obs=obs, ms={"RNA": SimpleNamespace(var=var)})
    census = {"census_data": {"homo_sapiens": human}}
    monkeypatch.setattr(
        download_cellxgene.cellxgene_census,
        "open_soma",
        lambda **_: nullcontext(census),
    )
    get_anndata = Mock(return_value=ad.AnnData(np.array([[8]])))
    monkeypatch.setattr(download_cellxgene.cellxgene_census, "get_anndata", get_anndata)
    cfg = OmegaConf.create(
        {
            "vocab": {"reference_adata": str(reference_h5ad), "use_col": "gene_id"},
            "cellxgene": {
                "version": "fixture",
                "use_col": "feature_id",
                "chunk_size": 1,
                "min_count_per_gene": 1,
                "min_gene_measured_obs": 1,
                "min_gene_nnz": 1,
                "output_root": str(tmp_path),
            },
        },
    )
    download_cellxgene.main(cfg)

    assert get_anndata.call_args.kwargs["var_coords"].tolist() == [3]
    np.testing.assert_array_equal(ad.read_h5ad(tmp_path / "chunk_0.h5ad").X, [[8]])
