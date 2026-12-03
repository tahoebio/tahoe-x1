from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import pytest
from omegaconf import OmegaConf

from scripts.data_prep.make_hf_dataset import dataset_generator
from tahoe_x1.tokenizer import GeneVocab


@pytest.mark.parametrize(
    "index_name, metadata_column, reserved",
    [
        ("id", "batch", "id"),
        ("barcode", "genes", "genes"),
        ("barcode", "expressions", "expressions"),
    ],
)
def test_obs_metadata_cannot_overwrite_export_fields(
    tmp_path: Path,
    index_name: str,
    metadata_column: str,
    reserved: str,
) -> None:
    obs = pd.DataFrame(
        {metadata_column: ["A", "B"]},
        index=pd.Index(["cell-a", "cell-b"], name=index_name),
    )
    var = pd.DataFrame({"feature_id": ["gene-a"]}, index=["gene-a"])
    path = tmp_path / "cells.h5ad"
    counts = np.array([[2.0], [5.0]], dtype=np.float32)
    ad.AnnData(counts, obs=obs, var=var).write_h5ad(path)
    cfg = OmegaConf.create(
        {
            "gene_col": "feature_id",
            "add_cls_token": False,
            "obs_metadata_columns": [metadata_column],
        },
    )

    rows = dataset_generator([str(path)], cfg, GeneVocab({"gene-a": 4}))
    with pytest.raises(
        ValueError,
        match=f"Observation metadata uses reserved export columns: {reserved}",
    ):
        next(rows)
