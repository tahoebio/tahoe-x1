# Copyright (C) Tahoe Therapeutics 2025-2026. All rights reserved.
import anndata as ad
import numpy as np
import pandas as pd
from omegaconf import OmegaConf

from scripts.data_prep.make_hf_dataset import dataset_generator
from tahoe_x1.tokenizer import GeneVocab


def test_export_missing_metadata_as_empty_strings(tmp_path):
    h5ad = tmp_path / "cells.h5ad"
    ad.AnnData(
        np.array([[3], [5], [7]]),
        obs=pd.DataFrame(
            {"drug": ["drug_a", "drug_b", "vehicle"], "note": ["", "nan", "ok"]},
            index=pd.Index(["cell_a", "cell_b", "cell_c"], name="barcode"),
        ),
        var=pd.DataFrame(index=pd.Index(["gene_a"], name="gene")),
    ).write_h5ad(h5ad)
    metadata = tmp_path / "drugs.csv"
    metadata.write_text("drug,label,rank\ndrug_a,matched,12\ndrug_b,,24\n")
    cfg = OmegaConf.create(
        {
            "gene_col": "gene",
            "add_cls_token": False,
            "obs_metadata_columns": ["note"],
            "additional_metadata_info": [
                {
                    "path": str(metadata),
                    "merge_keys": {"adata_key": "drug", "metadata_key": "drug"},
                    "columns": ["label", "rank"],
                },
            ],
        },
    )

    rows = list(dataset_generator([str(h5ad)], cfg, GeneVocab({"gene_a": 0})))

    metadata_rows = [
        (row["barcode"], row["label"], row["rank"], row["note"]) for row in rows
    ]
    assert metadata_rows == [
        ("cell_a", "matched", "12.0", ""),
        ("cell_b", "", "24.0", "nan"),
        ("cell_c", "", "", "ok"),
    ]
