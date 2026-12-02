# Copyright (C) Tahoe Therapeutics 2025-2026. All rights reserved.
import anndata as ad
import numpy as np
import pandas as pd
from datasets import load_from_disk
from omegaconf import OmegaConf

from scripts.data_prep.make_hf_dataset import main
from tahoe_x1.tokenizer import GeneVocab


def test_export_one_h5ad_with_default_chunk_count(tmp_path, monkeypatch):
    monkeypatch.setattr("datasets.config.HF_DATASETS_CACHE", tmp_path / "cache")
    inputs = tmp_path / "inputs"
    inputs.mkdir()
    output = tmp_path / "output"
    ad.AnnData(
        np.array([[3], [5]]),
        obs=pd.DataFrame(index=pd.Index(["cell_a", "cell_b"], name="barcode")),
        var=pd.DataFrame(index=pd.Index(["gene_a"], name="gene")),
    ).write_h5ad(inputs / "cells.h5ad")
    GeneVocab({"gene_a": 0}).save_json(tmp_path / "vocab.json")
    cfg = OmegaConf.create(
        {
            "huggingface": {
                "adata_dir": str(inputs),
                "ignore_dir": [],
                "vocab_output_root": str(tmp_path),
                "vocab_path": "vocab.json",
                "output_root": str(output),
                "gene_col": "gene",
                "add_cls_token": False,
            },
        },
    )

    main(cfg)

    assert sorted(path.name for path in output.iterdir()) == ["chunk_0.dataset"]
    assert load_from_disk(str(output / "chunk_0.dataset"))[:] == {
        "id": [0, 1],
        "barcode": ["cell_a", "cell_b"],
        "genes": [[0], [0]],
        "expressions": [[3.0], [5.0]],
    }
