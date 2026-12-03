# Copyright (C) Tahoe Therapeutics 2025-2026. All rights reserved.
from types import SimpleNamespace

import anndata as ad
import numpy as np
import pandas as pd
import pytest
import torch
from omegaconf import OmegaConf

from scripts.inference import predict_embeddings
from tahoe_x1.tokenizer import GeneVocab


@pytest.mark.parametrize(
    ("options", "obs", "expected"),
    [
        ({}, {}, ["a", "b", "c"]),
        ({"cell_type_key": None}, {}, ["a", "b", "c"]),
        ({"cell_type_key": "cell_type"}, {"cell_type": ["T", None, "B"]}, ["a", "c"]),
    ],
)
def test_optional_cell_type_filter(tmp_path, monkeypatch, options, obs, expected):
    source = tmp_path / "counts.h5ad"
    ad.AnnData(
        X=np.array([[1, 2], [3, 4], [5, 6]], dtype=np.float32),
        obs=pd.DataFrame(obs, index=["a", "b", "c"]),
        var=pd.DataFrame({"gene_id": ["ENSG1", "ENSG2"]}, index=["g1", "g2"]),
    ).write_h5ad(source)

    model = SimpleNamespace(model=SimpleNamespace(n_layers=1))
    vocab = GeneVocab({"<pad>": 0, "<cls>": 1, "ENSG1": 2, "ENSG2": 3})
    collator = OmegaConf.create(
        {
            "pad_token_id": 0,
            "pad_value": -2,
            "do_binning": False,
            "mlm_probability": 0.15,
            "mask_value": -1,
            "sampling": False,
        },
    )
    monkeypatch.setattr(
        predict_embeddings,
        "load_model",
        lambda *args, **kwargs: (model, vocab, None, collator),
    )

    class Trainer:
        def __init__(self, **kwargs):
            pass

        def predict(self, loader, return_outputs):
            return [{"cell_emb": batch["expr_raw"][:, 1:]} for batch in loader]

    monkeypatch.setattr(predict_embeddings, "Trainer", Trainer)
    config = OmegaConf.create(
        {
            "model_name": "test",
            "paths": {"model_dir": "unused", "adata_input": str(source)},
            "data": {"gene_id_key": "gene_id", **options},
            "predict": {"num_workers": 0, "prefetch_factor": None},
        },
    )

    result = predict_embeddings.predict_embeddings(config)

    assert list(result.obs_names) == expected
    counts = torch.from_numpy(np.asarray(result.X))
    torch.testing.assert_close(
        torch.from_numpy(result.obsm["test"]),
        torch.nn.functional.normalize(counts),
    )
