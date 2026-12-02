# Copyright (C) Tahoe Therapeutics 2025-2026. All rights reserved.
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import pytest
from omegaconf import OmegaConf

from scripts.data_prep.make_hf_dataset import dataset_generator
from tahoe_x1.tokenizer import GeneVocab


@pytest.mark.parametrize("h5ad_has_plate", [True, False])
def test_tahoe_export_plate_metadata(tmp_path, h5ad_has_plate):
    h5ad = tmp_path / "cells.h5ad"
    obs = pd.DataFrame(
        {"drug": ["a", "b", "a"], "sample": ["s1", "s2", "s1"]},
        index=pd.Index(["c1", "c2", "c3"], name="BARCODE_SUB_LIB_ID"),
    )
    if h5ad_has_plate:
        obs["plate"] = ["p1", "p2", "p1"]
    ad.AnnData(
        np.array([[3.0], [5.0], [7.0]]),
        obs=obs,
        var=pd.DataFrame(index=pd.Index(["gene_a"], name="gene_id")),
    ).write_h5ad(h5ad)
    samples = tmp_path / "samples.csv"
    samples.write_text("sample,plate\ns2,p4\ns1,p3\n")

    config_path = (
        Path(__file__).resolve().parents[1] / "scripts/data_prep/tahoe_100m.yaml"
    )
    cfg = OmegaConf.load(config_path).huggingface
    cfg.obs_filter = None
    sample_source = next(
        source
        for source in cfg.additional_metadata_info
        if source.merge_keys.adata_key == "sample"
    )
    sample_source.path = str(samples)
    cfg.additional_metadata_info = [sample_source]
    vocab = GeneVocab({"<cls>": 0, "gene_a": 1})

    rows = list(dataset_generator([str(h5ad)], cfg, vocab))

    plate_1, plate_2 = ("p1", "p2") if h5ad_has_plate else ("p3", "p4")
    exported = [
        (row["BARCODE_SUB_LIB_ID"], row["plate"], row["expressions"].tolist())
        for row in rows
    ]
    assert exported == [
        ("c1", plate_1, [-2.0, 3.0]),
        ("c2", plate_2, [-2.0, 5.0]),
        ("c3", plate_1, [-2.0, 7.0]),
    ]
