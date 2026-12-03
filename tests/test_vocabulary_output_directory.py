# Copyright (C) Tahoe Therapeutics 2025-2026. All rights reserved.
import json
from pathlib import Path

import anndata as ad
import numpy as np
from omegaconf import OmegaConf

from scripts.data_prep import update_vocabulary


def test_update_vocabulary_creates_output_directory(tmp_path):
    reference = tmp_path / "reference.h5ad"
    adata = ad.AnnData(np.array([[2, 7]]))
    adata.var_names = ["TSPAN6", "TNMD"]
    adata.var["gene_id"] = ["ENSG00000000003", "ENSG00000000005"]
    adata.write_h5ad(reference)

    config_path = Path(update_vocabulary.__file__).with_name(
        "cellxgene_2025_01_21.yaml",
    )
    cfg = OmegaConf.load(config_path)
    output_root = tmp_path / "new" / "vocabulary"
    cfg.output_root = str(output_root)
    cfg.vocab.reference_adata = str(reference)

    update_vocabulary.main(cfg)

    assert json.loads((output_root / cfg.vocab.id_to_gene_output_file).read_text()) == {
        "ENSG00000000003": "TSPAN6",
        "ENSG00000000005": "TNMD",
    }
    vocabulary = json.loads((output_root / cfg.vocab.output_file).read_text())
    expected_tokens = {
        "<pad>": 0,
        "<cls>": 1,
        "<eoc>": 2,
        "ENSG00000000003": 3,
        "ENSG00000000005": 4,
    }
    assert {token: vocabulary[token] for token in expected_tokens} == expected_tokens
