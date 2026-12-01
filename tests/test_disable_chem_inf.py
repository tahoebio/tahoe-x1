# Copyright (C) Tahoe Therapeutics 2025-2026. All rights reserved.
"""Regression tests for disabling chemical conditioning during inference."""

from pathlib import Path

import numpy as np
import pytest
import torch
from anndata import AnnData
from omegaconf import OmegaConf as om
from safetensors.torch import save_file

from tahoe_x1.model.model import ComposerTX
from tahoe_x1.tokenizer import GeneVocab
from tahoe_x1.utils.util import load_model, loader_from_adata


def _write_chem_checkpoint_bundle(bundle_dir: Path) -> None:
    vocab = GeneVocab.from_dict(
        {
            "<pad>": 0,
            "<cls>": 1,
            "<eoc>": 2,
            "ENSG00000000003": 3,
            "ENSG00000000005": 4,
            "ENSG00000000419": 5,
            "<drug>": 6,
        },
    )
    vocab.save_json(bundle_dir / "vocab.json")

    drug_map_path = bundle_dir / "drug_to_id.json"
    drug_map_path.write_text('{"<pad>": 0, "DMSO_TF": 1}\n', encoding="utf-8")

    model_cfg = om.create(
        {
            "name": "mosaicfm",
            "d_model": 16,
            "n_layers": 1,
            "init_device": "cpu",
            "expansion_ratio": 2,
            "standard_scale_outputs": False,
            "transformer_activation": "gelu",
            "n_heads": 2,
            "norm_scheme": "pre",
            "use_glu": False,
            "cell_emb_style": "cls",
            "attn_config": {
                "attn_impl": "torch",
                "use_attn_mask": False,
                "attn_type": "grouped_query_attention",
                "kv_nheads": 2,
                "attn_pdrop": 0.0,
            },
            "norm_config": {"norm_type": "layernorm", "eps": 1.0e-5},
            "expression_encoder": {
                "input_emb_style": "continuous",
                "dropout": 0.0,
                "max_value": 512,
                "activation": "gelu",
                "use_norm": True,
            },
            "gene_encoder": {"use_norm": True},
            "mvc": {
                "arch_style": "inner product",
                "query_activation": "sigmoid",
                "scaled_dot_product": True,
            },
            "expression_decoder": {
                "n_outputs": 1,
                "n_layers": 1,
                "activation": "gelu",
            },
            "chemical_encoder": {
                "num_drugs": 4,
                "fp_dim": 8,
                "activation": "gelu",
                "padding_idx": 0,
                "freeze": False,
            },
            "vocab_size": 7,
            "precision": "fp32",
        },
    )
    collator_cfg = om.create(
        {
            "do_padding": True,
            "pad_value": -2,
            "do_mlm": True,
            "do_binning": True,
            "mlm_probability": 0.5,
            "mask_value": -1,
            "max_length": 8,
            "sampling": True,
            "num_bins": 51,
            "right_binning": False,
            "use_chem_token": True,
            "drug_to_id_path": {
                "remote": "s3://example-bucket/drug_to_id.json",
                "local": str(drug_map_path),
            },
            "keep_first_n_tokens": 2,
            "pad_token_id": 0,
        },
    )

    model = ComposerTX(model_config=model_cfg, collator_config=collator_cfg)
    state_dict = model.state_dict()
    torch.save({"state": {"model": state_dict}}, bundle_dir / "best-model.pt")
    save_file(
        {k: v.contiguous() for k, v in state_dict.items()},
        str(bundle_dir / "model.safetensors"),
    )

    # Simulate remote inference where the training S3 drug mapping is unavailable locally.
    drug_map_path.unlink()
    om.save(model_cfg, bundle_dir / "model_config.yml")
    om.save(collator_cfg, bundle_dir / "collator_config.yml")


def test_load_model_without_chem_resets_keep_first_n_tokens(
    tmp_path: Path,
) -> None:
    """Disabling chem conditioning bins the first gene and handles 1-gene
    cells."""
    _write_chem_checkpoint_bundle(tmp_path)

    _, vocab, _, collator_cfg = load_model(
        str(tmp_path),
        device=torch.device("cpu"),
        use_chem_inf=False,
    )
    assert collator_cfg["use_chem_token"] is False
    assert collator_cfg["keep_first_n_tokens"] == 1

    adata = AnnData(
        X=np.array([[250.0, 10.0, 5.0], [120.0, 0.0, 0.0]], dtype=np.float32),
    )
    adata.var["id_in_vocab"] = [3, 4, 5]

    loader = loader_from_adata(
        adata=adata,
        collator_cfg=collator_cfg,
        vocab=vocab,
        batch_size=2,
        max_length=4,
        num_workers=0,
        prefetch_factor=None,
    )
    batch = next(iter(loader))

    pad_val = float(collator_cfg["pad_value"])
    max_bin = float(collator_cfg["num_bins"] - 1)
    assert batch["expr"][0, 0].item() == pad_val
    assert 1.0 <= batch["expr"][0, 1].item() <= max_bin
    assert 1.0 <= batch["expr"][1, 1].item() <= max_bin


def test_from_hf_without_chem_resets_keep_first_n_tokens(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """ComposerTX.from_hf without chem conditioning decrements
    keep_first_n_tokens."""
    model_dir = tmp_path / "3b-model"
    model_dir.mkdir()
    _write_chem_checkpoint_bundle(model_dir)

    monkeypatch.setattr(
        "tahoe_x1.model.model.hf_hub_download",
        lambda repo_id, filename: str(tmp_path / filename),
    )

    _, _, _, collator_cfg = ComposerTX.from_hf(
        "tahoebio/Tahoe-x1",
        "3b",
        use_chem_inf=False,
    )
    assert collator_cfg["use_chem_token"] is False
    assert collator_cfg["keep_first_n_tokens"] == 1
