# Copyright (C) Tahoe Therapeutics 2025-2026. All rights reserved.
from contextlib import nullcontext

import pyarrow.parquet as pq
import torch
from omegaconf import OmegaConf

from scripts.inference import save_embeddings


def test_save_embeddings_uses_model_cell_embeddings(tmp_path, monkeypatch):
    batch = {
        "gene": torch.tensor([[1, 4, 0], [1, 7, 3]]),
        "expr": torch.tensor([[-2.0, 1.5, -2.0], [-2.0, 8.0, 3.0]]),
        "gen_mask": torch.zeros((2, 3), dtype=torch.bool),
        "drug": ["control", "treated"],
        "sample": ["s1", "s2"],
        "cell_line_id": ["cl1", "cl2"],
        "BARCODE_SUB_LIB_ID": ["bc1", "bc2"],
    }
    embeddings = torch.arange(1024, dtype=torch.float32).reshape(2, 512)

    class Model(torch.nn.Module):
        @property
        def model(self):
            return self

        def forward(self, inputs):
            for key in ("gene", "expr", "gen_mask"):
                torch.testing.assert_close(inputs[key], batch[key])
            assert not self.training
            return {"cell_emb": embeddings}

    vocab = tmp_path / "vocab.json"
    vocab.write_text('{"<pad>": 0, "<cls>": 1}')
    collator_config = tmp_path / "collator.yaml"
    collator_config.write_text(
        "pad_token_id: 0\npad_value: -2\nmlm_probability: 0.15\nmask_value: -1\nsampling: false\n",
    )
    model_config = tmp_path / "model.yaml"
    model_config.write_text("attn_config: {}\nprecision: fp32\n")
    checkpoint = tmp_path / "checkpoint.pt"
    torch.save({"state": {"model": {}}}, checkpoint)
    config = OmegaConf.load("scripts/inference/tahoe_100m.yaml")
    config.paths.vocab_file = str(vocab)
    config.paths.collator_config_path = str(collator_config)
    config.paths.model_config_path = str(model_config)
    config.paths.model_file = str(checkpoint)
    config.paths.output_dir = str(tmp_path)

    class Dataset(list):
        def with_format(self, format):
            return self

    # Supply an already-collated batch to isolate the model call.
    monkeypatch.setattr(save_embeddings, "DataCollator", lambda **_: None)
    monkeypatch.setattr(save_embeddings, "ComposerTX", lambda **_: Model())
    monkeypatch.setattr(
        save_embeddings,
        "load_dataset",
        lambda *_, **__: Dataset([0, 1]),
    )
    monkeypatch.setattr(
        save_embeddings.streaming,
        "StreamingDataLoader",
        lambda *_, **__: [batch],
    )
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch.amp, "autocast", lambda **_: nullcontext())

    save_embeddings.main(config)

    result = pq.read_table(tmp_path / "tx-70m-merged_000.parquet").to_pydict()
    assert result["BARCODE_SUB_LIB_ID"] == batch["BARCODE_SUB_LIB_ID"]
    assert result["tx-70m-merged"] == embeddings.tolist()
