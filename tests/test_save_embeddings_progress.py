from pathlib import Path
from unittest.mock import Mock

import pytest
from datasets import Dataset
from omegaconf import OmegaConf

from scripts.inference import save_embeddings


@pytest.mark.parametrize("streaming,expected_total", [(True, None), (False, 3)])
def test_save_embeddings_progress_total(
    tmp_path, monkeypatch, streaming, expected_total,
):
    config = OmegaConf.load(
        Path(save_embeddings.__file__).with_name("tahoe_100m.yaml"),
    )
    config.dataset.streaming = streaming
    config.paths.output_dir = str(tmp_path)
    rows = Dataset.from_dict({"genes": [[1, 2], [1, 3], [1, 4]]})
    data = rows.to_iterable_dataset() if streaming else rows
    load_dataset = Mock(return_value=data)
    progress = Mock(side_effect=RuntimeError("progress initialized"))
    collator_config = OmegaConf.create(
        {
            "pad_token_id": 0,
            "pad_value": -2,
            "mask_value": -1,
            "mlm_probability": 0.15,
            "sampling": False,
        },
    )
    model_config = OmegaConf.create({"attn_config": {}})
    monkeypatch.setattr(
        save_embeddings.om, "load", Mock(side_effect=[collator_config, model_config]),
    )
    monkeypatch.setattr(save_embeddings.GeneVocab, "from_file", Mock())
    monkeypatch.setattr(save_embeddings, "DataCollator", Mock())
    monkeypatch.setattr(save_embeddings, "ComposerTX", Mock())
    monkeypatch.setattr(
        save_embeddings.torch, "load", Mock(return_value={"state": {"model": {}}}),
    )
    monkeypatch.setattr(save_embeddings, "load_dataset", load_dataset)
    monkeypatch.setattr(save_embeddings, "tqdm", progress)
    with pytest.raises(RuntimeError, match="progress initialized"):
        save_embeddings.main(config)

    load_dataset.assert_called_once_with(
        "tahoebio/Tahoe-100M", split="train", streaming=streaming,
    )
    progress.assert_called_once_with(total=expected_total, desc="Embedding & writing")
