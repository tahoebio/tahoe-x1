import pytest
from omegaconf import OmegaConf

from scripts.inference import save_embeddings


def test_save_embeddings_builds_collator(tmp_path):
    vocab_path = tmp_path / "vocab.json"
    vocab_path.write_text('{"<pad>": 0, "<cls>": 1, "ENSG00000000003": 2}')
    collator_path = tmp_path / "collator.yaml"
    collator_path.write_text(
        "pad_token_id: 0\npad_value: -2\nmlm_probability: 0.15\nmask_value: -1\nsampling: false\n",
    )
    config = OmegaConf.create(
        {
            "paths": {
                "vocab_file": str(vocab_path),
                "collator_config_path": str(collator_path),
                "model_config_path": str(tmp_path / "missing-model.yaml"),
            },
            "data": {"max_length": 16, "reserve_keys": ["BARCODE_SUB_LIB_ID"]},
        },
    )
    # A missing model config stops the test after constructing the real collator.
    with pytest.raises(FileNotFoundError, match=r"missing-model\.yaml"):
        save_embeddings.main(config)
