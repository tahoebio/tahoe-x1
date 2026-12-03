# Copyright (C) Tahoe Therapeutics 2025-2026. All rights reserved.
import pytest

from tahoe_x1.data import DataCollator, collator
from tahoe_x1.tokenizer import GeneVocab


@pytest.mark.parametrize("max_length", [4, 8])
def test_chemistry_token_fits_with_genes(tmp_path, monkeypatch, max_length):
    drug_ids = tmp_path / "drug_ids.json"
    drug_ids.write_text('{"<pad>": 0, "drug": 1}')
    monkeypatch.setattr(collator, "download_file_from_s3_url", lambda **kwargs: None)
    vocab = GeneVocab({"<pad>": 0, "<cls>": 1, "<drug>": 2, "A": 3, "B": 4, "C": 5})
    collate = DataCollator(
        vocab,
        use_chem_token=True,
        drug_to_id_path={"local": str(drug_ids), "remote": "unused"},
        keep_first_n_tokens=2,
        pad_token_id=0,
        pad_value=-2,
        max_length=max_length,
        sampling=False,
        do_binning=False,
        do_mlm=False,
    )
    batch = collate(
        [
            {
                "genes": [1, 3, 4, 5],
                "expressions": [-2.0, 3.0, 4.0, 5.0],
                "drug": "drug",
            },
            {"genes": [1, 5], "expressions": [-2.0, 6.0]},
        ],
    )
    assert batch["gene"].tolist() == [
        [1, 2, 3, 4, 5][:max_length],
        [1, 2, 5] + [0] * (min(max_length, 5) - 3),
    ]
    assert batch["expr_raw"].tolist() == [
        [-2.0, -2.0, 3.0, 4.0, 5.0][:max_length],
        [-2.0, -2.0, 6.0] + [-2.0] * (min(max_length, 5) - 3),
    ]
    assert batch["drug_ids"].tolist() == [1, 0]
