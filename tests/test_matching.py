import random

import pandas as pd
import pytest

from fiscle.datagen.sku import build_sku_master, name_variant
from fiscle.matching.matchers import EmbeddingMatcher, NormalizedFuzzyMatcher
from fiscle.matching.normalize import normalize_name, parse_size
from fiscle.matching.units import (convert_qty, pieces_per_unit, rate_per_piece, same_pieces, to_pieces)
from fiscle.pipeline.baselines import build_matcher

MODEL = "sentence-transformers/all-MiniLM-L6-v2"


@pytest.fixture(scope="module")
def master(tmp_path_factory):
    return build_sku_master(tmp_path_factory.mktemp("sku") / "sku_master.csv")


@pytest.fixture(scope="module")
def embed(master):
    try:
        return EmbeddingMatcher(master, MODEL, 0.6)
    except Exception as e:                                   # no network and no cached model
        pytest.skip(f"MiniLM unavailable: {e}")


def _sku(master, canonical: str) -> str:
    return master.loc[master["canonical_name"] == canonical, "sku_id"].iloc[0]


# (written by a human the way suppliers actually write them, not produced by the generator)
VARIANTS = [
    ("Coca Cola Soft Drink 500ml", "Coca-Cola Soft Drink 500ml"),
    ("COCA-COLA SOFT DRINK 500ML", "Coca-Cola Soft Drink 500ml"),
    ("Coca-Cola Soft Drink 500 ML", "Coca-Cola Soft Drink 500ml"),
    ("Coca Cola Soft Drink 0.5 L", "Coca-Cola Soft Drink 500ml"),
    ("Bisleri Mineral Water 1 Ltr", "Bisleri Mineral Water 1L"),
    ("BISLERI MINERAL WATER 1000ML", "Bisleri Mineral Water 1L"),
    ("Parle G Glucose Biscuits 250 g", "Parle-G Glucose Biscuits 250g"),
    ("PARLE-G GLUCOSE BISCUITS 250GM", "Parle-G Glucose Biscuits 250g"),
    ("Aashirvaad Whole Wheat Atta 5 KG", "Aashirvaad Whole Wheat Atta 5kg"),
    ("Amul Butter 500 g Pkt", "Amul Butter 500g"),
    ("Amul Butter 100g", "Amul Butter 100g"),
    ("Fortune Sunflower Oil 5 Litre", "Fortune Sunflower Oil 5L"),
]


def test_parse_size_converts_to_base_units():
    assert parse_size("Coca-Cola 500 ML") == (500.0, "ml")
    assert parse_size("Bisleri 1L") == (1000.0, "ml")
    assert parse_size("Pepsi 1.25 Ltr") == (1250.0, "ml")
    assert parse_size("Parle-G 250 g") == (250.0, "g")
    assert parse_size("Atta 5KG") == (5000.0, "g")
    assert parse_size("Tata Salt") is None
    assert parse_size("Parle-G Biscuits") is None            # the 'G' in the brand is not a size


def test_normalize_name_unifies_spellings():
    target = "coca cola soft drink 500ml"
    for text in ["Coca-Cola Soft Drink 500ml", "COCA COLA SOFT DRINK 500 ML", "Coca-Cola Soft Drink 500 ml PET",
                 "coca_cola soft drink 0.5L"]:
        assert normalize_name(text) == target, text
    assert normalize_name("Bisleri Mineral Water 1 L") == normalize_name("bisleri mineral water 1000ml")


def test_unit_conversion_examples():
    assert to_pieces(20, "case", 24) == 480 and to_pieces(7, "piece", 24) == 7
    assert to_pieces(3, "case", 12) == 36                    # 1 case = 12 x 500 ml bottles
    assert to_pieces(2, "carton", 12) == 24 and to_pieces(2, "box", 12) == 24
    assert rate_per_piece(240.0, "case", 24) == pytest.approx(10.0)
    assert rate_per_piece(10.0, "piece", 24) == 10.0
    assert convert_qty(480, "piece", "case", 24) == 20 and convert_qty(2, "case", "piece", 12) == 24
    assert same_pieces(20, "case", 480, "piece", 24) and not same_pieces(20, "case", 470, "piece", 24)
    assert same_pieces(20, "case", 470, "piece", 24, tol_pieces=10)


def test_unit_conversion_rejects_impossible_requests():
    with pytest.raises(ValueError, match="cannot convert"):
        to_pieces(5, "kg", 24)
    with pytest.raises(ValueError):
        pieces_per_unit("case", 0)


def test_fuzzy_with_normalisation_and_size(master):
    m = NormalizedFuzzyMatcher(master, 75)
    for text, canonical in VARIANTS:
        assert m.match(text)[0] == _sku(master, canonical), text
    assert m.match("Coca-Cola Soft Drink 750ml")[0] is None  # no 750 ml SKU exists: size check rejects it


def test_embedding_matcher_matches_name_variants(master, embed):
    for text, canonical in VARIANTS:
        assert embed.match(text)[0] == _sku(master, canonical), text
    assert embed.match("Totally unrelated gadget")[0] is None
    assert embed.match("Coca-Cola Soft Drink 750ml")[0] is None


def test_size_check_separates_sizes_of_the_same_product(master, embed):
    assert embed.match("Amul Butter 500g")[0] != embed.match("Amul Butter 100g")[0]
    assert embed.match_many([]) == []
    assert [r[0] for r in embed.match_many(["Amul Butter 500g", "Amul Butter 100g"])] == [
        _sku(master, "Amul Butter 500g"), _sku(master, "Amul Butter 100g")]


def test_generated_variants_match_with_high_accuracy(master, embed):
    """Every spelling style the generator can produce, for every SKU: embeddings + size must be near-perfect."""
    rng = random.Random(5)
    total = wrong = 0
    for _, row in master.iterrows():
        for _ in range(12):
            total += 1
            wrong += embed.match(name_variant(row, rng))[0] != row["sku_id"]
    assert wrong / total < 0.02, f"{wrong}/{total} generated variants mismatched"


def test_system_c_is_available():
    master = pd.DataFrame({"sku_id": ["S1"], "canonical_name": ["Test Cola 500ml"]})
    try:
        assert build_matcher("C", master).match("TEST COLA 500 ML")[0] == "S1"
    except OSError as e:
        pytest.skip(f"MiniLM unavailable: {e}")
