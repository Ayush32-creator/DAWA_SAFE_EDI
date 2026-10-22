"""Tests for brand-key and ingredient normalisation."""
import pytest

from dawasafe.data.normalize import (gt_generic_qualifier, key_alnum, key_nonum,
                                     parse_gt_generic, parse_kaggle_ingredient)


@pytest.mark.parametrize("name, alnum, nonum", [
    ("Ciplar 10mg", "ciplar", "ciplar"),
    ("Ciplar 10 Tablet", "ciplar10", "ciplar"),
    ("Ac-2", "ac2", "ac"),
    ("Ac2 100mg/500mg Tablet", "ac2", "ac2"),
    ("Doxy-1 L-DR Forte Capsule", "doxy1ldrforte", "doxyldrforte"),
    ("Augmentin 625 Duo Tablet", "augmentin625duo", "augmentinduo"),
    ("Taxim-O", "taximo", "taximo"),
    ("Ecosprin AV 150mg", "ecosprinav", "ecosprinav"),
    ("Volix 0.3mg", "volix", "volix"),
    ("Medzol 1mg Injection", "medzol", "medzol"),
    ("Olvance-AM 20 Tablet", "olvanceam20", "olvanceam"),
    ("Pan-D Capsule", "pand", "pand"),
])
def test_brand_keys(name, alnum, nonum):
    assert key_alnum(name) == alnum
    assert key_nonum(name) == nonum


def test_variant_suffixes_are_kept():
    assert key_nonum("Olvance H 40 Tablet") != key_nonum("Olvance 40 Tablet")
    assert key_nonum("Ciplar Plus 10 Tablet SR") == "ciplarplussr"


def test_parse_kaggle_ingredient():
    assert parse_kaggle_ingredient("Olmesartan Medoxomil (20mg)") == "olmesartan medoxomil"
    assert parse_kaggle_ingredient("Amoxycillin  (500mg)") == "amoxicillin"


def test_parse_gt_generic():
    assert parse_gt_generic("Amlodipine+Atenolol") == ["amlodipine", "atenolol"]
    assert parse_gt_generic("(verify)") == []
    assert parse_gt_generic("Doripenem (likely)") == ["doripenem"]
    assert parse_gt_generic("Glimepiride 1mg+Metformin") == ["glimepiride", "metformin"]
    assert parse_gt_generic("Ebastine (+?)") == ["ebastine"]
    assert parse_gt_generic(float("nan")) == []


def test_gt_generic_qualifier():
    assert gt_generic_qualifier("(verify)") == "verify"
    assert gt_generic_qualifier("Solifenacin (likely)") == "likely"
    assert gt_generic_qualifier("Propranolol") == ""


def test_paracetamol_spellings_merge():
    """data_issues row 50: the A-Z spelling 'Paracetamol/Acetaminophen' is plain paracetamol."""
    assert parse_kaggle_ingredient("Paracetamol/Acetaminophen (325mg)") == "paracetamol"
    assert parse_kaggle_ingredient("Acetaminophen") == "paracetamol"


def test_slash_spellings_merge_same_drug_only():
    """data_issues row 52: one drug, two spellings; insulin types stay distinct."""
    assert parse_kaggle_ingredient("Methylcobalamin/Mecobalamin (1500mcg)") == "methylcobalamin"
    assert parse_kaggle_ingredient("Human Insulin/Soluble Insulin (30IU)") == "human insulin"
    assert parse_kaggle_ingredient("Insulin Isophane/NPH (70IU)") == "insulin isophane"
    assert parse_kaggle_ingredient("Insulin Glargine (100IU)") == "insulin glargine"
