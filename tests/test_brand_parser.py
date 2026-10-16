"""Tests for product-name parsing into stem / variant / strength / form."""
import pytest

from dawasafe.data.brand_parser import parse_name


@pytest.mark.parametrize("name, stem, variant, strength, form", [
    ("Augmentin 625 Duo Tablet", "augmentin", "duo", "625", "tablet"),
    ("Ciplar Plus 10 Tablet SR", "ciplar", "plus sr", "10", "tablet"),
    ("Pan-D Capsule", "pan", "d", "", "capsule"),
    ("Bro-Zedex SF Syrup", "brozedex", "sf", "", "syrup"),
    ("Brozedex Sugar Free Syrup", "brozedex", "sf", "", "syrup"),
    ("Human Insulatard 40IU/ml Suspension for Injection", "humaninsulatard", "", "40iu/ml",
     "suspension for injection"),
    ("R Col 500mg Tablet", "rcol", "", "500mg", "tablet"),
    ("Teldil R 40 mg/2.5 mg Tablet", "teldil", "r", "40mg/2.5mg", "tablet"),
    ("Ac2 100mg/500mg Tablet", "ac2", "", "100mg/500mg", "tablet"),
    ("AB-Flo-N Tablet", "abflo", "n", "", "tablet"),
    ("Olvance-AM 20 Tablet", "olvance", "am", "20", "tablet"),
    ("Joecold D Plus Oral Suspension", "joecold", "d plus", "", "oral suspension"),
    ("Gluconorm G1 D Tablet SR", "gluconorm", "g1 d sr", "", "tablet"),
    ("Ofloren 0.3% Eye Drop", "ofloren", "", "0.3%", "eye drop"),
    ("And 25mg Injection", "and", "", "25mg", "injection"),
    ("Medzole-DSR Capsule", "medzole", "dsr", "", "capsule"),
    ("Oflox Eye/Ear Drop", "oflox", "", "", "eye ear drop"),
    # stem audit fixes: unit words only after a number; '3d' is not a strength
    ("Esosam L 75mg/40mg Capsule", "esosam", "l", "75mg/40mg", "capsule"),
    ("Cob-L 2500 Injection", "cob", "l", "2500", "injection"),
    ("Met XL 3D 25/12.5", "met", "xl 3d", "25/12.5", ""),
    ("Aceclan 200SR Tablet", "aceclan", "sr", "200", "tablet"),
    ("Airise 60K Capsule", "airise", "", "60k", "capsule"),
    ("Argipress 20 Units Injection", "argipress", "", "20units", "injection"),
    ("Aciset 7D Tablet", "aciset", "7d", "", "tablet"),
    ("Aciset-7D Tablet", "aciset", "7d", "", "tablet"),
    ("Telgo-80H Tablet", "telgo", "h", "80", "tablet"),
    ("Airz Smartules (each)", "airzsmartules", "", "", "each"),
    ("Teldil R 40 mg/2.5 mg Tablet", "teldil", "r", "40mg/2.5mg", "tablet"),
    ("Clotrimazole 1% w/v Lotion", "clotrimazole", "", "1%w/v", "lotion"),
    ("Ac2 100mg/500mg Tablet", "ac2", "", "100mg/500mg", "tablet"),
])
def test_parse_name(name, stem, variant, strength, form):
    r = parse_name(name)
    assert (r["stem"], r["variant"], r["strength"], r["form"]) == (stem, variant, strength, form)


def test_extension_shares_stem():
    assert parse_name("Pan 40 Tablet")["stem"] == parse_name("Pan-D Capsule")["stem"]
    assert parse_name("Pan 40 Tablet")["variant"] != parse_name("Pan-D Capsule")["variant"]
