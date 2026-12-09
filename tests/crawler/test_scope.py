import pytest
import yaml

from concierge.config import PROJECT_ROOT
from concierge.crawler.scope import load_scope, normalize_l1

SCOPE_YAML = PROJECT_ROOT / "config" / "crawl_scope.yaml"


def test_scope_loads_user_choice():
    s = load_scope()
    assert s.leaf_cap == 40 and s.max_products_per_l1 == 150 and s.max_products_total == 2000
    assert len(s.include_l1) == 20 and "home_lifestyle" in s.include_l1
    assert "liquor" in s.include_l1  # user decision 2026-12-09: only the products shown without the age pop-up
    assert "food" not in s.include_l1  # user decision 2026-12-08
    assert s.user_agent == "Mozilla/5.0 (compatible; KaprukaGiftConciergeStudentBot/0.1)"
    assert s.base_url == "https://www.kapruka.com"
    assert not set(s.include_l1) & set(s.skip_l1)
    assert s.vision.enabled is True and s.vision.read_extra_images is False
    assert s.vision.retry.attempts == 3 and s.vision.retry.sampling()["frequency_penalty"] == 1.5


def test_scope_rejects_overlap(tmp_path):
    data = yaml.safe_load(SCOPE_YAML.read_text(encoding="utf-8"))
    data["skip_l1"] = data["skip_l1"] + ["cakes"]
    bad = tmp_path / "scope.yaml"
    bad.write_text(yaml.safe_dump(data), encoding="utf-8")
    with pytest.raises(ValueError, match="cakes"):
        load_scope(bad)


def test_scope_rejects_feed_pattern_for_missing_l1(tmp_path):
    data = yaml.safe_load(SCOPE_YAML.read_text(encoding="utf-8"))
    data["include_l1"] = ["cakes"]
    data["feed_l1_patterns"] = {"liquor": "liqu"}
    bad = tmp_path / "scope.yaml"
    bad.write_text(yaml.safe_dump(data), encoding="utf-8")
    with pytest.raises(ValueError, match="liquor"):
        load_scope(bad)


def test_scope_normalizes_l1_names(tmp_path):
    data = yaml.safe_load(SCOPE_YAML.read_text(encoding="utf-8"))
    data["include_l1"] = ["Home Lifestyle", "cakes"]
    data["feed_l1_patterns"] = {}
    data["link_l1_patterns"] = {}
    p = tmp_path / "scope.yaml"
    p.write_text(yaml.safe_dump(data), encoding="utf-8")
    assert load_scope(p).include_l1 == ["home_lifestyle", "cakes"]


def test_normalize_l1():
    assert normalize_l1("home lifestyle") == normalize_l1("home%20lifestyle") == "home_lifestyle"
    assert normalize_l1("Personalized Gifts") == "personalized_gifts"
    assert normalize_l1(" cakes ") == "cakes"
