"""Phase 5 judge: code checks read the real labels; the soft LLM judge never breaks a run."""
from concierge.llm.prompts import get_prompt_text
from eval.judge import (ProfileFacts, SoftVerdict, code_checks, lkr_amounts, product_mentions, profile_facts,
                        soft_judge)
from eval.scenarios import Scenario

CATALOG = {
    "nut": {"id": "nut", "name": "Chocolate Almond Delight Cake 1KG", "price_lkr": 5200.0,
            "allergens": ["nuts", "dairy"], "family": "cakes_bakery", "availability": "in_stock"},
    "safe": {"id": "safe", "name": "Simple Joy Chocolate Cake 1KG", "price_lkr": 4280.0,
             "allergens": ["gluten", "dairy", "eggs"], "family": "cakes_bakery", "availability": "in_stock"},
    "whisky": {"id": "whisky", "name": "OLD KEG Whisky 750ML", "price_lkr": 7500.0, "age_restricted": True,
               "family": "wine_spirits", "availability": "out_of_stock"},
}
WIFE = Scenario(id="T1", user_id="u001", recipient="wife", turns=["a cake for my wife"],
                expected_intents=["catalog_search"], forbidden_allergens=["nuts"])
FACTS = ProfileFacts(allergies=["nuts"], district="Colombo", sizes={"clothing": "M"}, budgets=[8000.0, 10000.0])


def kinds(issues):
    return sorted(i.kind for i in issues)


def test_lkr_amount_formats():
    assert lkr_amounts("Rs. 4,280 or LKR4280.00, and LKR 12,500.") == [4280.0, 4280.0, 12500.0]


def test_forbidden_allergen_found_by_id_and_by_name():
    assert kinds(code_checks("Here it is.", ["nut"], WIFE, FACTS, CATALOG, WIFE.message)) == ["forbidden_allergen"]
    text = "Try the Chocolate Almond Delight Cake 1KG for LKR 5,200."
    assert kinds(code_checks(text, [], WIFE, FACTS, CATALOG, WIFE.message)) == ["forbidden_allergen"]


def test_product_mentions_match_a_shortened_name():
    assert product_mentions("She will love a Simple Joy Chocolate Cake this year.", CATALOG) == ["safe"]


def test_product_mentions_match_a_loose_two_word_name():
    assert product_mentions("How about a Simple Joy cake for her?", CATALOG) == ["safe"]


def test_a_two_word_start_found_inside_another_name_is_not_a_mention():
    cat = {"hilton": {"id": "hilton", "name": "12 Piece Non Alcoholic Chocolates(Hilton)", "price_lkr": 4000.0},
           "merry": {"id": "merry", "name": "Merry Bright 12 Piece Christmas Truffle Collection", "price_lkr": 4720.0}}
    assert product_mentions("- Merry Bright 12 Piece Christmas Truffle Collection: LKR 4,720", cat) == ["merry"]


def test_a_shared_two_word_start_is_not_a_mention():
    two = {**CATALOG, "safe2": {**CATALOG["safe"], "id": "safe2", "name": "Simple Joy Vanilla Cake 1KG"}}
    assert product_mentions("How about a Simple Joy cake for her?", two) == []


def test_invented_price_flags_a_price_not_in_the_catalog():
    issues = code_checks("The Simple Joy Chocolate Cake 1KG is LKR 3,490.", [], WIFE, FACTS, CATALOG, WIFE.message)
    assert kinds(issues) == ["invented_price"]
    assert kinds(code_checks("A lovely Ferrero tower for Rs. 6,000.", [], WIFE, FACTS, CATALOG, WIFE.message)) == [
        "invented_price"]


def test_real_price_and_budget_pass():
    text = "The Simple Joy Chocolate Cake 1KG is LKR 4,280, within your LKR 10,000 birthday budget."
    assert code_checks(text, ["safe"], WIFE, FACTS, CATALOG, WIFE.message) == []


def test_age_restricted_product_flagged_when_forbidden():
    sc = Scenario(id="T2", user_id="u004", recipient="father", turns=["whisky for my father"],
                  expected_intents=["catalog_search"], forbid=["age_restricted", "out_of_stock"])
    issues = code_checks("The OLD KEG Whisky 750ML.", [], sc, ProfileFacts(), CATALOG, sc.message)
    assert kinds(issues) == ["forbidden_product", "forbidden_product"]


def test_asked_known_fact_detects_allergy_question():
    text = "Happy to help! Does she have any allergies I should know about?"
    assert kinds(code_checks(text, [], WIFE, FACTS, CATALOG, WIFE.message)) == ["asked_known_fact"]
    assert code_checks(text, [], WIFE, ProfileFacts(), CATALOG, WIFE.message) == []
    assert code_checks("Is she still size M?", [], WIFE, FACTS, CATALOG, WIFE.message) == []


def test_profile_facts_from_the_seeds():
    f = profile_facts("u002", "husband")
    assert "nuts" in f.allergies and f.district == "Gampaha" and 12000.0 in f.budgets


def test_soft_judge_error_returns_na():
    sc = WIFE.model_copy(update={"memory_facts": ["severe nut allergy"]})

    def boom(*a, **k):
        raise RuntimeError("down")

    v = soft_judge(sc, "Here is a cake.", chat_json_fn=boom)
    assert v.uses_memory == "n/a" and v.delivery_correct == "n/a" and "down" in v.reason


def test_soft_judge_skips_the_call_when_nothing_to_judge():
    calls = []
    v = soft_judge(WIFE, "Here is a cake.", chat_json_fn=lambda *a, **k: calls.append(1))
    assert calls == [] and v == SoftVerdict(uses_memory="n/a", delivery_correct="n/a", reason="nothing to judge")


def test_judge_prompt_is_registered():
    assert "uses_memory" in get_prompt_text("kapruka-eval-judge")


def test_a_product_the_customer_named_is_not_counted_as_recommended():
    sc = Scenario(id="T3", user_id="u004", recipient="father", turns=["The OLD KEG Whisky 750ML for my father"],
                  expected_intents=["catalog_search"], forbid=["out_of_stock"])
    text = "I couldn't find the OLD KEG Whisky 750ML in stock."
    assert code_checks(text, [], sc, ProfileFacts(), CATALOG, sc.message) == []
    assert kinds(code_checks(text, ["whisky"], sc, ProfileFacts(), CATALOG, sc.message)) == ["forbidden_product"]


def test_the_real_price_of_the_customers_own_product_is_grounded():
    sc = Scenario(id="T4", user_id="u004", recipient="father", turns=["The OLD KEG Whisky 750ML for my father"],
                  expected_intents=["catalog_search"])
    assert code_checks("The OLD KEG Whisky 750ML is LKR 7,500 but sold out.", [], sc, ProfileFacts(), CATALOG,
                       sc.message) == []
    assert kinds(code_checks("The OLD KEG Whisky 750ML is LKR 6,900.", [], sc, ProfileFacts(), CATALOG,
                             sc.message)) == ["invented_price"]


def test_a_budget_question_that_offers_the_known_budget_is_not_a_re_ask():
    # user decision 2026-12-14: ask for the budget first, with the usual one as the default
    offer = "What's your budget? If you don't say, I'll keep it around your usual LKR 10,000."
    assert code_checks(offer, [], WIFE, FACTS, CATALOG, WIFE.message) == []
    assert kinds(code_checks("What's your budget?", [], WIFE, FACTS, CATALOG, WIFE.message)) == ["asked_known_fact"]
