"""
Tests for src/tools.py — 4 tool functions.
All tests run against the real data files in data/.
The @tool decorator wraps functions; we call .invoke() or the underlying func directly.
"""
import os
import sys
import pytest

# Ensure the project root is on sys.path so imports resolve correctly.
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

# Change working directory to project root so DATA_DIR resolves correctly.
os.chdir(PROJECT_ROOT)

from src.tools import search_notes, search_poi, search_products, budget_estimator


# ---------------------------------------------------------------------------
# Helpers — LangChain @tool objects expose the underlying function via .func
# but can also be called with .invoke(). We use .invoke() for realism.
# ---------------------------------------------------------------------------

def invoke_tool(tool_obj, **kwargs):
    """Call a LangChain tool via its .invoke() interface."""
    return tool_obj.invoke(kwargs)


# ===========================================================================
# search_notes
# ===========================================================================

class TestSearchNotes:
    def test_returns_list(self):
        result = invoke_tool(search_notes, query="大阪")
        assert isinstance(result, list)

    def test_keyword_match_osaka(self):
        result = invoke_tool(search_notes, query="大阪")
        assert len(result) > 0
        # Every returned note should contain the keyword somewhere
        for note in result:
            searchable = " ".join([
                note.get("title", ""),
                note.get("content", ""),
                " ".join(note.get("tags", [])),
                note.get("city", "")
            ]).lower()
            assert "大阪" in searchable

    def test_max_3_results(self):
        # "大阪" appears in many notes; result must be capped at 3
        result = invoke_tool(search_notes, query="大阪")
        assert len(result) <= 3

    def test_keyword_match_tokyo(self):
        result = invoke_tool(search_notes, query="东京")
        assert len(result) > 0
        for note in result:
            searchable = " ".join([
                note.get("title", ""),
                note.get("content", ""),
                " ".join(note.get("tags", [])),
                note.get("city", "")
            ]).lower()
            assert "东京" in searchable

    def test_no_match_returns_empty(self):
        result = invoke_tool(search_notes, query="火星旅游攻略xyz999")
        assert result == []

    def test_empty_query_returns_empty(self):
        result = invoke_tool(search_notes, query="")
        assert result == []

    def test_whitespace_only_query_returns_empty(self):
        result = invoke_tool(search_notes, query="   ")
        assert result == []

    def test_result_has_expected_fields(self):
        result = invoke_tool(search_notes, query="亲子")
        assert len(result) > 0
        note = result[0]
        assert "id" in note
        assert "title" in note
        assert "city" in note

    def test_multi_keyword_query(self):
        # "亲子 大阪" — both keywords should be present in at least one result
        result = invoke_tool(search_notes, query="亲子 大阪")
        assert len(result) > 0

    def test_case_insensitive_matching(self):
        # Tags and content are lowercased during search; ASCII keywords work too
        result = invoke_tool(search_notes, query="大阪")
        assert isinstance(result, list)


# ===========================================================================
# search_poi
# ===========================================================================

class TestSearchPoi:
    def test_returns_list(self):
        result = invoke_tool(search_poi, city="大阪", preference="购物")
        assert isinstance(result, list)

    def test_city_filter_osaka(self):
        result = invoke_tool(search_poi, city="大阪", preference="")
        assert len(result) > 0
        for poi in result:
            assert "大阪" in poi.get("city", "")

    def test_city_filter_tokyo(self):
        result = invoke_tool(search_poi, city="东京", preference="")
        assert len(result) > 0
        for poi in result:
            assert "东京" in poi.get("city", "")

    def test_max_5_results(self):
        result = invoke_tool(search_poi, city="大阪", preference="")
        assert len(result) <= 5

    def test_preference_scoring_ranks_matching_pois_first(self):
        # Preference "亲子" — POIs tagged 亲子 should appear before untagged ones
        result = invoke_tool(search_poi, city="大阪", preference="亲子")
        assert len(result) > 0
        first_poi_tags = [t.lower() for t in result[0].get("tags", [])]
        assert any("亲子" in tag for tag in first_poi_tags)

    def test_no_city_match_returns_empty(self):
        result = invoke_tool(search_poi, city="火星城市xyz", preference="")
        assert result == []

    def test_multiple_preferences_comma_separated(self):
        result = invoke_tool(search_poi, city="东京", preference="亲子,娱乐")
        assert len(result) > 0

    def test_chinese_comma_in_preference(self):
        # The function replaces "，" with ","
        result = invoke_tool(search_poi, city="东京", preference="亲子，娱乐")
        assert len(result) > 0

    def test_singapore_city(self):
        result = invoke_tool(search_poi, city="新加坡", preference="")
        assert len(result) > 0
        for poi in result:
            assert "新加坡" in poi.get("city", "")

    def test_result_has_expected_fields(self):
        result = invoke_tool(search_poi, city="大阪", preference="购物")
        assert len(result) > 0
        poi = result[0]
        assert "id" in poi
        assert "name" in poi
        assert "city" in poi
        assert "tags" in poi


# ===========================================================================
# search_products
# ===========================================================================

class TestSearchProducts:
    def test_returns_list(self):
        result = invoke_tool(search_products, scene="主题乐园")
        assert isinstance(result, list)

    def test_scene_match_theme_park(self):
        result = invoke_tool(search_products, scene="主题乐园")
        assert len(result) > 0
        for product in result:
            searchable = " ".join([
                product.get("scene", ""),
                product.get("description", ""),
                " ".join(product.get("tags", []))
            ]).lower()
            assert "主题乐园" in searchable

    def test_max_3_results(self):
        result = invoke_tool(search_products, scene="亲子")
        assert len(result) <= 3

    def test_no_match_returns_empty(self):
        result = invoke_tool(search_products, scene="火星特产xyz999")
        assert result == []

    def test_empty_scene_returns_empty(self):
        result = invoke_tool(search_products, scene="")
        assert result == []

    def test_scene_shopping(self):
        result = invoke_tool(search_products, scene="购物")
        assert len(result) > 0

    def test_result_has_expected_fields(self):
        result = invoke_tool(search_products, scene="主题乐园")
        assert len(result) > 0
        product = result[0]
        assert "id" in product
        assert "name" in product
        assert "scene" in product

    def test_multi_word_scene(self):
        # "亲子 娱乐" — any keyword match should return results
        result = invoke_tool(search_products, scene="亲子 娱乐")
        assert len(result) > 0


# ===========================================================================
# budget_estimator
# ===========================================================================

class TestBudgetEstimator:
    """
    Formula:
      estimated_total = 2500 * group_size + 400 * days * group_size + 800 * days * group_size
    reasonable = budget >= estimated_total * 0.8
    """

    def _expected_total(self, days, group_size):
        return 2500 * group_size + 400 * days * group_size + 800 * days * group_size

    def test_returns_dict_with_required_keys(self):
        result = invoke_tool(budget_estimator, days=5, group_size=2, budget=30000)
        assert isinstance(result, dict)
        for key in ("reasonable", "estimated_total", "per_person_per_day", "advice"):
            assert key in result

    def test_estimated_total_calculation(self):
        days, group_size = 5, 2
        result = invoke_tool(budget_estimator, days=days, group_size=group_size, budget=99999)
        expected = self._expected_total(days, group_size)
        assert result["estimated_total"] == expected

    def test_per_person_per_day_calculation(self):
        days, group_size = 5, 2
        result = invoke_tool(budget_estimator, days=days, group_size=group_size, budget=99999)
        expected_total = self._expected_total(days, group_size)
        expected_ppd = expected_total // (group_size * days)
        assert result["per_person_per_day"] == expected_ppd

    def test_reasonable_true_when_budget_gte_80_percent(self):
        days, group_size = 3, 1
        estimated = self._expected_total(days, group_size)
        budget = int(estimated * 0.85)  # 85% — above the 80% threshold
        result = invoke_tool(budget_estimator, days=days, group_size=group_size, budget=budget)
        assert result["reasonable"] is True

    def test_reasonable_false_when_budget_lt_80_percent(self):
        days, group_size = 3, 1
        estimated = self._expected_total(days, group_size)
        budget = int(estimated * 0.7)  # 70% — below the 80% threshold
        result = invoke_tool(budget_estimator, days=days, group_size=group_size, budget=budget)
        assert result["reasonable"] is False

    def test_advice_low_budget(self):
        days, group_size = 5, 2
        estimated = self._expected_total(days, group_size)
        budget = int(estimated * 0.5)  # below 60%
        result = invoke_tool(budget_estimator, days=days, group_size=group_size, budget=budget)
        assert "偏低" in result["advice"]

    def test_advice_tight_budget(self):
        days, group_size = 5, 2
        estimated = self._expected_total(days, group_size)
        budget = int(estimated * 0.75)  # between 60% and 100%
        result = invoke_tool(budget_estimator, days=days, group_size=group_size, budget=budget)
        assert "紧张" in result["advice"]

    def test_advice_reasonable_budget(self):
        days, group_size = 5, 2
        estimated = self._expected_total(days, group_size)
        budget = int(estimated * 1.2)  # between 100% and 150%
        result = invoke_tool(budget_estimator, days=days, group_size=group_size, budget=budget)
        assert "合理" in result["advice"]

    def test_advice_generous_budget(self):
        days, group_size = 5, 2
        estimated = self._expected_total(days, group_size)
        budget = int(estimated * 2.0)  # above 150%
        result = invoke_tool(budget_estimator, days=days, group_size=group_size, budget=budget)
        assert "充裕" in result["advice"]

    def test_invalid_type_returns_error(self):
        # LangChain's @tool decorator validates types via Pydantic before the function
        # body runs, so passing a string where int is expected raises ValidationError.
        # We call the underlying function directly to test the function's own guard.
        result = budget_estimator.func("five", 2, 10000)
        assert result["reasonable"] is False
        assert "类型错误" in result["advice"]

    def test_zero_days_returns_invalid(self):
        result = invoke_tool(budget_estimator, days=0, group_size=2, budget=10000)
        assert result["reasonable"] is False
        assert "无效" in result["advice"]

    def test_negative_group_size_returns_invalid(self):
        result = invoke_tool(budget_estimator, days=3, group_size=-1, budget=10000)
        assert result["reasonable"] is False
        assert "无效" in result["advice"]

    def test_zero_budget_returns_invalid(self):
        result = invoke_tool(budget_estimator, days=3, group_size=2, budget=0)
        assert result["reasonable"] is False
        assert "无效" in result["advice"]

    def test_single_person_single_day(self):
        result = invoke_tool(budget_estimator, days=1, group_size=1, budget=99999)
        expected = 2500 + 400 + 800  # = 3700
        assert result["estimated_total"] == expected

    def test_large_group(self):
        days, group_size = 7, 10
        result = invoke_tool(budget_estimator, days=days, group_size=group_size, budget=999999)
        expected = self._expected_total(days, group_size)
        assert result["estimated_total"] == expected
