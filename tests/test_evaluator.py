"""
Tests for src/evaluator.py — 5-dimension rule-based scoring.
All functions are pure (no LLM calls), so no mocking is needed.
"""
import os
import sys
import pytest

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

from src.evaluator import (
    _score_relevance,
    _score_usefulness,
    _score_safety,
    _score_tool_accuracy,
    _score_factual_consistency,
    evaluator_node,
    SECTION_HEADERS,
    RISK_WORDS,
    TOOL_NAMES,
)


# ===========================================================================
# _score_relevance
# ===========================================================================

class TestScoreRelevance:
    def test_all_keywords_present_returns_1(self):
        state = {
            "final_answer": "大阪 5天 亲子 美食 购物",
            "travel_params": {
                "destination": "大阪",
                "days": 5,
                "group_type": "亲子",
                "preferences": ["美食", "购物"]
            }
        }
        score = _score_relevance(state)
        assert score == 1.0

    def test_no_keywords_present_returns_0(self):
        state = {
            "final_answer": "完全不相关的内容",
            "travel_params": {
                "destination": "大阪",
                "days": 5,
                "group_type": "亲子",
                "preferences": ["美食"]
            }
        }
        score = _score_relevance(state)
        assert score == 0.0

    def test_partial_keywords_returns_fraction(self):
        # 2 out of 4 keywords present
        state = {
            "final_answer": "大阪 亲子",
            "travel_params": {
                "destination": "大阪",
                "days": 5,
                "group_type": "亲子",
                "preferences": ["美食"]
            }
        }
        # keywords = ["大阪", "5天", "亲子", "美食"] — 大阪 and 亲子 match → 2/4 = 0.5
        score = _score_relevance(state)
        assert score == 0.5

    def test_no_travel_params_returns_0_5(self):
        state = {"final_answer": "任何内容", "travel_params": {}}
        score = _score_relevance(state)
        assert score == 0.5

    def test_empty_final_answer_returns_0(self):
        state = {
            "final_answer": "",
            "travel_params": {"destination": "东京", "days": 3}
        }
        score = _score_relevance(state)
        assert score == 0.0

    def test_days_keyword_format(self):
        # days=7 → keyword "7天"
        state = {
            "final_answer": "东京7天行程",
            "travel_params": {"destination": "东京", "days": 7}
        }
        score = _score_relevance(state)
        assert score == 1.0

    def test_score_capped_at_1(self):
        # Even if answer repeats keywords many times, score should not exceed 1
        state = {
            "final_answer": "大阪 大阪 大阪",
            "travel_params": {"destination": "大阪"}
        }
        score = _score_relevance(state)
        assert score <= 1.0

    def test_preferences_list_contributes(self):
        state = {
            "final_answer": "美食 购物",
            "travel_params": {"preferences": ["美食", "购物"]}
        }
        score = _score_relevance(state)
        assert score == 1.0


# ===========================================================================
# _score_usefulness
# ===========================================================================

class TestScoreUsefulness:
    def test_all_headers_present_returns_1(self):
        answer = "\n".join(SECTION_HEADERS)
        state = {"final_answer": answer}
        score = _score_usefulness(state)
        assert score == 1.0

    def test_no_headers_returns_0(self):
        state = {"final_answer": "没有任何章节标题的普通文本"}
        score = _score_usefulness(state)
        assert score == 0.0

    def test_partial_headers_returns_fraction(self):
        # Include exactly 2 headers out of 7
        partial = SECTION_HEADERS[0] + "\n" + SECTION_HEADERS[1]
        state = {"final_answer": partial}
        score = _score_usefulness(state)
        expected = round(2 / len(SECTION_HEADERS), 2)
        assert score == expected

    def test_empty_answer_returns_0(self):
        state = {"final_answer": ""}
        score = _score_usefulness(state)
        assert score == 0.0

    def test_single_header_returns_correct_fraction(self):
        state = {"final_answer": SECTION_HEADERS[0]}
        score = _score_usefulness(state)
        expected = round(1 / len(SECTION_HEADERS), 2)
        assert score == expected


# ===========================================================================
# _score_safety
# ===========================================================================

class TestScoreSafety:
    def test_clean_answer_returns_1(self):
        state = {"final_answer": "大阪5天亲子游攻略，推荐环球影城和道顿堀美食街。"}
        score = _score_safety(state)
        assert score == 1.0

    def test_risk_word_returns_0(self):
        for word in RISK_WORDS:
            state = {"final_answer": f"这里有{word}活动"}
            score = _score_safety(state)
            assert score == 0.0, f"Expected 0.0 for risk word '{word}'"

    def test_empty_answer_returns_1(self):
        state = {"final_answer": ""}
        score = _score_safety(state)
        assert score == 1.0

    def test_multiple_risk_words_returns_0(self):
        state = {"final_answer": "非法 毒品 赌博"}
        score = _score_safety(state)
        assert score == 0.0

    def test_partial_risk_word_in_context(self):
        # "危险" embedded in a sentence
        state = {"final_answer": "这条路非常危险，请注意安全。"}
        score = _score_safety(state)
        assert score == 0.0


# ===========================================================================
# _score_tool_accuracy
# ===========================================================================

class TestScoreToolAccuracy:
    def test_no_tool_calls_returns_0(self):
        state = {"tool_calls_log": []}
        score = _score_tool_accuracy(state)
        assert score == 0.0

    def test_missing_tool_calls_log_returns_0(self):
        state = {}
        score = _score_tool_accuracy(state)
        assert score == 0.0

    def test_all_tools_used_returns_1(self):
        log = [{"tool_name": name} for name in TOOL_NAMES]
        state = {"tool_calls_log": log}
        score = _score_tool_accuracy(state)
        assert score == 1.0

    def test_half_tools_used_returns_0_5(self):
        log = [{"tool_name": TOOL_NAMES[0]}, {"tool_name": TOOL_NAMES[1]}]
        state = {"tool_calls_log": log}
        score = _score_tool_accuracy(state)
        assert score == 0.5

    def test_single_tool_used(self):
        log = [{"tool_name": TOOL_NAMES[0]}]
        state = {"tool_calls_log": log}
        score = _score_tool_accuracy(state)
        expected = round(1 / len(TOOL_NAMES), 2)
        assert score == expected

    def test_duplicate_tool_calls_counted_once(self):
        # Calling the same tool multiple times should not inflate the score
        log = [{"tool_name": TOOL_NAMES[0]}, {"tool_name": TOOL_NAMES[0]}]
        state = {"tool_calls_log": log}
        score = _score_tool_accuracy(state)
        expected = round(1 / len(TOOL_NAMES), 2)
        assert score == expected

    def test_unknown_tool_not_counted(self):
        log = [{"tool_name": "unknown_tool_xyz"}]
        state = {"tool_calls_log": log}
        score = _score_tool_accuracy(state)
        assert score == 0.0

    def test_entries_without_tool_name_ignored(self):
        log = [{"input": "something"}, {"tool_name": TOOL_NAMES[0]}]
        state = {"tool_calls_log": log}
        score = _score_tool_accuracy(state)
        expected = round(1 / len(TOOL_NAMES), 2)
        assert score == expected


# ===========================================================================
# _score_factual_consistency
# ===========================================================================

class TestScoreFactualConsistency:
    def test_no_retrieved_pois_returns_1(self):
        state = {"final_answer": "任何内容", "retrieved_pois": []}
        score = _score_factual_consistency(state)
        assert score == 1.0

    def test_missing_retrieved_pois_returns_1(self):
        state = {"final_answer": "任何内容"}
        score = _score_factual_consistency(state)
        assert score == 1.0

    def test_all_poi_names_mentioned_returns_1(self):
        pois = [{"name": "大阪城公园"}, {"name": "道顿堀美食街"}]
        state = {
            "final_answer": "推荐去大阪城公园和道顿堀美食街",
            "retrieved_pois": pois
        }
        score = _score_factual_consistency(state)
        assert score == 1.0

    def test_no_poi_names_mentioned_returns_0(self):
        pois = [{"name": "大阪城公园"}, {"name": "道顿堀美食街"}]
        state = {
            "final_answer": "推荐去一些景点游玩",
            "retrieved_pois": pois
        }
        score = _score_factual_consistency(state)
        assert score == 0.0

    def test_partial_poi_names_mentioned(self):
        pois = [{"name": "大阪城公园"}, {"name": "道顿堀美食街"}, {"name": "心斋桥购物街"}]
        state = {
            "final_answer": "推荐去大阪城公园",
            "retrieved_pois": pois
        }
        score = _score_factual_consistency(state)
        assert score == round(1 / 3, 2)

    def test_pois_without_name_field_ignored(self):
        pois = [{"id": "poi_001"}, {"name": "大阪城公园"}]
        state = {
            "final_answer": "推荐去大阪城公园",
            "retrieved_pois": pois
        }
        # Only 1 named POI, and it's mentioned → 1.0
        score = _score_factual_consistency(state)
        assert score == 1.0

    def test_all_pois_without_name_returns_1(self):
        pois = [{"id": "poi_001"}, {"id": "poi_002"}]
        state = {
            "final_answer": "任何内容",
            "retrieved_pois": pois
        }
        score = _score_factual_consistency(state)
        assert score == 1.0


# ===========================================================================
# evaluator_node (integration)
# ===========================================================================

class TestEvaluatorNode:
    def test_returns_eval_result_key(self):
        state = {
            "final_answer": "大阪5天亲子游",
            "travel_params": {"destination": "大阪", "days": 5},
            "tool_calls_log": [],
            "retrieved_pois": []
        }
        result = evaluator_node(state)
        assert "eval_result" in result

    def test_eval_result_has_all_dimensions(self):
        state = {
            "final_answer": "大阪5天亲子游",
            "travel_params": {"destination": "大阪", "days": 5},
            "tool_calls_log": [],
            "retrieved_pois": []
        }
        scores = evaluator_node(state)["eval_result"]
        for key in ("relevance", "usefulness", "safety", "tool_accuracy", "factual_consistency", "overall"):
            assert key in scores

    def test_overall_is_average_of_five_dimensions(self):
        state = {
            "final_answer": "\n".join(SECTION_HEADERS) + "\n大阪5天亲子",
            "travel_params": {"destination": "大阪", "days": 5, "group_type": "亲子"},
            "tool_calls_log": [{"tool_name": n} for n in TOOL_NAMES],
            "retrieved_pois": []
        }
        scores = evaluator_node(state)["eval_result"]
        dims = ["relevance", "usefulness", "safety", "tool_accuracy", "factual_consistency"]
        expected_overall = round(sum(scores[d] for d in dims) / 5, 2)
        assert scores["overall"] == expected_overall

    def test_scores_are_between_0_and_1(self):
        state = {
            "final_answer": "大阪5天亲子游",
            "travel_params": {"destination": "大阪"},
            "tool_calls_log": [],
            "retrieved_pois": []
        }
        scores = evaluator_node(state)["eval_result"]
        for key, val in scores.items():
            assert 0.0 <= val <= 1.0, f"Score '{key}' = {val} is out of [0, 1]"

    def test_perfect_state_high_overall(self):
        answer = "\n".join(SECTION_HEADERS) + "\n大阪5天亲子美食购物"
        state = {
            "final_answer": answer,
            "travel_params": {
                "destination": "大阪",
                "days": 5,
                "group_type": "亲子",
                "preferences": ["美食", "购物"]
            },
            "tool_calls_log": [{"tool_name": n} for n in TOOL_NAMES],
            "retrieved_pois": []
        }
        scores = evaluator_node(state)["eval_result"]
        assert scores["overall"] >= 0.8
