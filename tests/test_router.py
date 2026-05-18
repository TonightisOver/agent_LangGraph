"""
Tests for src/router.py — route_by_intent conditional edge function.
Only route_by_intent is tested here (pure dict lookup, no LLM).
intent_router_node is NOT tested because it calls an LLM.
"""
import os
import sys
import pytest

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

from src.router import route_by_intent, UNSUPPORTED_RESPONSE


# ===========================================================================
# route_by_intent
# ===========================================================================

class TestRouteByIntent:
    def test_travel_intent_returns_travel(self):
        state = {"intent": "travel"}
        assert route_by_intent(state) == "travel"

    def test_unsupported_intent_returns_unsupported(self):
        state = {"intent": "unsupported"}
        assert route_by_intent(state) == "unsupported"

    def test_missing_intent_defaults_to_travel(self):
        # Default value in state.get("intent", "travel") is "travel"
        state = {}
        assert route_by_intent(state) == "travel"

    def test_empty_string_intent_returns_empty_string(self):
        # state.get("intent", "travel") returns "" when key exists with empty value
        state = {"intent": ""}
        assert route_by_intent(state) == ""

    def test_arbitrary_intent_value_is_returned_as_is(self):
        state = {"intent": "some_other_value"}
        assert route_by_intent(state) == "some_other_value"

    def test_state_with_extra_keys_still_works(self):
        state = {
            "intent": "travel",
            "user_input": "大阪5天亲子游",
            "final_answer": "...",
            "travel_params": {}
        }
        assert route_by_intent(state) == "travel"

    def test_unsupported_with_extra_keys(self):
        state = {
            "intent": "unsupported",
            "final_answer": UNSUPPORTED_RESPONSE
        }
        assert route_by_intent(state) == "unsupported"


# ===========================================================================
# UNSUPPORTED_RESPONSE constant
# ===========================================================================

class TestUnsupportedResponse:
    def test_unsupported_response_is_string(self):
        assert isinstance(UNSUPPORTED_RESPONSE, str)

    def test_unsupported_response_is_not_empty(self):
        assert len(UNSUPPORTED_RESPONSE) > 0

    def test_unsupported_response_mentions_travel(self):
        # The message should guide users toward travel queries
        assert "旅游" in UNSUPPORTED_RESPONSE or "旅行" in UNSUPPORTED_RESPONSE
