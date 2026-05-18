"""
Tests for src/memory.py — in-process key/value store.
The module uses a module-level dict (_store), so tests must clear it between runs.
"""
import os
import sys
import pytest

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

import src.memory as memory_module
from src.memory import load_user_memory, save_user_memory, memory_load_node, memory_save_node


@pytest.fixture(autouse=True)
def clear_store():
    """Clear the in-process store before every test to ensure isolation."""
    memory_module._store.clear()
    yield
    memory_module._store.clear()


# ===========================================================================
# load_user_memory / save_user_memory
# ===========================================================================

class TestLoadSaveUserMemory:
    def test_load_nonexistent_user_returns_empty_dict(self):
        result = load_user_memory("user_does_not_exist")
        assert result == {}

    def test_save_and_load_roundtrip(self):
        save_user_memory("user_001", {"last_destination": "大阪"})
        result = load_user_memory("user_001")
        assert result == {"last_destination": "大阪"}

    def test_save_multiple_fields(self):
        prefs = {
            "last_destination": "东京",
            "preferred_group_type": "亲子",
            "typical_budget": 30000,
            "interests": ["美食", "购物"]
        }
        save_user_memory("user_002", prefs)
        result = load_user_memory("user_002")
        assert result == prefs

    def test_save_updates_existing_keys(self):
        save_user_memory("user_003", {"last_destination": "大阪"})
        save_user_memory("user_003", {"last_destination": "东京"})
        result = load_user_memory("user_003")
        assert result["last_destination"] == "东京"

    def test_save_merges_new_keys(self):
        save_user_memory("user_004", {"last_destination": "大阪"})
        save_user_memory("user_004", {"typical_budget": 20000})
        result = load_user_memory("user_004")
        assert result["last_destination"] == "大阪"
        assert result["typical_budget"] == 20000

    def test_different_users_are_isolated(self):
        save_user_memory("user_a", {"last_destination": "大阪"})
        save_user_memory("user_b", {"last_destination": "东京"})
        assert load_user_memory("user_a")["last_destination"] == "大阪"
        assert load_user_memory("user_b")["last_destination"] == "东京"

    def test_save_empty_dict_creates_user_entry(self):
        save_user_memory("user_005", {})
        result = load_user_memory("user_005")
        assert isinstance(result, dict)

    def test_load_returns_same_reference(self):
        # memory.py returns the dict directly from _store (no copy).
        # Mutating the returned dict DOES affect the store — this is the actual behavior.
        save_user_memory("user_006", {"last_destination": "大阪"})
        result = load_user_memory("user_006")
        result["last_destination"] = "MUTATED"
        assert load_user_memory("user_006")["last_destination"] == "MUTATED"


# ===========================================================================
# memory_load_node
# ===========================================================================

class TestMemoryLoadNode:
    def test_returns_user_memory_key(self):
        state = {"user_input": "大阪5天亲子游"}
        result = memory_load_node(state)
        assert "user_memory" in result

    def test_loads_existing_memory(self):
        # user_id is first 20 chars of user_input
        user_id = "大阪5天亲子游"[:20]
        save_user_memory(user_id, {"last_destination": "大阪"})
        state = {"user_input": "大阪5天亲子游"}
        result = memory_load_node(state)
        assert result["user_memory"]["last_destination"] == "大阪"

    def test_empty_user_input_uses_default_user(self):
        save_user_memory("default_user", {"last_destination": "新加坡"})
        state = {"user_input": ""}
        result = memory_load_node(state)
        assert result["user_memory"]["last_destination"] == "新加坡"

    def test_missing_user_input_key_uses_default_user(self):
        state = {}
        result = memory_load_node(state)
        assert "user_memory" in result
        assert isinstance(result["user_memory"], dict)

    def test_new_user_returns_empty_memory(self):
        state = {"user_input": "全新用户xyz999"}
        result = memory_load_node(state)
        assert result["user_memory"] == {}


# ===========================================================================
# memory_save_node
# ===========================================================================

class TestMemorySaveNode:
    def test_saves_destination(self):
        state = {
            "user_input": "大阪5天亲子游",
            "travel_params": {"destination": "大阪"}
        }
        memory_save_node(state)
        user_id = "大阪5天亲子游"[:20]
        mem = load_user_memory(user_id)
        assert mem.get("last_destination") == "大阪"

    def test_saves_group_type(self):
        state = {
            "user_input": "test_user_group",
            "travel_params": {"group_type": "情侣"}
        }
        memory_save_node(state)
        mem = load_user_memory("test_user_group")
        assert mem.get("preferred_group_type") == "情侣"

    def test_saves_budget(self):
        state = {
            "user_input": "test_user_budget",
            "travel_params": {"budget": 25000}
        }
        memory_save_node(state)
        mem = load_user_memory("test_user_budget")
        assert mem.get("typical_budget") == 25000

    def test_saves_preferences(self):
        state = {
            "user_input": "test_user_prefs",
            "travel_params": {"preferences": ["美食", "购物"]}
        }
        memory_save_node(state)
        mem = load_user_memory("test_user_prefs")
        assert mem.get("interests") == ["美食", "购物"]

    def test_empty_travel_params_saves_nothing(self):
        state = {
            "user_input": "test_user_empty",
            "travel_params": {}
        }
        memory_save_node(state)
        mem = load_user_memory("test_user_empty")
        assert mem == {}

    def test_missing_travel_params_saves_nothing(self):
        state = {"user_input": "test_user_no_params"}
        memory_save_node(state)
        mem = load_user_memory("test_user_no_params")
        assert mem == {}

    def test_returns_empty_dict(self):
        state = {
            "user_input": "test_return_val",
            "travel_params": {"destination": "东京"}
        }
        result = memory_save_node(state)
        assert result == {}

    def test_full_travel_params_saves_all_fields(self):
        state = {
            "user_input": "test_full_params",
            "travel_params": {
                "destination": "新加坡",
                "group_type": "家庭",
                "budget": 40000,
                "preferences": ["轻松", "亲子"]
            }
        }
        memory_save_node(state)
        mem = load_user_memory("test_full_params")
        assert mem["last_destination"] == "新加坡"
        assert mem["preferred_group_type"] == "家庭"
        assert mem["typical_budget"] == 40000
        assert mem["interests"] == ["轻松", "亲子"]
