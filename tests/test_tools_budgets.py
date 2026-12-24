import unittest

from agent_loop_runtime import (
    Budget,
    BudgetExceededError,
    BudgetTracker,
    FailureKind,
    ToolNotFoundError,
    ToolRegistry,
    ToolSpec,
    ToolValidationError,
)

PARAMS = {
    "type": "object",
    "properties": {
        "query": {"type": "string", "minLength": 1},
        "limit": {"type": "integer", "minimum": 1, "maximum": 10},
        "mode": {"type": "string", "enum": ["fast", "full"]},
        "tags": {"type": "array", "items": {"type": "string"}},
        "flag": {"type": "boolean"},
    },
    "required": ["query"],
    "additionalProperties": False,
}


def make_registry():
    registry = ToolRegistry()
    registry.register(
        ToolSpec("search", "Search things.", PARAMS, lambda **kw: {"echo": kw})
    )
    return registry


class ToolRegistryTests(unittest.TestCase):
    def test_valid_call(self):
        result = make_registry().call("search", {"query": "cache", "limit": 3})
        self.assertEqual(result["echo"]["query"], "cache")

    def test_missing_required(self):
        with self.assertRaises(ToolValidationError):
            make_registry().call("search", {"limit": 3})

    def test_wrong_type_and_bool_is_not_integer(self):
        with self.assertRaises(ToolValidationError):
            make_registry().call("search", {"query": "x", "limit": True})
        with self.assertRaises(ToolValidationError):
            make_registry().call("search", {"query": 5})

    def test_range_enum_and_additional_properties(self):
        registry = make_registry()
        with self.assertRaises(ToolValidationError):
            registry.call("search", {"query": "x", "limit": 99})
        with self.assertRaises(ToolValidationError):
            registry.call("search", {"query": "x", "mode": "slow"})
        with self.assertRaises(ToolValidationError):
            registry.call("search", {"query": "x", "surprise": 1})

    def test_array_items_validated(self):
        with self.assertRaises(ToolValidationError):
            make_registry().call("search", {"query": "x", "tags": ["ok", 3]})

    def test_unknown_tool(self):
        with self.assertRaises(ToolNotFoundError):
            make_registry().call("nope", {})

    def test_duplicate_registration_rejected(self):
        registry = make_registry()
        with self.assertRaises(ValueError):
            registry.register(ToolSpec("search", "Again.", PARAMS, lambda **kw: None))

    def test_unknown_schema_keyword_rejected_at_registration(self):
        bad = {"type": "object", "properties": {"x": {"type": "string", "pattern": "^a"}}}
        with self.assertRaises(ValueError):
            ToolSpec("bad", "Bad schema.", bad, lambda **kw: None)

    def test_public_schema_hides_handler(self):
        schema = make_registry().schemas()[0]
        self.assertEqual(schema["name"], "search")
        self.assertNotIn("handler", schema)

    def test_decorator_registration(self):
        registry = ToolRegistry()

        @registry.tool("ping", "Ping.", {"type": "object", "properties": {}})
        def ping():
            return "pong"

        self.assertEqual(registry.call("ping"), "pong")
        self.assertEqual(registry.names(), ["ping"])


class BudgetTests(unittest.TestCase):
    def test_step_budget(self):
        tracker = BudgetTracker(Budget(max_steps=2))
        tracker.charge_step()
        tracker.charge_step()
        with self.assertRaises(BudgetExceededError) as ctx:
            tracker.charge_step()
        self.assertEqual(ctx.exception.kind, FailureKind.BUDGET_STEPS)
        self.assertEqual(tracker.usage.steps, 2)

    def test_token_budget_leaves_usage_unchanged_on_failure(self):
        tracker = BudgetTracker(Budget(max_tokens=100))
        tracker.charge(tokens=80)
        with self.assertRaises(BudgetExceededError) as ctx:
            tracker.charge(tokens=30)
        self.assertEqual(ctx.exception.kind, FailureKind.BUDGET_TOKENS)
        self.assertEqual(tracker.usage.tokens, 80)

    def test_cost_budget(self):
        tracker = BudgetTracker(Budget(max_cost_usd=0.10))
        tracker.charge(cost_usd=0.06)
        with self.assertRaises(BudgetExceededError) as ctx:
            tracker.charge(cost_usd=0.05)
        self.assertEqual(ctx.exception.kind, FailureKind.BUDGET_COST)

    def test_time_budget(self):
        tracker = BudgetTracker(Budget(max_seconds=5.0))
        tracker.check_time(3.0)
        with self.assertRaises(BudgetExceededError) as ctx:
            tracker.check_time(5.1)
        self.assertEqual(ctx.exception.kind, FailureKind.BUDGET_TIME)

    def test_invalid_budget_rejected(self):
        with self.assertRaises(ValueError):
            Budget(max_steps=0)

    def test_remaining(self):
        tracker = BudgetTracker(Budget(max_steps=10, max_tokens=100))
        tracker.charge_step()
        tracker.charge(tokens=25)
        remaining = tracker.usage.remaining(tracker.budget)
        self.assertEqual(remaining["steps"], 9)
        self.assertEqual(remaining["tokens"], 75)


if __name__ == "__main__":
    unittest.main()
