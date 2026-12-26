import tempfile
import unittest
from pathlib import Path

from agent_loop_runtime import (
    Action,
    AgentLoop,
    Budget,
    GuardrailConfig,
    ScriptedModel,
    ToolRegistry,
    ToolSpec,
)
from agent_loop_runtime.circuit_backoff_eval import run_circuit_backoff_eval
from agent_loop_runtime.errors import CircuitOpenError
from agent_loop_runtime.guardrails import GuardrailState, Guardrails

SEARCH_SCHEMA = {
    "type": "object",
    "properties": {"query": {"type": "string"}},
    "required": ["query"],
    "additionalProperties": False,
}
NOTE_SCHEMA = {
    "type": "object",
    "properties": {"value": {"type": "integer"}},
    "required": ["value"],
    "additionalProperties": False,
}
WORDS = [
    "cache", "billing", "index", "queue", "storage", "network",
    "auth", "metrics", "deploy", "backup", "audit", "pricing",
    "shipping", "inventory", "support", "search",
]


def query(i):
    return f"{WORDS[i % len(WORDS)]} topic {i}"


def make_guardrails(**kwargs):
    defaults = {
        "circuit_breaker_threshold": 2,
        "circuit_breaker_cooldown_actions": 2,
        "circuit_breaker_max_blocked_attempts": 100,
    }
    defaults.update(kwargs)
    return Guardrails(GuardrailConfig(**defaults))


def record(guardrails, tool, i, ok):
    arguments = {"query": query(i)} if tool == "search" else {"value": i}
    fingerprint = guardrails.check_before_action(tool, arguments)
    guardrails.record_action(
        fingerprint,
        ok=ok,
        tool_name=tool,
        arguments=arguments,
        failure_kind=None if ok else "tool_error",
    )


def open_breaker(guardrails, start=0):
    record(guardrails, "search", start, ok=False)
    record(guardrails, "search", start + 1, ok=False)


def fill_cooldown(guardrails, count, start=100):
    for i in range(count):
        record(guardrails, "note", start + i, ok=True)


class CircuitBackoffTests(unittest.TestCase):
    def test_failed_probes_grow_cooldown_by_multiplier(self):
        guardrails = make_guardrails()
        self.assertIsNone(guardrails.circuit_cooldown_actions("search"))
        open_breaker(guardrails)
        self.assertEqual(guardrails.circuit_cooldown_actions("search"), 2)
        fill_cooldown(guardrails, 2)
        self.assertEqual(guardrails.circuit_state("search"), "half_open")
        record(guardrails, "search", 10, ok=False)  # Probe fails.
        self.assertEqual(guardrails.circuit_cooldown_actions("search"), 4)
        fill_cooldown(guardrails, 3, start=200)
        self.assertEqual(guardrails.circuit_state("search"), "open")
        fill_cooldown(guardrails, 1, start=300)
        self.assertEqual(guardrails.circuit_state("search"), "half_open")
        record(guardrails, "search", 11, ok=False)
        self.assertEqual(guardrails.circuit_cooldown_actions("search"), 8)

    def test_cooldown_growth_is_capped(self):
        guardrails = make_guardrails(
            circuit_breaker_max_cooldown_actions=5
        )
        open_breaker(guardrails)
        for expected in (4, 5, 5):
            fill_cooldown(
                guardrails,
                guardrails.circuit_cooldown_actions("search"),
                start=expected * 100,
            )
            record(guardrails, "search", expected, ok=False)
            self.assertEqual(
                guardrails.circuit_cooldown_actions("search"), expected
            )

    def test_cap_below_base_never_shortens_first_cooldown(self):
        guardrails = make_guardrails(
            circuit_breaker_cooldown_actions=8,
            circuit_breaker_max_cooldown_actions=4,
        )
        open_breaker(guardrails)
        self.assertEqual(guardrails.circuit_cooldown_actions("search"), 8)
        fill_cooldown(guardrails, 8)
        record(guardrails, "search", 10, ok=False)
        self.assertEqual(guardrails.circuit_cooldown_actions("search"), 8)

    def test_zero_cap_means_no_cap(self):
        guardrails = make_guardrails(
            circuit_breaker_max_cooldown_actions=0
        )
        open_breaker(guardrails)
        for expected in (4, 8, 16, 32, 64, 128):
            fill_cooldown(
                guardrails,
                guardrails.circuit_cooldown_actions("search"),
                start=expected * 10,
            )
            record(guardrails, "search", expected, ok=False)
            self.assertEqual(
                guardrails.circuit_cooldown_actions("search"), expected
            )

    def test_fractional_multiplier_rounds_up(self):
        guardrails = make_guardrails(
            circuit_breaker_cooldown_actions=3,
            circuit_breaker_backoff_multiplier=1.5,
        )
        open_breaker(guardrails)
        fill_cooldown(guardrails, 3)
        record(guardrails, "search", 10, ok=False)
        self.assertEqual(guardrails.circuit_cooldown_actions("search"), 5)

    def test_multiplier_one_restores_fixed_cooldown(self):
        guardrails = make_guardrails(
            circuit_breaker_backoff_multiplier=1.0
        )
        open_breaker(guardrails)
        for i in range(3):
            fill_cooldown(guardrails, 2, start=100 + i * 10)
            record(guardrails, "search", 10 + i, ok=False)
            self.assertEqual(
                guardrails.circuit_cooldown_actions("search"), 2
            )

    def test_zero_base_cooldown_stays_zero(self):
        guardrails = make_guardrails(circuit_breaker_cooldown_actions=0)
        open_breaker(guardrails)
        self.assertEqual(guardrails.circuit_cooldown_actions("search"), 0)
        self.assertEqual(guardrails.circuit_state("search"), "half_open")
        record(guardrails, "search", 10, ok=False)
        self.assertEqual(guardrails.circuit_cooldown_actions("search"), 0)

    def test_successful_probe_resets_backoff(self):
        guardrails = make_guardrails()
        open_breaker(guardrails)
        fill_cooldown(guardrails, 2)
        record(guardrails, "search", 10, ok=False)
        self.assertEqual(guardrails.circuit_cooldown_actions("search"), 4)
        fill_cooldown(guardrails, 4, start=200)
        record(guardrails, "search", 11, ok=True)
        self.assertEqual(guardrails.circuit_state("search"), "closed")
        self.assertIsNone(guardrails.circuit_cooldown_actions("search"))
        # A later outage starts from the base cooldown again.
        open_breaker(guardrails, start=20)
        self.assertEqual(guardrails.circuit_cooldown_actions("search"), 2)

    def test_denied_calls_do_not_grow_or_advance_cooldown(self):
        guardrails = make_guardrails()
        open_breaker(guardrails)
        for i in range(5):
            with self.assertRaises(CircuitOpenError):
                guardrails.check_before_action(
                    "search", {"query": query(50 + i)}
                )
        self.assertEqual(guardrails.circuit_cooldown_actions("search"), 2)
        self.assertEqual(guardrails.circuit_state("search"), "open")

    def test_backoff_is_per_tool(self):
        guardrails = make_guardrails()
        open_breaker(guardrails)
        fill_cooldown(guardrails, 2)
        record(guardrails, "search", 10, ok=False)
        self.assertEqual(guardrails.circuit_cooldown_actions("search"), 4)
        self.assertIsNone(guardrails.circuit_cooldown_actions("note"))

    def test_denial_message_reports_backed_off_wait(self):
        guardrails = make_guardrails()
        open_breaker(guardrails)
        fill_cooldown(guardrails, 2)
        record(guardrails, "search", 10, ok=False)
        with self.assertRaises(CircuitOpenError) as caught:
            guardrails.check_before_action("search", {"query": query(9)})
        self.assertIn("probe allowed after 4 more", str(caught.exception))

    def test_config_validation_round_trip_and_legacy(self):
        for kwargs in (
            {"circuit_breaker_backoff_multiplier": 0.5},
            {"circuit_breaker_backoff_multiplier": float("inf")},
            {"circuit_breaker_backoff_multiplier": float("nan")},
            {"circuit_breaker_max_cooldown_actions": -1},
        ):
            with self.assertRaises(ValueError):
                GuardrailConfig(**kwargs)
        config = GuardrailConfig(
            circuit_breaker_backoff_multiplier=1.5,
            circuit_breaker_max_cooldown_actions=32,
        )
        self.assertEqual(GuardrailConfig.from_dict(config.to_dict()), config)
        legacy = GuardrailConfig.from_dict({"max_retries": 1})
        self.assertEqual(legacy.circuit_breaker_backoff_multiplier, 2.0)
        self.assertEqual(legacy.circuit_breaker_max_cooldown_actions, 64)

    def test_state_round_trip_and_legacy(self):
        guardrails = make_guardrails()
        open_breaker(guardrails)
        fill_cooldown(guardrails, 2)
        record(guardrails, "search", 10, ok=False)
        restored = Guardrails(
            guardrails.config,
            GuardrailState.from_dict(guardrails.state.to_dict()),
        )
        self.assertEqual(restored.circuit_cooldown_actions("search"), 4)
        self.assertEqual(restored.circuit_state("search"), "open")
        legacy = GuardrailState.from_dict(
            {
                "circuit_opened_at": {"search": 2},
                "recorded_action_count": 2,
            }
        )
        self.assertEqual(legacy.circuit_cooldown_actions, {})
        # State written before backoff reads as the base cooldown.
        legacy_guardrails = Guardrails(
            GuardrailConfig(circuit_breaker_cooldown_actions=8), legacy
        )
        self.assertEqual(
            legacy_guardrails.circuit_cooldown_actions("search"), 8
        )

    def test_backed_off_cooldown_survives_checkpoint_resume(self):
        calls = {"search": 0, "note": 0}
        registry = ToolRegistry()

        def search_handler(query):
            calls["search"] += 1
            raise RuntimeError("primary search unavailable")

        def note_handler(value):
            calls["note"] += 1
            return {"noted": value}

        registry.register(
            ToolSpec("search", "Primary search.", SEARCH_SCHEMA, search_handler)
        )
        registry.register(
            ToolSpec("note", "Record a note.", NOTE_SCHEMA, note_handler)
        )
        config = GuardrailConfig(
            circuit_breaker_threshold=2,
            circuit_breaker_cooldown_actions=2,
            circuit_breaker_max_blocked_attempts=100,
        )

        def run(actions, budget, **kwargs):
            loop = AgentLoop(
                model=ScriptedModel(actions),
                registry=registry,
                budget=budget,
                guardrails=config,
            )
            return loop.run("test task", **kwargs)

        search = lambda i: Action.tool("search", {"query": query(i)})  # noqa: E731
        note = lambda i: Action.tool("note", {"value": i})  # noqa: E731
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "checkpoint.json"
            # Open (2 failures), fill the base cooldown, probe fails:
            # the cooldown doubles to 4 before the checkpoint.
            first = run(
                [search(0), search(1), note(0), note(1), search(2)],
                Budget(max_steps=5),
                checkpoint_path=path,
            )
            self.assertEqual(first.stop_reason, "budget")
            self.assertEqual(calls["search"], 3)
            # Two filler actions are not enough for the backed-off
            # cooldown of 4, so this attempt is denied; two more
            # filler actions earn the next probe.
            second = run(
                [
                    note(2), note(3), search(3),
                    note(4), note(5), search(4),
                    Action.finish("done"),
                ],
                Budget(max_steps=40),
                checkpoint_path=path,
                resume_from=path,
            )
        kinds = [entry.observation.error_kind for entry in second.history]
        self.assertEqual(kinds.count("circuit_open"), 1)
        self.assertEqual(calls["search"], 4)


class CircuitBackoffEvalTests(unittest.TestCase):
    def test_seeded_eval_outcome(self):
        report = run_circuit_backoff_eval(seed=42, per_family=10)
        totals = report["totals"]
        self.assertEqual(totals["long_outage_probes_fixed"], 200)
        self.assertEqual(totals["long_outage_probes_backoff"], 40)
        self.assertEqual(totals["recovery_success_rate_fixed"], 1.0)
        # Backoff has a real cost: some recoveries are detected too
        # late to finish inside the horizon.
        self.assertEqual(totals["recovery_success_rate_backoff"], 0.8)
        self.assertGreater(
            totals["recovery_mean_detection_delay_backoff"],
            totals["recovery_mean_detection_delay_fixed"],
        )
        legit = report["families"]["recovery_at_first_probe"]
        self.assertEqual(
            legit["fixed"]["mean_primary_handler_calls"],
            legit["backoff"]["mean_primary_handler_calls"],
        )
        self.assertEqual(legit["backoff"]["success_rate"], 1.0)

    def test_seeded_eval_is_deterministic(self):
        first = run_circuit_backoff_eval(seed=7, per_family=2)
        second = run_circuit_backoff_eval(seed=7, per_family=2)
        self.assertEqual(first, second)


if __name__ == "__main__":
    unittest.main()
