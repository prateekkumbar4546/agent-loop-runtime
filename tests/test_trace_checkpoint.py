import json
import tempfile
import unittest
from pathlib import Path

from agent_loop_runtime import AgentLoop, Budget, Checkpoint, CheckpointError, Trace
from agent_loop_runtime.examples import make_data_cleaning, make_ticket_triage
from agent_loop_runtime.trace import replay_trace


class TraceReplayTests(unittest.TestCase):
    def test_trace_round_trip_json(self):
        bundle = make_data_cleaning()
        result = AgentLoop(bundle.model, bundle.registry, Budget(max_steps=30)).run(
            bundle.task
        )
        restored = Trace.from_json(result.trace.to_json())
        self.assertEqual(restored.task, bundle.task)
        self.assertEqual(len(restored.events), len(result.trace.events))
        self.assertEqual(
            [event.phase for event in restored.events],
            [event.phase for event in result.trace.events],
        )

    def test_trace_save_and_load(self):
        bundle = make_ticket_triage()
        result = AgentLoop(bundle.model, bundle.registry, Budget(max_steps=30)).run(
            bundle.task
        )
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "trace.json"
            result.trace.save(path)
            loaded = Trace.load(path)
        self.assertEqual(loaded.to_dict(), result.trace.to_dict())

    def test_replay_matches_on_fresh_registry(self):
        bundle = make_data_cleaning()
        result = AgentLoop(bundle.model, bundle.registry, Budget(max_steps=30)).run(
            bundle.task
        )
        fresh = make_data_cleaning()
        report = replay_trace(result.trace, fresh.registry)
        self.assertTrue(report.ok)
        self.assertEqual(report.matched, 4)
        self.assertEqual(report.mismatched, 0)
        # Replay reproduced the state change on the fresh bundle.
        self.assertEqual(fresh.state["rows"], bundle.state["rows"])

    def test_replay_detects_tampered_observation(self):
        bundle = make_data_cleaning()
        result = AgentLoop(bundle.model, bundle.registry, Budget(max_steps=30)).run(
            bundle.task
        )
        data = result.trace.to_dict()
        for event in data["events"]:
            if event["phase"] == "observe":
                event["payload"]["output"] = {"tampered": True}
                break
        tampered = Trace.from_dict(data)
        report = replay_trace(tampered, make_data_cleaning().registry)
        self.assertFalse(report.ok)
        self.assertEqual(report.mismatched, 1)

    def test_replay_of_failed_observation_matches_failure_kind(self):
        from agent_loop_runtime import Action, ScriptedModel, ToolRegistry, ToolSpec

        registry = ToolRegistry()
        registry.register(
            ToolSpec(
                "always_fail",
                "Always fails.",
                {"type": "object", "properties": {}},
                lambda: (_ for _ in ()).throw(RuntimeError("boom")),
            )
        )
        model = ScriptedModel([Action.tool("always_fail"), Action.finish("done")])
        result = AgentLoop(model, registry, Budget(max_steps=10)).run("task")

        fresh = ToolRegistry()
        fresh.register(
            ToolSpec(
                "always_fail",
                "Always fails.",
                {"type": "object", "properties": {}},
                lambda: (_ for _ in ()).throw(RuntimeError("boom")),
            )
        )
        report = replay_trace(result.trace, fresh)
        self.assertTrue(report.ok)
        self.assertEqual(report.matched, 1)


class CheckpointTests(unittest.TestCase):
    def test_checkpoint_resume_completes_with_carried_usage(self):
        bundle = make_data_cleaning()
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "checkpoint.json"
            first = AgentLoop(
                bundle.model, bundle.registry, Budget(max_steps=2)
            ).run(bundle.task, checkpoint_path=path)
            self.assertEqual(first.status, "failure")
            self.assertEqual(first.stop_reason, "budget")
            self.assertTrue(path.exists())

            # Resume needs a registry whose state matches the checkpoint
            # point, so reuse the same bundle registry and a fresh model.
            resumed_bundle_model = make_data_cleaning().model
            second = AgentLoop(
                resumed_bundle_model, bundle.registry, Budget(max_steps=30)
            ).run(bundle.task, checkpoint_path=path, resume_from=path)

        self.assertEqual(second.status, "success")
        self.assertIn("validation passed", second.answer)
        # Usage carries over: 2 steps before, then dedupe was already
        # done, so normalize, validate, finish add 3 more.
        self.assertGreater(second.usage.steps, first.usage.steps)
        self.assertEqual(len(second.history), 4)
        self.assertEqual(bundle.state["rows"][0]["email"], "ada@example.com")

    def test_checkpoint_file_is_valid_json_with_version(self):
        bundle = make_ticket_triage()
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "nested" / "checkpoint.json"
            AgentLoop(bundle.model, bundle.registry, Budget(max_steps=30)).run(
                bundle.task, checkpoint_path=path
            )
            data = json.loads(path.read_text(encoding="utf-8"))
            checkpoint = Checkpoint.load(path)
        self.assertEqual(data["version"], 1)
        self.assertEqual(checkpoint.task, bundle.task)
        self.assertGreater(len(checkpoint.history), 0)

    def test_resume_with_wrong_task_rejected(self):
        bundle = make_data_cleaning()
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "checkpoint.json"
            AgentLoop(bundle.model, bundle.registry, Budget(max_steps=2)).run(
                bundle.task, checkpoint_path=path
            )
            with self.assertRaises(CheckpointError):
                AgentLoop(bundle.model, bundle.registry, Budget(max_steps=30)).run(
                    "a different task", resume_from=path
                )

    def test_corrupt_checkpoint_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "checkpoint.json"
            path.write_text("{not json", encoding="utf-8")
            with self.assertRaises(CheckpointError):
                Checkpoint.load(path)
            path.write_text(json.dumps({"version": 99}), encoding="utf-8")
            with self.assertRaises(CheckpointError):
                Checkpoint.load(path)
            with self.assertRaises(CheckpointError):
                Checkpoint.load(Path(tmp) / "missing.json")


if __name__ == "__main__":
    unittest.main()
