import unittest

from agent_loop_runtime import AgentLoop, Budget
from agent_loop_runtime.evaluation import run_eval, single_shot
from agent_loop_runtime.examples import (
    all_examples,
    classify_ticket_text,
    expected_clean_rows,
    make_data_cleaning,
    make_research,
    make_ticket_triage,
    relevant_doc_ids,
)


def run_bundle(bundle):
    return AgentLoop(bundle.model, bundle.registry, Budget(max_steps=30)).run(
        bundle.task
    )


class ExampleTests(unittest.TestCase):
    def test_all_examples_succeed(self):
        for bundle in all_examples():
            with self.subTest(family=bundle.family):
                result = run_bundle(bundle)
                self.assertEqual(result.status, "success")
                self.assertEqual(result.failures, [])

    def test_data_cleaning_matches_reference(self):
        bundle = make_data_cleaning()
        result = run_bundle(bundle)
        self.assertIn("4 rows", result.answer)
        self.assertEqual(
            bundle.state["rows"],
            expected_clean_rows(bundle.metadata["original_rows"]),
        )

    def test_data_cleaning_unparseable_age_reported_not_hidden(self):
        rows = [
            {"id": 1, "name": "Ada", "email": "ada@example.com", "age": "unknown"},
            {"id": 2, "name": "Alan", "email": "alan@example.com", "age": 41},
        ]
        bundle = make_data_cleaning(rows)
        result = run_bundle(bundle)
        self.assertIn("cleaning incomplete", result.answer)
        self.assertIn("age is not an integer", result.answer)

    def test_research_cites_fetched_document(self):
        bundle = make_research(query="cache invalidation")
        result = run_bundle(bundle)
        self.assertIn("doc-cache", result.answer)
        self.assertEqual(bundle.state["fetched"], ["doc-cache"])

    def test_research_abstains_when_nothing_relevant(self):
        bundle = make_research(query="quantum gardening tips")
        result = run_bundle(bundle)
        self.assertIn("No relevant documents", result.answer)
        self.assertEqual(bundle.state["fetched"], [])

    def test_ticket_triage_assigns_expected_teams(self):
        bundle = make_ticket_triage()
        result = run_bundle(bundle)
        self.assertIn("4/4", result.answer)
        for ticket in bundle.state["tickets"]:
            _, expected_team, _ = classify_ticket_text(
                ticket["subject"], ticket["body"]
            )
            self.assertEqual(ticket["team"], expected_team)
            self.assertIsNotNone(ticket["category"])

    def test_relevant_doc_ids_reference(self):
        bundle = make_research(query="cache invalidation")
        self.assertEqual(
            relevant_doc_ids(bundle.metadata["corpus"], "cache invalidation"),
            ["doc-cache"],
        )

    def test_examples_are_deterministic(self):
        first = run_bundle(make_ticket_triage())
        second = run_bundle(make_ticket_triage())
        self.assertEqual(first.answer, second.answer)
        self.assertEqual(first.usage.tokens, second.usage.tokens)
        self.assertEqual(first.trace.to_dict(), second.trace.to_dict())


class EvalTests(unittest.TestCase):
    def test_eval_is_deterministic_for_a_seed(self):
        first = run_eval(seed=42, tasks_per_family=5)
        second = run_eval(seed=42, tasks_per_family=5)
        self.assertEqual(first, second)

    def test_eval_shape_and_honest_tradeoff(self):
        report = run_eval(seed=42, tasks_per_family=10)
        self.assertEqual(report["total_tasks"], 30)
        loop = report["overall"]["loop"]
        single = report["overall"]["single_shot"]
        self.assertGreater(loop["mean_score"], single["mean_score"])
        # The gain costs more: steps and tokens are higher for the loop.
        self.assertGreater(loop["mean_steps"], single["mean_steps"])
        self.assertGreater(loop["mean_tokens"], single["mean_tokens"])
        self.assertEqual(loop["failures"], 0)
        # Not a rigged sweep: the loop is imperfect and single-shot
        # sometimes gets a task fully right.
        self.assertLess(loop["mean_score"], 1.0)
        self.assertGreater(single["perfect_rate"], 0.0)
        for family in ("data_cleaning", "research_synthesis", "ticket_triage"):
            self.assertIn(family, report["by_family"])

    def test_single_shot_scores_are_bounded(self):
        for bundle in all_examples():
            score, answer = single_shot(bundle)
            self.assertGreaterEqual(score, 0.0)
            self.assertLessEqual(score, 1.0)
            self.assertTrue(answer)


if __name__ == "__main__":
    unittest.main()
