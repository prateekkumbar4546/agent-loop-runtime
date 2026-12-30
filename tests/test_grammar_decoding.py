import json
import unittest

from agent_loop_runtime import (
    GRAMMAR_POLICIES as EXPORTED_POLICIES,
    DecodingRequest as ExportedRequest,
    Grammar as ExportedGrammar,
    GrammarDecodingContract as ExportedContract,
    GrammarDecodingPlanner as ExportedPlanner,
)
from agent_loop_runtime.grammar_decoding import (
    GRAMMAR_POLICIES,
    DecodingRequest,
    Grammar,
    GrammarDecodingContract,
    GrammarDecodingPlanner,
)
from agent_loop_runtime.grammar_decoding_eval import (
    format_report,
    json_grammar,
    run_grammar_decoding_eval,
)


def small_grammar():
    # a b* c, accepting after c. The b loop is the
    # continuation a budget can strand.
    return Grammar(
        start_state="start",
        accept_states=("done",),
        transitions=(
            ("start", "a", "mid"),
            ("mid", "b", "mid"),
            ("mid", "c", "done"),
        ))


def steps(*preferred, extra=()):
    """Candidate steps preferring each named token in turn."""
    vocab = ("a", "b", "c", "<eos>") + tuple(extra)
    built = []
    for token in preferred:
        built.append(tuple(
            (candidate, 0.0 if candidate == token else -1.0)
            for candidate in vocab))
    return tuple(built)


def request(request_id="r0", preferred=("a", "c", "<eos>"),
            max_tokens=8):
    return DecodingRequest(request_id, steps(*preferred),
                           max_tokens)


class ValidationTests(unittest.TestCase):
    def test_exports_match_module(self):
        self.assertIs(ExportedGrammar, Grammar)
        self.assertIs(ExportedRequest, DecodingRequest)
        self.assertIs(ExportedContract, GrammarDecodingContract)
        self.assertIs(ExportedPlanner, GrammarDecodingPlanner)
        self.assertEqual(EXPORTED_POLICIES, GRAMMAR_POLICIES)

    def test_grammar_rejects_bad_fields(self):
        with self.assertRaises(ValueError):
            Grammar("", ("done",), ())
        with self.assertRaises(ValueError):
            Grammar("start", (), ())
        with self.assertRaises(ValueError):
            Grammar("start", ("done", "done"), ())
        with self.assertRaises(ValueError):
            Grammar("start", ("done",), (), eos_token="")

    def test_grammar_rejects_nondeterministic_transition(self):
        with self.assertRaises(ValueError):
            Grammar("start", ("done",),
                    (("start", "a", "mid"),
                     ("start", "a", "done")))

    def test_grammar_rejects_eos_transition(self):
        with self.assertRaises(ValueError):
            Grammar("start", ("done",),
                    (("start", "<eos>", "done"),))

    def test_grammar_rejects_malformed_transitions(self):
        with self.assertRaises(ValueError):
            Grammar("start", ("done",), (("start", "a"),))
        with self.assertRaises(ValueError):
            Grammar("start", ("done",), (("start", "", "done"),))

    def test_request_rejects_bad_fields(self):
        with self.assertRaises(ValueError):
            DecodingRequest("", steps("a"), 4)
        with self.assertRaises(ValueError):
            DecodingRequest("r0", (), 4)
        with self.assertRaises(ValueError):
            DecodingRequest("r0", ((),), 4)
        with self.assertRaises(ValueError):
            DecodingRequest("r0", steps("a"), 0)
        with self.assertRaises(ValueError):
            DecodingRequest("r0", steps("a"), True)

    def test_request_rejects_duplicate_and_bad_candidates(self):
        with self.assertRaises(ValueError):
            DecodingRequest("r0", ((("a", 0.0), ("a", -1.0)),), 4)
        with self.assertRaises(ValueError):
            DecodingRequest("r0", ((("a", float("inf")),),), 4)
        with self.assertRaises(ValueError):
            DecodingRequest("r0", ((("", 0.0),),), 4)

    def test_planner_rejects_bad_inputs(self):
        with self.assertRaises(ValueError):
            GrammarDecodingPlanner("not a grammar")
        planner = GrammarDecodingPlanner(small_grammar())
        with self.assertRaises(ValueError):
            planner.plan([request()], policy="sampled")
        with self.assertRaises(ValueError):
            planner.plan(["not a request"])
        with self.assertRaises(ValueError):
            planner.plan([request("r0"), request("r0")])

    def test_contract_rejects_empty_and_bad_bounds(self):
        with self.assertRaises(ValueError):
            GrammarDecodingContract()
        with self.assertRaises(ValueError):
            GrammarDecodingContract(min_valid_fraction=1.5)
        with self.assertRaises(ValueError):
            GrammarDecodingContract(max_dead_end_requests=-1)
        with self.assertRaises(ValueError):
            GrammarDecodingContract(
                max_mean_score_loss_per_token=-0.1)


class DistanceTests(unittest.TestCase):
    def test_distance_to_accept_is_exact(self):
        planner = GrammarDecodingPlanner(json_grammar())
        self.assertEqual(planner.distance_to_accept("closed"), 0)
        self.assertEqual(
            planner.distance_to_accept("after_value"), 1)
        self.assertEqual(planner.distance_to_accept("array2"), 3)
        self.assertEqual(planner.distance_to_accept("start"), 2)

    def test_dead_states_have_no_distance(self):
        grammar = Grammar(
            "start", ("done",),
            (("start", "a", "trap"), ("trap", "b", "trap"),
             ("start", "c", "done")))
        planner = GrammarDecodingPlanner(grammar)
        self.assertIsNone(planner.distance_to_accept("trap"))
        self.assertEqual(planner.dead_states(), ("trap",))

    def test_vocabulary_includes_eos(self):
        self.assertIn("<eos>", small_grammar().vocabulary)
        self.assertEqual(
            small_grammar().states,
            frozenset({"start", "mid", "done"}))


class PolicyTests(unittest.TestCase):
    def setUp(self):
        self.planner = GrammarDecodingPlanner(small_grammar())

    def test_clean_request_completes_under_every_policy(self):
        for policy in GRAMMAR_POLICIES:
            plan = self.planner.plan([request()], policy=policy)
            self.assertEqual(plan.valid_fraction, 1.0, policy)
            self.assertEqual(plan.mean_score_loss_per_token, 0.0)
            self.assertEqual(
                plan.decodings[0].emitted, ("a", "c", "<eos>"))

    def test_unconstrained_emits_invalid_token(self):
        bad = request(preferred=("b", "c", "<eos>"))
        plan = self.planner.plan([bad], policy="unconstrained")
        self.assertEqual(plan.invalid_token_requests, 1)
        self.assertEqual(plan.valid_fraction, 0.0)

    def test_masked_never_emits_invalid_token(self):
        bad = request(preferred=("b", "c", "<eos>"))
        for policy in ("masked", "viable"):
            plan = self.planner.plan([bad], policy=policy)
            self.assertEqual(plan.invalid_token_requests, 0)
            self.assertEqual(plan.valid_fraction, 1.0, policy)
            self.assertGreater(plan.mean_score_loss_per_token, 0.0)

    def test_premature_eos_only_unconstrained(self):
        early = request(preferred=("a", "<eos>", "c", "<eos>"))
        plan = self.planner.plan([early], policy="unconstrained")
        self.assertEqual(plan.premature_eos_requests, 1)
        for policy in ("masked", "viable"):
            plan = self.planner.plan([early], policy=policy)
            self.assertEqual(plan.premature_eos_requests, 0)
            self.assertEqual(plan.valid_fraction, 1.0, policy)

    def test_masked_loop_dead_ends_viable_closes(self):
        looping = request(
            preferred=("a",) + ("b",) * 10 + ("c", "<eos>"),
            max_tokens=6)
        masked = self.planner.plan([looping], policy="masked")
        self.assertEqual(masked.dead_end_requests, 1)
        self.assertEqual(masked.valid_fraction, 0.0)
        self.assertGreater(
            masked.decodings[0].doomed_remaining_tokens, 0)
        viable = self.planner.plan([looping], policy="viable")
        self.assertEqual(viable.dead_end_requests, 0)
        self.assertEqual(viable.valid_fraction, 1.0)
        self.assertEqual(viable.decodings[0].emitted[-2:],
                         ("c", "<eos>"))
        self.assertLessEqual(
            viable.decodings[0].tokens_emitted, 6)

    def test_viable_prunes_opening_the_budget_cannot_close(self):
        # Budget 3 fits a c eos exactly. Preferring b at
        # step 2 is legal but strands the closer.
        tight = request(preferred=("a", "b", "c", "<eos>"),
                        max_tokens=3)
        masked = self.planner.plan([tight], policy="masked")
        self.assertEqual(masked.dead_end_requests, 1)
        viable = self.planner.plan([tight], policy="viable")
        self.assertEqual(viable.valid_fraction, 1.0)
        self.assertEqual(viable.decodings[0].emitted,
                         ("a", "c", "<eos>"))

    def test_budget_below_shortest_completion_is_dead_end(self):
        tiny = request(max_tokens=2)
        for policy in GRAMMAR_POLICIES:
            plan = self.planner.plan([tiny], policy=policy)
            self.assertEqual(plan.dead_end_requests, 1, policy)
            self.assertEqual(plan.decodings[0].tokens_emitted, 0)
            self.assertEqual(
                plan.decodings[0].doomed_remaining_tokens, 2)

    def test_missing_closer_stalls_viable(self):
        # c never offered after a: viability cannot invent
        # it, and the request stalls instead of completing.
        no_closer = DecodingRequest(
            "r0",
            (steps("a")[0],
             (("b", 0.0), ("<eos>", -1.0)),
             (("b", 0.0), ("<eos>", -1.0)),
             (("b", 0.0), ("<eos>", -1.0))),
            max_tokens=4)
        viable = self.planner.plan([no_closer], policy="viable")
        self.assertEqual(viable.no_allowed_candidate_requests, 1)
        self.assertEqual(viable.valid_fraction, 0.0)
        masked = self.planner.plan([no_closer], policy="masked")
        self.assertEqual(masked.dead_end_requests, 1)

    def test_no_legal_candidate_stalls_masked(self):
        stuck = DecodingRequest(
            "r0", ((("b", 0.0), ("c", -1.0)),), max_tokens=4)
        plan = self.planner.plan([stuck], policy="masked")
        self.assertEqual(plan.no_allowed_candidate_requests, 1)
        self.assertEqual(plan.decodings[0].tokens_emitted, 0)

    def test_stream_exhausted_and_truncated_outcomes(self):
        short = request(preferred=("a", "b"), max_tokens=8)
        plan = self.planner.plan([short], policy="masked")
        self.assertEqual(plan.outcomes["stream_exhausted"], 1)
        self.assertEqual(plan.truncated_requests, 1)

    def test_empty_start_accepting_grammar(self):
        grammar = Grammar("start", ("start",),
                          (("start", "a", "start"),))
        planner = GrammarDecodingPlanner(grammar)
        req = DecodingRequest(
            "r0", ((("<eos>", 0.0), ("a", -1.0)),), max_tokens=2)
        for policy in GRAMMAR_POLICIES:
            plan = planner.plan([req], policy=policy)
            self.assertEqual(plan.valid_fraction, 1.0, policy)

    def test_allowed_vocab_fraction_and_forced_steps(self):
        plan = self.planner.plan([request()], policy="masked")
        self.assertLess(plan.mean_allowed_vocab_fraction, 1.0)
        unconstrained = self.planner.plan(
            [request()], policy="unconstrained")
        self.assertEqual(
            unconstrained.mean_allowed_vocab_fraction, 1.0)
        single = DecodingRequest(
            "r0",
            ((("a", 0.0),), (("c", 0.0),), (("<eos>", 0.0),)),
            max_tokens=4)
        plan = self.planner.plan([single], policy="masked")
        self.assertEqual(plan.forced_steps, 3)
        self.assertEqual(plan.valid_fraction, 1.0)

    def test_score_loss_is_top_minus_picked(self):
        req = DecodingRequest(
            "r0",
            ((("b", 0.0), ("a", -0.5)),
             (("c", 0.0),),
             (("<eos>", 0.0),)),
            max_tokens=4)
        plan = self.planner.plan([req], policy="masked")
        self.assertAlmostEqual(plan.total_score_loss, 0.5)
        self.assertAlmostEqual(
            plan.mean_score_loss_per_token, 0.5 / 3)

    def test_empty_request_list_plan(self):
        plan = self.planner.plan([], policy="viable")
        self.assertEqual(plan.requests, 0)
        self.assertEqual(plan.valid_fraction, 0.0)
        self.assertEqual(plan.mean_tokens_emitted, 0.0)

    def test_plan_to_dict_is_json(self):
        plan = self.planner.plan([request()], policy="viable")
        payload = json.loads(json.dumps(plan.to_dict()))
        self.assertEqual(payload["policy"], "viable")
        self.assertEqual(payload["outcomes"]["completed_valid"], 1)
        self.assertEqual(
            payload["decodings"][0]["emitted"],
            ["a", "c", "<eos>"])


class ContractTests(unittest.TestCase):
    def setUp(self):
        self.planner = GrammarDecodingPlanner(small_grammar())
        self.looping = request(
            preferred=("a",) + ("b",) * 10 + ("c", "<eos>"),
            max_tokens=6)

    def test_contract_names_every_broken_bound(self):
        contract = GrammarDecodingContract(
            min_valid_fraction=0.95,
            max_dead_end_requests=0,
            max_mean_score_loss_per_token=0.01)
        plan = self.planner.plan([self.looping], policy="masked")
        report = contract.check(plan)
        self.assertFalse(report.passed)
        self.assertEqual(len(report.violations), 2)
        json.dumps(report.to_dict())

    def test_choose_policy_picks_viable_for_loop(self):
        contract = GrammarDecodingContract(
            min_valid_fraction=0.95, max_dead_end_requests=0)
        choice = self.planner.choose_policy(
            [self.looping], contract=contract)
        self.assertEqual(choice.policy, "viable")
        json.dumps(choice.to_dict())

    def test_choose_policy_none_when_none_pass(self):
        contract = GrammarDecodingContract(
            min_valid_fraction=1.0,
            max_mean_score_loss_per_token=0.0)
        choice = self.planner.choose_policy(
            [self.looping], contract=contract)
        self.assertIsNone(choice.policy)

    def test_choose_policy_tie_breaks_to_earlier_candidate(self):
        choice = self.planner.choose_policy([request()])
        self.assertEqual(choice.policy, "unconstrained")
        choice = self.planner.choose_policy(
            [request()], policies=("viable", "masked"))
        self.assertEqual(choice.policy, "viable")

    def test_choose_policy_rejects_bad_candidates(self):
        with self.assertRaises(ValueError):
            self.planner.choose_policy([request()], policies=())
        with self.assertRaises(ValueError):
            self.planner.choose_policy(
                [request()], policies=("masked", "masked"))


class EvalTests(unittest.TestCase):
    def test_eval_families_match_the_story(self):
        report = run_grammar_decoding_eval(seed=42, per_family=3)
        families = report["families"]
        clean = families["clean_json"]
        for policy in GRAMMAR_POLICIES:
            self.assertEqual(clean[f"{policy}_valid"], 1.0)
            self.assertEqual(clean[f"{policy}_loss"], 0.0)
        invalid = families["invalid_top_token"]
        self.assertEqual(invalid["unconstrained_valid"], 0.0)
        self.assertEqual(invalid["unconstrained_invalid"], 30.0)
        self.assertEqual(invalid["masked_valid"], 1.0)
        premature = families["premature_eos"]
        self.assertEqual(premature["unconstrained_premature"],
                         30.0)
        self.assertEqual(premature["viable_valid"], 1.0)
        loop = families["nested_loop_budget"]
        self.assertEqual(loop["masked_valid"], 0.0)
        self.assertEqual(loop["masked_dead_end"], 30.0)
        self.assertEqual(loop["viable_valid"], 1.0)
        self.assertEqual(loop["chosen_viable"], 1.0)
        missing = families["missing_closer"]
        for policy in GRAMMAR_POLICIES:
            self.assertEqual(missing[f"{policy}_valid"], 0.0)
        self.assertEqual(missing["viable_stalled"], 30.0)
        self.assertEqual(missing["chosen_pass"], 0.0)

    def test_eval_is_deterministic_and_formats(self):
        first = run_grammar_decoding_eval(seed=7, per_family=2)
        second = run_grammar_decoding_eval(seed=7, per_family=2)
        self.assertEqual(first, second)
        text = format_report(first)
        self.assertIn("nested_loop_budget", text)
        self.assertIn("missing_closer", text)

    def test_eval_rejects_bad_per_family(self):
        with self.assertRaises(ValueError):
            run_grammar_decoding_eval(per_family=0)


if __name__ == "__main__":
    unittest.main()
