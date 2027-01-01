import unittest

from agent_loop_runtime.expert_parallel import (
    EXPERT_PARALLEL_POLICIES,
    AllToAllRecord,
    ExpertParallelContract,
    ExpertParallelPlanner,
    ExpertParallelRequest,
    TokenRoute,
    audit_all_to_all,
)
from agent_loop_runtime.expert_parallel_eval import (
    run_expert_parallel_eval,
)


def hot_request(capacity_factor=1.0):
    routes = tuple(
        TokenRoute(token_id=t, home_rank=t % 4,
                   experts=(0, 1 + t % 7))
        for t in range(64))
    return ExpertParallelRequest(
        ranks=4, experts=8, routes=routes,
        capacity_factor=capacity_factor, slot_bytes=4096)


def balanced_request():
    routes = tuple(
        TokenRoute(token_id=t, home_rank=t % 4,
                   experts=(t % 8, (t + 4) % 8))
        for t in range(64))
    return ExpertParallelRequest(
        ranks=4, experts=8, routes=routes,
        capacity_factor=1.25, slot_bytes=100)


def clean_records(request, policy="capacity_drop"):
    plan = ExpertParallelPlanner(request).plan(policy)
    records = []
    for slot in plan.dispatched:
        records.append(AllToAllRecord(
            "dispatch", slot.token_id, slot.expert,
            slot.home_rank, slot.expert_rank))
        records.append(AllToAllRecord(
            "combine", slot.token_id, slot.expert,
            slot.expert_rank, slot.home_rank))
    routes = request.route_by_token()
    for token_id, expert in plan.dropped:
        records.append(AllToAllRecord(
            "drop", token_id, expert,
            routes[token_id].home_rank,
            request.expert_rank(expert)))
    send = plan.send_counts
    recv = tuple(
        tuple(send[src][dst] for src in range(request.ranks))
        for dst in range(request.ranks))
    return plan, records, send, recv


class RequestValidationTests(unittest.TestCase):
    def test_policies_named(self):
        self.assertEqual(
            EXPERT_PARALLEL_POLICIES,
            ("unbounded", "capacity_drop",
             "capacity_reroute"))

    def test_default_placement_contiguous_blocks(self):
        request = balanced_request()
        self.assertEqual(
            request.placement, (0, 0, 1, 1, 2, 2, 3, 3))

    def test_explicit_placement_kept(self):
        request = ExpertParallelRequest(
            ranks=2, experts=2,
            routes=(TokenRoute(0, 0, (0, 1)),),
            placement=(1, 0))
        self.assertEqual(request.expert_rank(0), 1)

    def test_capacity_formula(self):
        # 128 desired slots, 8 experts, factor 1.0.
        self.assertEqual(
            hot_request().capacity_per_expert, 16)
        self.assertEqual(
            hot_request(1.25).capacity_per_expert, 20)

    def test_duplicate_token_rejected(self):
        with self.assertRaises(ValueError):
            ExpertParallelRequest(
                ranks=1, experts=1,
                routes=(TokenRoute(0, 0, (0,)),
                        TokenRoute(0, 0, (0,))))

    def test_home_rank_outside_rejected(self):
        with self.assertRaises(ValueError):
            ExpertParallelRequest(
                ranks=2, experts=1,
                routes=(TokenRoute(0, 2, (0,)),))

    def test_expert_outside_rejected(self):
        with self.assertRaises(ValueError):
            ExpertParallelRequest(
                ranks=1, experts=2,
                routes=(TokenRoute(0, 0, (2,)),))

    def test_empty_routes_rejected(self):
        with self.assertRaises(ValueError):
            ExpertParallelRequest(
                ranks=1, experts=1, routes=())

    def test_bad_capacity_factor_rejected(self):
        for factor in (0, -1.0, float("inf")):
            with self.assertRaises(ValueError):
                hot_request(factor)

    def test_bad_placement_rejected(self):
        with self.assertRaises(ValueError):
            ExpertParallelRequest(
                ranks=2, experts=2,
                routes=(TokenRoute(0, 0, (0,)),),
                placement=(0,))
        with self.assertRaises(ValueError):
            ExpertParallelRequest(
                ranks=2, experts=2,
                routes=(TokenRoute(0, 0, (0,)),),
                placement=(0, 2))

    def test_token_choosing_expert_twice_rejected(self):
        with self.assertRaises(ValueError):
            TokenRoute(0, 0, (1, 1))

    def test_token_with_no_experts_rejected(self):
        with self.assertRaises(ValueError):
            TokenRoute(0, 0, ())

    def test_bool_counts_rejected(self):
        with self.assertRaises(ValueError):
            ExpertParallelRequest(
                ranks=True, experts=1,
                routes=(TokenRoute(0, 0, (0,)),))


class PlanTests(unittest.TestCase):
    def test_unknown_policy_rejected(self):
        with self.assertRaises(ValueError):
            ExpertParallelPlanner(hot_request()).plan("nope")

    def test_unbounded_dispatches_everything(self):
        plan = ExpertParallelPlanner(hot_request()).plan(
            "unbounded")
        self.assertEqual(plan.dispatched_slots, 128)
        self.assertEqual(plan.dropped_slots, 0)
        self.assertEqual(plan.expert_load[0], 64)
        self.assertGreater(plan.rank_imbalance, 2.0)

    def test_capacity_drop_counts_overflow(self):
        plan = ExpertParallelPlanner(hot_request()).plan(
            "capacity_drop")
        self.assertEqual(plan.expert_load[0], 16)
        self.assertEqual(plan.dropped_slots, 48)
        self.assertEqual(
            plan.dispatched_slots + plan.dropped_slots,
            plan.desired_slots)
        self.assertTrue(all(
            n <= plan.capacity_per_expert
            for n in plan.expert_load))

    def test_reroute_keeps_slots_and_counts_them(self):
        plan = ExpertParallelPlanner(hot_request()).plan(
            "capacity_reroute")
        self.assertEqual(plan.dropped_slots, 0)
        self.assertGreater(plan.rerouted_slots, 0)
        self.assertTrue(all(
            n <= plan.capacity_per_expert
            for n in plan.expert_load))
        rerouted = [s for s in plan.dispatched if s.rerouted]
        self.assertEqual(len(rerouted), plan.rerouted_slots)
        self.assertTrue(all(
            s.expert != s.chosen_expert for s in rerouted))

    def test_reroute_drops_when_every_expert_full(self):
        plan = ExpertParallelPlanner(
            hot_request(0.5)).plan("capacity_reroute")
        self.assertGreater(plan.dropped_slots, 0)

    def test_no_token_dispatched_to_same_expert_twice(self):
        for policy in EXPERT_PARALLEL_POLICIES:
            plan = ExpertParallelPlanner(hot_request()).plan(
                policy)
            keys = [(s.token_id, s.expert)
                    for s in plan.dispatched]
            self.assertEqual(len(keys), len(set(keys)))

    def test_send_counts_sum_to_dispatched(self):
        plan = ExpertParallelPlanner(hot_request()).plan(
            "capacity_reroute")
        self.assertEqual(
            sum(sum(row) for row in plan.send_counts),
            plan.dispatched_slots)
        for dst in range(4):
            self.assertEqual(
                sum(plan.send_counts[src][dst]
                    for src in range(4)),
                plan.rank_load[dst])

    def test_local_remote_and_bytes(self):
        plan = ExpertParallelPlanner(
            balanced_request()).plan("unbounded")
        self.assertEqual(
            plan.local_slots + plan.remote_slots,
            plan.dispatched_slots)
        self.assertEqual(
            plan.dispatch_bytes, plan.remote_slots * 100)
        self.assertEqual(
            plan.combine_bytes, plan.dispatch_bytes)
        self.assertEqual(
            plan.total_bytes, 2 * plan.dispatch_bytes)
        self.assertAlmostEqual(
            plan.remote_fraction,
            plan.remote_slots / plan.dispatched_slots)

    def test_unserved_and_partial_tokens(self):
        routes = tuple(
            TokenRoute(t, 0, (0,)) for t in range(4))
        request = ExpertParallelRequest(
            ranks=1, experts=2, routes=routes,
            capacity_factor=0.5)
        plan = ExpertParallelPlanner(request).plan(
            "capacity_drop")
        # Cap is ceil(0.5 * 4 / 2) = 1, so three tokens
        # lose their only expert.
        self.assertEqual(plan.unserved_tokens, 3)
        self.assertEqual(plan.partial_tokens, 0)
        hot = ExpertParallelPlanner(hot_request()).plan(
            "capacity_drop")
        self.assertGreater(hot.partial_tokens, 0)

    def test_imbalance_against_mean_desired(self):
        plan = ExpertParallelPlanner(hot_request()).plan(
            "unbounded")
        self.assertAlmostEqual(
            plan.expert_imbalance, 64 / 16)
        self.assertAlmostEqual(
            plan.rank_imbalance,
            max(plan.rank_load) / 32)

    def test_padded_slots_against_capacity_buffer(self):
        plan = ExpertParallelPlanner(hot_request()).plan(
            "capacity_drop")
        self.assertEqual(
            plan.padded_slots,
            sum(plan.capacity_per_expert - n
                for n in plan.expert_load))


class ContractTests(unittest.TestCase):
    def test_empty_contract_rejected(self):
        with self.assertRaises(ValueError):
            ExpertParallelContract()

    def test_fraction_bounds_validated(self):
        with self.assertRaises(ValueError):
            ExpertParallelContract(max_dropped_fraction=1.5)
        with self.assertRaises(ValueError):
            ExpertParallelContract(max_rank_imbalance=0)

    def test_violations_named(self):
        contract = ExpertParallelContract(
            max_dropped_fraction=0.10,
            max_rank_imbalance=1.60)
        planner = ExpertParallelPlanner(hot_request())
        drop = contract.evaluate(planner.plan(
            "capacity_drop"))
        self.assertFalse(drop.passes)
        self.assertTrue(any(
            "dropped_fraction" in v
            for v in drop.violations))
        unbounded = contract.evaluate(planner.plan(
            "unbounded"))
        self.assertTrue(any(
            "rank_imbalance" in v
            for v in unbounded.violations))

    def test_choice_picks_reroute_for_hot_expert(self):
        choice = ExpertParallelPlanner(hot_request()).compare(
            ExpertParallelContract(
                max_dropped_fraction=0.10,
                max_rank_imbalance=1.60))
        self.assertEqual(choice.chosen, "capacity_reroute")

    def test_choice_none_when_nothing_passes(self):
        choice = ExpertParallelPlanner(hot_request()).compare(
            ExpertParallelContract(
                max_dropped_fraction=0.0,
                max_rank_imbalance=1.0,
                max_remote_fraction=0.1))
        self.assertIsNone(choice.chosen)


class AuditTests(unittest.TestCase):
    def audit(self, records, send=None, recv=None, **kw):
        return audit_all_to_all(
            hot_request(), records,
            declared_send_counts=send,
            declared_recv_counts=recv, **kw)

    def test_clean_records_pass(self):
        _, records, send, recv = clean_records(hot_request())
        audit = self.audit(records, send, recv)
        self.assertEqual(audit.verdict, "pass")
        self.assertEqual(audit.findings, ())

    def test_thin_evidence_unknown(self):
        audit = audit_all_to_all(
            balanced_request(), [], policy="unbounded",
            min_records=10 ** 6)
        # Missing records are findings, so a declared grid
        # fails rather than reading unknown. Thin evidence
        # applies when nothing failed but too little was
        # recorded against the caller minimum.
        self.assertEqual(audit.verdict, "fail")
        _, records, send, recv = clean_records(hot_request())
        audit = self.audit(
            records, send, recv,
            min_records=len(records) + 1)
        self.assertEqual(audit.verdict, "unknown")

    def test_missing_combine_named(self):
        _, records, send, recv = clean_records(hot_request())
        records.pop(next(
            i for i, r in enumerate(records)
            if r.phase == "combine"))
        audit = self.audit(records, send, recv)
        self.assertEqual(audit.verdict, "fail")
        self.assertIn("missing_combine", audit.kinds())

    def test_missing_dispatch_named(self):
        _, records, send, recv = clean_records(hot_request())
        records.pop(next(
            i for i, r in enumerate(records)
            if r.phase == "dispatch"))
        audit = self.audit(records, send, recv)
        self.assertIn("missing_dispatch", audit.kinds())

    def test_duplicate_dispatch_named(self):
        _, records, send, recv = clean_records(hot_request())
        records.append(next(
            r for r in records if r.phase == "dispatch"))
        audit = self.audit(records, send, recv)
        self.assertIn("duplicate_dispatch", audit.kinds())

    def test_duplicate_combine_named(self):
        _, records, send, recv = clean_records(hot_request())
        records.append(next(
            r for r in records if r.phase == "combine"))
        audit = self.audit(records, send, recv)
        self.assertIn("duplicate_combine", audit.kinds())

    def test_silent_drop_named(self):
        _, records, send, recv = clean_records(hot_request())
        records.pop(next(
            i for i, r in enumerate(records)
            if r.phase == "drop"))
        audit = self.audit(records, send, recv)
        self.assertIn("silent_drop", audit.kinds())

    def test_false_drop_named(self):
        plan, records, send, recv = clean_records(
            hot_request())
        slot = plan.dispatched[0]
        records.append(AllToAllRecord(
            "drop", slot.token_id, slot.expert,
            slot.home_rank, slot.expert_rank))
        audit = self.audit(records, send, recv)
        self.assertIn("false_drop", audit.kinds())

    def test_unexpected_dispatch_and_capacity_named(self):
        plan, records, send, recv = clean_records(
            hot_request())
        token_id, expert = plan.dropped[0]
        records.append(AllToAllRecord(
            "dispatch", token_id, expert,
            token_id % 4, hot_request().expert_rank(expert)))
        audit = self.audit(records, send, recv)
        self.assertIn("unexpected_dispatch", audit.kinds())
        self.assertIn("capacity_exceeded", audit.kinds())

    def test_unexpected_combine_named(self):
        plan, records, send, recv = clean_records(
            hot_request())
        token_id, expert = plan.dropped[0]
        records.append(AllToAllRecord(
            "combine", token_id, expert,
            hot_request().expert_rank(expert), token_id % 4))
        audit = self.audit(records, send, recv)
        self.assertIn("unexpected_combine", audit.kinds())

    def test_wrong_destination_named(self):
        _, records, send, recv = clean_records(hot_request())
        idx = next(i for i, r in enumerate(records)
                   if r.phase == "dispatch")
        r = records[idx]
        records[idx] = AllToAllRecord(
            r.phase, r.token_id, r.expert, r.source_rank,
            (r.destination_rank + 1) % 4)
        audit = self.audit(records, send, recv)
        self.assertIn("wrong_destination", audit.kinds())

    def test_wrong_source_named(self):
        _, records, send, recv = clean_records(hot_request())
        idx = next(i for i, r in enumerate(records)
                   if r.phase == "combine")
        r = records[idx]
        records[idx] = AllToAllRecord(
            r.phase, r.token_id, r.expert,
            (r.source_rank + 1) % 4, r.destination_rank)
        audit = self.audit(records, send, recv)
        self.assertIn("wrong_source", audit.kinds())

    def test_unknown_token_expert_rank_named(self):
        _, records, send, recv = clean_records(hot_request())
        records.append(AllToAllRecord(
            "dispatch", 9999, 1, 0, 0))
        records.append(AllToAllRecord(
            "dispatch", 0, 99, 0, 0))
        records.append(AllToAllRecord(
            "dispatch", 0, 1, 0, 99))
        audit = self.audit(records, send, recv)
        self.assertIn("unknown_token", audit.kinds())
        self.assertIn("unknown_expert", audit.kinds())
        self.assertIn("unknown_rank", audit.kinds())

    def test_send_recv_asymmetry_named(self):
        _, records, send, recv = clean_records(hot_request())
        recv = [list(row) for row in recv]
        recv[0][1] += 1
        audit = self.audit(
            records, send,
            tuple(tuple(row) for row in recv))
        self.assertIn("send_recv_asymmetry", audit.kinds())

    def test_declared_counts_must_come_in_pairs(self):
        _, records, send, _ = clean_records(hot_request())
        with self.assertRaises(ValueError):
            self.audit(records, send, None)

    def test_bad_count_matrix_shape_rejected(self):
        _, records, _, _ = clean_records(hot_request())
        with self.assertRaises(ValueError):
            self.audit(records, ((1, 2),), ((1, 2),))

    def test_unknown_policy_and_phase_rejected(self):
        with self.assertRaises(ValueError):
            audit_all_to_all(
                hot_request(), [], policy="nope")
        with self.assertRaises(ValueError):
            AllToAllRecord("teleport", 0, 0, 0, 0)

    def test_reroute_policy_audit_passes_clean(self):
        request = hot_request()
        _, records, send, recv = clean_records(
            request, policy="capacity_reroute")
        audit = audit_all_to_all(
            request, records, policy="capacity_reroute",
            declared_send_counts=send,
            declared_recv_counts=recv)
        self.assertEqual(audit.verdict, "pass")


class EvalTests(unittest.TestCase):
    def test_seeded_eval_shape_and_faults(self):
        report = run_expert_parallel_eval(
            seed=42, per_family=3)
        self.assertEqual(report["seed"], 42)
        self.assertIn("hot_expert", report["families"])
        for fault, entry in report["faults"].items():
            if fault == "clean":
                self.assertEqual(entry["failed"], 0.0)
            else:
                self.assertEqual(entry["failed"], 1.0, fault)
                self.assertEqual(
                    entry["named_expected"], 1.0, fault)

    def test_eval_rejects_empty_run(self):
        with self.assertRaises(ValueError):
            run_expert_parallel_eval(per_family=0)


if __name__ == "__main__":
    unittest.main()
