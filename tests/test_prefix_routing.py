import json
import unittest

from agent_loop_runtime import (
    PrefixRoutingContract as ExportedContract,
    PrefixRoutingPlanner as ExportedPlanner,
    Replica as ExportedReplica,
    RoutingRequest as ExportedRequest,
)
from agent_loop_runtime.prefix_routing import (
    ROUTING_POLICIES,
    PrefixRoutingContract,
    PrefixRoutingPlan,
    PrefixRoutingPlanner,
    Replica,
    RoutingRequest,
)
from agent_loop_runtime.prefix_routing_eval import (
    format_report,
    run_prefix_routing_eval,
)


def replica(replica_id="r0", capacity=4096, rate=1000, seeds=()):
    return Replica(replica_id, capacity, rate,
                   initial_prefixes=tuple(seeds))


def request(request_id, arrival=0.0, prefix_id="p",
            prefix_tokens=1024, new_tokens=128):
    return RoutingRequest(request_id, arrival, prefix_id,
                          prefix_tokens, new_tokens)


def planner(replicas=None, **kwargs):
    if replicas is None:
        replicas = [replica("r0"), replica("r1")]
    return PrefixRoutingPlanner(replicas, **kwargs)


def routed_ids(plan):
    return [route.replica_id for route in plan.routes]


class ValidationTests(unittest.TestCase):
    def test_replica_rejects_bad_fields(self):
        with self.assertRaises(ValueError):
            Replica("", 1024, 1000)
        with self.assertRaises(ValueError):
            Replica("r0", -1, 1000)
        with self.assertRaises(ValueError):
            Replica("r0", True, 1000)
        with self.assertRaises(ValueError):
            Replica("r0", 1024, 0)
        with self.assertRaises(ValueError):
            Replica("r0", 1024, float("inf"))

    def test_replica_rejects_bad_initial_prefixes(self):
        with self.assertRaises(ValueError):
            replica(capacity=1024, seeds=[("a", 512), ("b", 1024)])
        with self.assertRaises(ValueError):
            replica(seeds=[("a", 512), ("a", 512)])
        with self.assertRaises(ValueError):
            replica(seeds=[("a", 0)])
        with self.assertRaises(ValueError):
            replica(seeds=[("", 512)])
        with self.assertRaises(ValueError):
            replica(seeds=["not-a-pair"])

    def test_request_rejects_bad_fields(self):
        with self.assertRaises(ValueError):
            request("q", arrival=-1.0)
        with self.assertRaises(ValueError):
            request("q", prefix_tokens=-1)
        with self.assertRaises(ValueError):
            request("q", new_tokens=True)
        with self.assertRaises(ValueError):
            RoutingRequest("q", 0.0, None, 512, 128)
        with self.assertRaises(ValueError):
            RoutingRequest("q", 0.0, "p", 0, 128)
        with self.assertRaises(ValueError):
            RoutingRequest("q", 0.0, None, 0, 0)
        with self.assertRaises(ValueError):
            RoutingRequest("", 0.0, "p", 512, 128)

    def test_planner_rejects_bad_configuration(self):
        with self.assertRaises(ValueError):
            PrefixRoutingPlanner([])
        with self.assertRaises(ValueError):
            PrefixRoutingPlanner([replica("r0"), replica("r0")])
        with self.assertRaises(ValueError):
            PrefixRoutingPlanner(["r0"])
        with self.assertRaises(ValueError):
            planner(bounded_affinity_slack_tokens=-1)
        with self.assertRaises(ValueError):
            planner(router_view_refresh_requests=0)
        with self.assertRaises(ValueError):
            planner(latency_slo_seconds=0)
        with self.assertRaises(ValueError):
            planner(latency_slo_seconds=float("nan"))

    def test_plan_rejects_bad_stream_and_policy(self):
        p = planner()
        with self.assertRaises(ValueError):
            p.plan([request("q")], policy="random")
        with self.assertRaises(ValueError):
            p.plan([request("q"), request("q", arrival=1.0)])
        with self.assertRaises(ValueError):
            p.plan([request("a", arrival=1.0),
                    request("b", arrival=0.5)])
        with self.assertRaises(ValueError):
            p.plan(["not-a-request"])

    def test_contract_rejects_empty_and_bad_bounds(self):
        with self.assertRaises(ValueError):
            PrefixRoutingContract()
        with self.assertRaises(ValueError):
            PrefixRoutingContract(min_hit_token_fraction=1.5)
        with self.assertRaises(ValueError):
            PrefixRoutingContract(max_replica_share=-0.1)
        with self.assertRaises(ValueError):
            PrefixRoutingContract(max_p95_latency_seconds=-1.0)
        with self.assertRaises(ValueError):
            PrefixRoutingContract(max_stale_route_fraction=True)


class RoutingPolicyTests(unittest.TestCase):
    def test_round_robin_cycles_ignoring_cache_and_load(self):
        p = planner([replica("r0"), replica("r1", seeds=[("p", 1024)]),
                     replica("r2")])
        plan = p.plan([request(f"q{i}") for i in range(4)],
                      policy="round_robin")
        self.assertEqual(routed_ids(plan), ["r0", "r1", "r2", "r0"])
        # q1 hits the seeded copy; q3 hits the copy q0
        # planted on r0. Round robin still ignores both.
        self.assertEqual(plan.cache_hit_requests, 2)

    def test_least_loaded_picks_smallest_backlog(self):
        p = planner([replica("r0"), replica("r1"), replica("r2")])
        requests = [
            request("q0", prefix_id="a", new_tokens=0),
            request("q1", prefix_id="b", prefix_tokens=10,
                    new_tokens=0),
            request("q2", prefix_id="c", prefix_tokens=10,
                    new_tokens=0),
            request("q3", prefix_id="d", prefix_tokens=10,
                    new_tokens=0),
        ]
        plan = p.plan(requests, policy="least_loaded")
        # Backlogs at q3 are 1024, 10, 10 tokens; the tie
        # between r1 and r2 breaks to the earlier replica.
        self.assertEqual(routed_ids(plan),
                         ["r0", "r1", "r2", "r1"])

    def test_least_loaded_idle_ties_spread_by_request_count(self):
        p = planner([replica("r0"), replica("r1"), replica("r2")])
        requests = [request(f"q{i}", arrival=i * 10.0)
                    for i in range(6)]
        plan = p.plan(requests, policy="least_loaded")
        self.assertEqual(routed_ids(plan),
                         ["r0", "r1", "r2", "r0", "r1", "r2"])

    def test_cache_affinity_routes_to_holder_even_when_loaded(self):
        p = planner([replica("r0", seeds=[("p", 1024)]),
                     replica("r1")])
        requests = [request("q0", new_tokens=5000),
                    request("q1", new_tokens=128)]
        plan = p.plan(requests, policy="cache_affinity")
        self.assertEqual(routed_ids(plan), ["r0", "r0"])
        self.assertEqual(plan.hit_token_fraction, 1.0)
        self.assertGreater(plan.routes[1].queue_wait_seconds, 4.0)

    def test_cache_affinity_picks_longest_match(self):
        p = planner([replica("r0", seeds=[("p", 512)]),
                     replica("r1", seeds=[("p", 1024)])])
        plan = p.plan([request("q")], policy="cache_affinity")
        self.assertEqual(routed_ids(plan), ["r1"])
        self.assertEqual(plan.routes[0].skipped_tokens, 1024)

    def test_cache_affinity_tie_breaks_to_smallest_backlog(self):
        p = planner([replica("r0", seeds=[("a", 1024),
                                           ("p", 1024)]),
                     replica("r1", seeds=[("p", 1024)])])
        requests = [request("q0", prefix_id="a", new_tokens=4000),
                    request("q1", prefix_id="p")]
        plan = p.plan(requests, policy="cache_affinity")
        self.assertEqual(routed_ids(plan), ["r0", "r1"])

    def test_cache_affinity_without_holder_inserts_then_hits(self):
        p = planner()
        requests = [request("q0"), request("q1", arrival=10.0)]
        plan = p.plan(requests, policy="cache_affinity")
        self.assertEqual(routed_ids(plan), ["r0", "r0"])
        self.assertEqual([r.cache_hit for r in plan.routes],
                         [False, True])
        self.assertEqual(plan.prefill_tokens_computed,
                         1024 + 128 + 128)

    def test_bounded_affinity_within_slack_routes_to_holder(self):
        p = planner([replica("r0", seeds=[("p", 1024)]),
                     replica("r1")],
                    bounded_affinity_slack_tokens=8192)
        requests = [request("q0", new_tokens=5000),
                    request("q1")]
        plan = p.plan(requests, policy="bounded_affinity")
        self.assertEqual(routed_ids(plan), ["r0", "r0"])

    def test_bounded_affinity_beyond_slack_diverts_and_plants(self):
        p = planner([replica("r0", seeds=[("p", 1024)]),
                     replica("r1")],
                    bounded_affinity_slack_tokens=512)
        requests = [request("q0", new_tokens=5000),
                    request("q1"),
                    request("q2", arrival=1.0)]
        plan = p.plan(requests, policy="bounded_affinity")
        # q1 diverts to idle r1 and recomputes; q2 then has
        # two holders and takes the less loaded one.
        self.assertEqual(routed_ids(plan), ["r0", "r1", "r1"])
        self.assertEqual([r.cache_hit for r in plan.routes],
                         [True, False, True])

    def test_bounded_affinity_zero_slack_needs_holder_least_loaded(self):
        p = planner([replica("r0", seeds=[("p", 1024)]),
                     replica("r1")],
                    bounded_affinity_slack_tokens=0)
        idle = p.plan([request("q")], policy="bounded_affinity")
        self.assertEqual(routed_ids(idle), ["r0"])
        busy = p.plan([request("q0", new_tokens=5000),
                       request("q1")], policy="bounded_affinity")
        self.assertEqual(routed_ids(busy), ["r0", "r1"])

    def test_bounded_affinity_uses_shorter_holder_inside_bound(self):
        p = planner([replica("r0", seeds=[("a", 1024),
                                           ("p", 1024)]),
                     replica("r1", seeds=[("p", 512)])],
                    bounded_affinity_slack_tokens=128)
        requests = [request("q0", prefix_id="a", new_tokens=8000),
                    request("q1", prefix_id="p")]
        plan = p.plan(requests, policy="bounded_affinity")
        self.assertEqual(routed_ids(plan), ["r0", "r1"])
        self.assertEqual(plan.routes[1].skipped_tokens, 512)

    def test_partial_hit_skips_cached_length_and_extends_cache(self):
        p = planner([replica("r0", seeds=[("p", 512)])])
        requests = [request("q0"), request("q1", arrival=10.0)]
        plan = p.plan(requests, policy="cache_affinity")
        self.assertEqual(plan.routes[0].skipped_tokens, 512)
        self.assertEqual(plan.routes[0].prefill_tokens, 512 + 128)
        self.assertEqual(plan.routes[1].skipped_tokens, 1024)

    def test_cached_longer_than_request_skips_whole_prefix(self):
        p = planner([replica("r0", seeds=[("p", 2048)])])
        plan = p.plan([request("q", prefix_tokens=1024)],
                      policy="cache_affinity")
        self.assertEqual(plan.routes[0].skipped_tokens, 1024)
        self.assertEqual(plan.hit_token_fraction, 1.0)

    def test_no_prefix_request_routes_least_loaded(self):
        p = planner()
        requests = [
            RoutingRequest("q0", 0.0, None, 0, 5000),
            RoutingRequest("q1", 0.0, None, 0, 100),
        ]
        plan = p.plan(requests, policy="cache_affinity")
        self.assertEqual(routed_ids(plan), ["r0", "r1"])
        self.assertEqual(plan.prefix_tokens, 0)
        self.assertEqual(plan.hit_token_fraction, 0.0)
        self.assertEqual(plan.prefill_tokens_computed, 5100)


class CacheEvictionTests(unittest.TestCase):
    def test_lru_eviction_order(self):
        p = planner([replica("r0", capacity=2048,
                             seeds=[("a", 1024), ("b", 1024)])])
        requests = [request("q0", prefix_id="c"),
                    request("q1", arrival=10.0, prefix_id="b"),
                    request("q2", arrival=20.0, prefix_id="a")]
        plan = p.plan(requests, policy="cache_affinity")
        # c evicts a (least recently used), b hits, then a
        # misses and evicts c.
        self.assertEqual([r.cache_hit for r in plan.routes],
                         [False, True, False])
        self.assertEqual(plan.evictions, 2)
        self.assertEqual(plan.final_cached_prefixes["r0"],
                         ("b", "a"))

    def test_hit_refreshes_recency(self):
        p = planner([replica("r0", capacity=2048,
                             seeds=[("a", 1024), ("b", 1024)])])
        requests = [request("q0", prefix_id="a"),
                    request("q1", arrival=10.0, prefix_id="c")]
        plan = p.plan(requests, policy="cache_affinity")
        self.assertEqual(plan.final_cached_prefixes["r0"],
                         ("a", "c"))
        self.assertEqual(plan.evictions, 1)

    def test_oversized_prefix_never_admitted_evicts_nothing(self):
        p = planner([replica("r0", capacity=1024,
                             seeds=[("a", 1024)])])
        requests = [request("q0", prefix_id="big",
                            prefix_tokens=2048),
                    request("q1", arrival=10.0, prefix_id="big",
                            prefix_tokens=2048),
                    request("q2", arrival=20.0, prefix_id="a")]
        plan = p.plan(requests, policy="cache_affinity")
        self.assertEqual([r.cache_hit for r in plan.routes],
                         [False, False, True])
        self.assertEqual(plan.evictions, 0)
        self.assertEqual(plan.final_cached_prefixes["r0"], ("a",))

    def test_insert_evicts_multiple_smaller_prefixes(self):
        p = planner([replica("r0", capacity=2048,
                             seeds=[("a", 512), ("b", 512),
                                    ("c", 1024)])])
        plan = p.plan([request("q", prefix_id="d")],
                      policy="cache_affinity")
        self.assertEqual(plan.routes[0].evictions, 2)
        self.assertEqual(plan.final_cached_prefixes["r0"],
                         ("c", "d"))

    def test_zero_capacity_replica_caches_nothing(self):
        p = planner([replica("r0", capacity=0)])
        requests = [request("q0"), request("q1", arrival=10.0)]
        plan = p.plan(requests, policy="cache_affinity")
        self.assertEqual(plan.cache_hit_requests, 0)
        self.assertEqual(plan.final_cached_prefixes["r0"], ())


class LatencyAndMetricTests(unittest.TestCase):
    def test_hand_computed_latency(self):
        p = planner([replica("r0", rate=1000)])
        requests = [
            request("q0", arrival=0.0, prefix_tokens=1000,
                    new_tokens=500),
            request("q1", arrival=0.5, prefix_tokens=1000,
                    new_tokens=500),
            request("q2", arrival=3.0, prefix_tokens=1000,
                    new_tokens=500),
        ]
        plan = p.plan(requests, policy="cache_affinity")
        # q0 misses: 1500 tokens, done at 1.5. q1 hits but
        # waits 1.0 behind q0, service 0.5. q2 arrives idle.
        self.assertEqual(
            [round(r.latency_seconds, 6) for r in plan.routes],
            [1.5, 1.5, 0.5])
        self.assertAlmostEqual(plan.routes[1].queue_wait_seconds,
                               1.0)
        self.assertAlmostEqual(plan.mean_latency_seconds, 3.5 / 3)
        self.assertAlmostEqual(plan.p95_latency_seconds, 1.5)
        self.assertAlmostEqual(plan.max_latency_seconds, 1.5)

    def test_p95_nearest_rank(self):
        p = planner([replica("r0", rate=1000)])
        requests = [
            RoutingRequest(f"q{i}", i * 100.0, None, 0, i * 100)
            for i in range(1, 21)
        ]
        plan = p.plan(requests, policy="round_robin")
        # Latencies are 0.1 .. 2.0; nearest rank p95 of 20
        # samples is the 19th smallest.
        self.assertAlmostEqual(plan.p95_latency_seconds, 1.9)
        self.assertAlmostEqual(plan.mean_latency_seconds, 1.05)

    def test_slo_violations_counted_only_when_bound_given(self):
        requests = [request("q0", new_tokens=5000)]
        with_slo = planner(latency_slo_seconds=1.0).plan(
            requests, policy="round_robin")
        self.assertEqual(with_slo.slo_violations, 1)
        without = planner().plan(requests, policy="round_robin")
        self.assertIsNone(without.slo_violations)

    def test_jain_index_even_and_pinned(self):
        even = planner().plan(
            [request("q0", arrival=0.0),
             request("q1", arrival=10.0, prefix_id="x")],
            policy="round_robin")
        self.assertAlmostEqual(even.jain_index, 1.0)
        pinned = planner(
            [replica("r0", seeds=[("p", 1024)]), replica("r1")]
        ).plan([request("q0"), request("q1", arrival=10.0)],
               policy="cache_affinity")
        self.assertAlmostEqual(pinned.jain_index, 0.5)
        self.assertAlmostEqual(pinned.max_replica_share, 1.0)

    def test_hit_fraction_and_prefill_accounting(self):
        p = planner([replica("r0", seeds=[("p", 1024)])])
        requests = [request("q0"),
                    request("q1", arrival=10.0, prefix_id="x",
                            prefix_tokens=512)]
        plan = p.plan(requests, policy="cache_affinity")
        self.assertEqual(plan.requests_routed, 2)
        self.assertEqual(plan.cache_hit_requests, 1)
        self.assertEqual(plan.prefix_tokens, 1536)
        self.assertEqual(plan.skipped_tokens, 1024)
        self.assertAlmostEqual(plan.hit_token_fraction,
                               1024 / 1536)
        self.assertEqual(plan.prefix_tokens_recomputed, 512)
        self.assertEqual(plan.prefill_tokens_computed,
                         128 + 512 + 128)
        self.assertEqual(plan.replica_request_counts, {"r0": 2})
        self.assertEqual(plan.replica_busy_tokens, {"r0": 768})

    def test_empty_stream_metrics(self):
        plan = planner(latency_slo_seconds=1.0).plan(
            [], policy="cache_affinity")
        self.assertEqual(plan.requests_routed, 0)
        self.assertEqual(plan.hit_token_fraction, 0.0)
        self.assertEqual(plan.p95_latency_seconds, 0.0)
        self.assertEqual(plan.max_replica_share, 0.0)
        self.assertEqual(plan.jain_index, 1.0)
        self.assertEqual(plan.slo_violations, 0)
        self.assertEqual(plan.routes, ())

    def test_plan_is_deterministic_and_json_ready(self):
        p = planner([replica("r0", seeds=[("p", 1024)]),
                     replica("r1")],
                    router_view_refresh_requests=3)
        requests = [request(f"q{i}", arrival=i * 0.1,
                            prefix_id=f"p{i % 3}")
                    for i in range(12)]
        first = p.plan(requests, policy="bounded_affinity")
        second = p.plan(requests, policy="bounded_affinity")
        self.assertEqual(first, second)
        json.dumps(first.to_dict())


class StaleViewTests(unittest.TestCase):
    def stale_planner(self, refresh):
        return planner(
            [replica("r0", capacity=1024, seeds=[("p", 1024)]),
             replica("r1", capacity=1024)],
            router_view_refresh_requests=refresh)

    def test_stale_route_counted_when_believed_prefix_evicted(self):
        requests = [request("q0", prefix_id="c"),
                    request("q1", arrival=10.0, prefix_id="p"),
                    request("q2", arrival=20.0, prefix_id="p")]
        plan = self.stale_planner(100).plan(
            requests, policy="cache_affinity")
        # q0 has no believed holder, lands on r0 by least
        # loaded tie, and evicts p. The view still believes
        # p is on r0, so q1 is a stale route and a miss; it
        # reinserts p, so q2 hits and is not stale.
        self.assertEqual(routed_ids(plan), ["r0", "r0", "r0"])
        self.assertEqual([r.stale_route for r in plan.routes],
                         [False, True, False])
        self.assertEqual(plan.stale_routes, 1)
        self.assertAlmostEqual(plan.stale_route_fraction, 1 / 3)

    def test_fresh_view_has_no_stale_routes(self):
        requests = [request("q0", prefix_id="c"),
                    request("q1", arrival=10.0, prefix_id="p")]
        plan = self.stale_planner(1).plan(
            requests, policy="cache_affinity")
        self.assertEqual(plan.stale_routes, 0)
        # With a fresh view q1 knows p is gone from r0 and
        # falls back to least loaded.
        self.assertEqual(routed_ids(plan), ["r0", "r1"])

    def test_inserted_prefix_invisible_until_refresh(self):
        p = planner(router_view_refresh_requests=100)
        requests = [request("q0"), request("q1", arrival=10.0)]
        plan = p.plan(requests, policy="cache_affinity")
        self.assertEqual(plan.cache_hit_requests, 0)
        fresh = planner().plan(requests, policy="cache_affinity")
        self.assertEqual(fresh.cache_hit_requests, 1)

    def test_partial_stale_route_when_actual_shorter_than_believed(self):
        requests = [request("q0", prefix_id="c"),
                    request("q1", arrival=10.0, prefix_id="p",
                            prefix_tokens=512),
                    request("q2", arrival=20.0, prefix_id="p")]
        plan = self.stale_planner(100).plan(
            requests, policy="cache_affinity")
        self.assertEqual([r.stale_route for r in plan.routes],
                         [False, True, True])
        self.assertEqual(plan.routes[2].skipped_tokens, 512)

    def test_load_only_policies_record_no_stale_routes(self):
        requests = [request("q0", prefix_id="c"),
                    request("q1", arrival=10.0, prefix_id="p")]
        for policy in ("round_robin", "least_loaded"):
            plan = self.stale_planner(100).plan(
                requests, policy=policy)
            self.assertEqual(plan.stale_routes, 0, policy)

    def test_refresh_boundary_takes_new_snapshot(self):
        p = planner(router_view_refresh_requests=2)
        requests = [request("q0"),
                    request("q1", arrival=10.0),
                    request("q2", arrival=20.0)]
        plan = p.plan(requests, policy="cache_affinity")
        # Snapshot before q0 is empty and covers q1; the
        # snapshot before q2 sees p on r0.
        self.assertEqual([r.cache_hit for r in plan.routes],
                         [False, False, True])


class ContractAndChoiceTests(unittest.TestCase):
    def bare_plan(self, **overrides):
        values = dict(
            policy="cache_affinity", requests_routed=10,
            cache_hit_requests=5, prefix_tokens=10000,
            skipped_tokens=5000, hit_token_fraction=0.5,
            prefill_tokens_computed=6000,
            prefix_tokens_recomputed=5000, stale_routes=2,
            stale_route_fraction=0.2, mean_latency_seconds=1.0,
            p95_latency_seconds=2.0, max_latency_seconds=3.0,
            max_replica_share=0.9, jain_index=0.6,
            slo_violations=None, evictions=3)
        values.update(overrides)
        return PrefixRoutingPlan(**values)

    def test_contract_names_every_broken_bound(self):
        contract = PrefixRoutingContract(
            min_hit_token_fraction=0.8,
            max_p95_latency_seconds=0.25,
            max_replica_share=0.5,
            max_stale_route_fraction=0.05)
        report = contract.check(self.bare_plan())
        self.assertFalse(report.passed)
        self.assertEqual(len(report.violations), 4)
        text = " ".join(report.violations)
        for name in ("hit_token_fraction", "p95_latency_seconds",
                     "max_replica_share", "stale_route_fraction"):
            self.assertIn(name, text)

    def test_contract_passes_at_exact_bounds(self):
        contract = PrefixRoutingContract(
            min_hit_token_fraction=0.5,
            max_p95_latency_seconds=2.0,
            max_replica_share=0.9,
            max_stale_route_fraction=0.2)
        report = contract.check(self.bare_plan())
        self.assertTrue(report.passed)
        self.assertEqual(report.violations, ())

    def test_choose_policy_picks_lowest_prefill_among_passing(self):
        p = planner([replica("r0", seeds=[("p", 1024)]),
                     replica("r1")])
        requests = [request(f"q{i}", arrival=i * 10.0)
                    for i in range(4)]
        choice = p.choose_policy(
            requests,
            contract=PrefixRoutingContract(
                max_replica_share=1.0))
        self.assertEqual(choice.policy, "cache_affinity")
        self.assertEqual(set(choice.plans), set(ROUTING_POLICIES))
        self.assertEqual(set(choice.reports),
                         set(ROUTING_POLICIES))

    def test_choose_policy_tie_on_prefill_picks_lower_p95(self):
        p = planner()
        requests = [
            RoutingRequest("q0", 0.0, None, 0, 10000),
            RoutingRequest("q1", 0.0, None, 0, 100),
            RoutingRequest("q2", 0.0, None, 0, 100),
            RoutingRequest("q3", 0.0, None, 0, 100),
        ]
        choice = p.choose_policy(
            requests, policies=("round_robin", "least_loaded"))
        self.assertEqual(
            choice.plans["round_robin"].prefill_tokens_computed,
            choice.plans["least_loaded"].prefill_tokens_computed)
        self.assertLess(
            choice.plans["least_loaded"].p95_latency_seconds,
            choice.plans["round_robin"].p95_latency_seconds)
        self.assertEqual(choice.policy, "least_loaded")

    def test_choose_policy_full_tie_picks_earlier_candidate(self):
        choice = planner().choose_policy(
            [], policies=("least_loaded", "round_robin"))
        self.assertEqual(choice.policy, "least_loaded")
        self.assertEqual(choice.reports, {})

    def test_choose_policy_none_pass_returns_no_policy(self):
        p = planner([replica("r0", seeds=[("p", 1024)]),
                     replica("r1")])
        requests = [request(f"q{i}", arrival=i * 0.01)
                    for i in range(20)]
        choice = p.choose_policy(
            requests,
            contract=PrefixRoutingContract(
                min_hit_token_fraction=1.0,
                max_replica_share=0.5))
        self.assertIsNone(choice.policy)
        self.assertTrue(
            all(not r.passed for r in choice.reports.values()))
        json.dumps(choice.to_dict())

    def test_choose_policy_rejects_bad_candidates(self):
        p = planner()
        with self.assertRaises(ValueError):
            p.choose_policy([], policies=())
        with self.assertRaises(ValueError):
            p.choose_policy(
                [], policies=("round_robin", "round_robin"))
        with self.assertRaises(ValueError):
            p.choose_policy([], policies=("random",))


class ExportAndEvalTests(unittest.TestCase):
    def test_package_exports(self):
        self.assertIs(ExportedPlanner, PrefixRoutingPlanner)
        self.assertIs(ExportedContract, PrefixRoutingContract)
        self.assertIs(ExportedReplica, Replica)
        self.assertIs(ExportedRequest, RoutingRequest)

    def test_eval_qualitative_outcomes(self):
        report = run_prefix_routing_eval(seed=42, per_family=10)
        families = report["families"]
        uniform = families["uniform_prefixes"]
        self.assertAlmostEqual(uniform["cache_affinity_hit"], 1.0)
        self.assertGreater(uniform["cache_affinity_hit"],
                           uniform["round_robin_hit"] + 0.3)
        hot = families["hot_shared_prefix"]
        self.assertGreater(hot["cache_affinity_hit"],
                           hot["bounded_affinity_hit"])
        self.assertGreater(hot["cache_affinity_p95"],
                           5 * hot["bounded_affinity_p95"])
        self.assertEqual(hot["cache_affinity_pass"], 0.0)
        self.assertEqual(hot["bounded_affinity_pass"], 1.0)
        self.assertEqual(hot["chosen_bounded_affinity"], 1.0)
        cold = families["cold_start"]
        # Bounded affinity honestly loses on both hit rate
        # and p95 in the cold start family.
        self.assertGreater(cold["cache_affinity_hit"],
                           cold["bounded_affinity_hit"])
        self.assertLess(cold["cache_affinity_p95"],
                        cold["bounded_affinity_p95"])
        self.assertEqual(cold["chosen_cache_affinity"], 1.0)
        churn = families["small_cache_churn"]
        self.assertEqual(churn["chosen_pass"], 0.0)
        self.assertGreater(churn["cache_affinity_hit"],
                           3 * churn["round_robin_hit"])
        stale = families["stale_routing_view"]
        self.assertGreater(stale["cache_affinity_stale"], 10)
        self.assertEqual(stale["round_robin_stale"], 0.0)
        self.assertGreater(stale["fresh_affinity_hit"],
                           stale["cache_affinity_hit"] + 0.05)
        self.assertEqual(stale["chosen_pass"], 0.0)

    def test_eval_report_format_and_validation(self):
        report = run_prefix_routing_eval(seed=42, per_family=2)
        text = format_report(report)
        for name in ("uniform_prefixes", "hot_shared_prefix",
                     "cold_start", "small_cache_churn",
                     "stale_routing_view"):
            self.assertIn(name, text)
        with self.assertRaises(ValueError):
            run_prefix_routing_eval(per_family=0)


if __name__ == "__main__":
    unittest.main()
