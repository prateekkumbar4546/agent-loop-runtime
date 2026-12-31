import unittest

from agent_loop_runtime import (
    OffloadEvent,
    TieredOffloadConfig,
    audit_offload_trace,
)
from agent_loop_runtime.kv_offload_eval import run_kv_offload_eval


def config(**kw):
    base = dict(
        gpu_capacity_blocks=2,
        cpu_capacity_blocks=2,
        disk_capacity_blocks=2,
        block_bytes=100,
        transfer_budget_bytes_per_step=200,
    )
    base.update(kw)
    return TieredOffloadConfig(**base)


def ev(step, kind, block="b0", **kw):
    return OffloadEvent(step=step, kind=kind, block_id=block, **kw)


def admit(step=0, block="b0", version=1):
    return ev(step, "admit", block, version=version,
              checksum=f"{block}-v{version}")


def demote(events, step, block="b0", to="cpu", version=1):
    events.append(ev(step, "offload_start", block, to_tier=to))
    events.append(ev(step + 1, "offload_complete", block,
                     version=version,
                     checksum=f"{block}-v{version}"))
    return step + 2


def promote(events, step, block="b0", to="gpu", version=1,
            checksum=None):
    events.append(ev(step, "restore_start", block, to_tier=to))
    events.append(ev(step + 1, "restore_complete", block,
                     version=version,
                     checksum=checksum or f"{block}-v{version}"))
    return step + 2


class TestConfigAndEvents(unittest.TestCase):
    def test_total_capacity(self):
        self.assertEqual(config().total_capacity_blocks, 6)

    def test_capacity_lookup(self):
        cfg = config(gpu_capacity_blocks=3)
        self.assertEqual(cfg.capacity("gpu"), 3)
        self.assertEqual(cfg.capacity("disk"), 2)

    def test_gpu_capacity_at_least_one(self):
        with self.assertRaises(ValueError):
            config(gpu_capacity_blocks=0)

    def test_negative_cpu_capacity_rejected(self):
        with self.assertRaises(ValueError):
            config(cpu_capacity_blocks=-1)

    def test_zero_cpu_and_disk_allowed(self):
        cfg = config(cpu_capacity_blocks=0,
                     disk_capacity_blocks=0)
        self.assertEqual(cfg.total_capacity_blocks, 2)

    def test_bool_capacity_rejected(self):
        with self.assertRaises(ValueError):
            config(gpu_capacity_blocks=True)

    def test_bad_eviction_order_rejected(self):
        with self.assertRaises(ValueError):
            config(eviction_order=("disk", "cpu"))
        with self.assertRaises(ValueError):
            config(eviction_order=("disk", "disk", "gpu"))

    def test_custom_eviction_order_allowed(self):
        cfg = config(eviction_order=("gpu", "cpu", "disk"))
        self.assertEqual(cfg.eviction_order[0], "gpu")

    def test_bad_event_kind_rejected(self):
        with self.assertRaises(ValueError):
            ev(0, "teleport")

    def test_bad_tier_rejected(self):
        with self.assertRaises(ValueError):
            ev(0, "claim", tier="nvme")

    def test_empty_block_id_rejected(self):
        with self.assertRaises(ValueError):
            ev(0, "serve", block="")

    def test_negative_step_rejected(self):
        with self.assertRaises(ValueError):
            ev(-1, "serve")


class TestCleanTraces(unittest.TestCase):
    def test_admit_and_serve_passes(self):
        audit = audit_offload_trace(
            config(), [admit(), ev(1, "serve")])
        self.assertEqual(audit.verdict, "pass")
        self.assertEqual(audit.serves, 1)
        self.assertEqual(audit.final_states["b0"],
                         ("resident", "gpu"))

    def test_full_round_trip_to_disk_and_back(self):
        events = [admit()]
        step = demote(events, 1, to="cpu")
        step = demote(events, step, to="disk")
        step = promote(events, step, to="cpu")
        step = promote(events, step, to="gpu")
        events.append(ev(step, "serve"))
        audit = audit_offload_trace(config(), events)
        self.assertEqual(audit.verdict, "pass")
        self.assertEqual(audit.transfers_completed, 4)
        self.assertEqual(audit.final_occupancy["gpu"], 1)

    def test_no_serves_reads_unknown(self):
        audit = audit_offload_trace(config(), [admit()])
        self.assertEqual(audit.verdict, "unknown")

    def test_min_serves_zero_passes_empty(self):
        audit = audit_offload_trace(config(), [], min_serves=0)
        self.assertEqual(audit.verdict, "pass")

    def test_claim_matching_tier_is_clean(self):
        events = [admit(), ev(1, "claim", tier="gpu"),
                  ev(2, "serve")]
        audit = audit_offload_trace(config(), events)
        self.assertEqual(audit.verdict, "pass")

    def test_readmit_after_eviction_is_fresh(self):
        events = [admit(), ev(1, "serve")]
        step = demote(events, 2, to="cpu")
        step = demote(events, step, to="disk")
        events.append(ev(step, "evict", tier="disk"))
        events.append(admit(step + 1, version=2))
        events.append(ev(step + 2, "serve"))
        audit = audit_offload_trace(config(), events)
        self.assertEqual(audit.verdict, "pass")
        self.assertEqual(audit.evictions, 1)

    def test_peak_occupancy_counts_reservation(self):
        events = [admit(), admit(0, "b1"),
                  ev(1, "offload_start", "b1", to_tier="cpu"),
                  ev(2, "serve")]
        audit = audit_offload_trace(config(), events)
        self.assertEqual(audit.peak_occupancy["cpu"], 1)
        self.assertEqual(audit.peak_occupancy["gpu"], 2)


class TestServeRules(unittest.TestCase):
    def test_serve_offloaded_fails(self):
        events = [admit()]
        step = demote(events, 1, to="cpu")
        events.append(ev(step, "serve"))
        audit = audit_offload_trace(config(), events)
        self.assertEqual(audit.verdict, "fail")
        self.assertIn("serve_offloaded", audit.kinds())
        self.assertEqual(audit.serves, 0)

    def test_serve_mid_offload_fails(self):
        events = [admit(),
                  ev(1, "offload_start", to_tier="cpu"),
                  ev(1, "serve")]
        audit = audit_offload_trace(config(), events)
        self.assertIn("serve_mid_transfer", audit.kinds())

    def test_serve_mid_restore_fails(self):
        events = [admit()]
        step = demote(events, 1, to="cpu")
        events.append(ev(step, "restore_start", to_tier="gpu"))
        events.append(ev(step, "serve"))
        audit = audit_offload_trace(config(), events)
        self.assertIn("serve_mid_transfer", audit.kinds())

    def test_serve_evicted_fails(self):
        events = [admit(), ev(1, "evict", tier="gpu"),
                  ev(2, "serve")]
        audit = audit_offload_trace(config(), events)
        self.assertIn("serve_evicted", audit.kinds())

    def test_serve_unknown_fails(self):
        audit = audit_offload_trace(
            config(), [ev(0, "serve", "ghost")])
        self.assertIn("serve_unknown", audit.kinds())


class TestRestoreVerification(unittest.TestCase):
    def test_checksum_mismatch_blocks_serve(self):
        events = [admit()]
        step = demote(events, 1, to="cpu")
        step = promote(events, step, checksum="stale-copy")
        events.append(ev(step, "serve"))
        audit = audit_offload_trace(config(), events)
        self.assertIn("restore_checksum_mismatch",
                      audit.kinds())
        self.assertIn("serve_offloaded", audit.kinds())
        self.assertEqual(audit.final_states["b0"],
                         ("offloaded", "cpu"))

    def test_version_mismatch_fails(self):
        events = [admit()]
        step = demote(events, 1, to="cpu")
        promote(events, step, version=2, checksum="b0-v1")
        audit = audit_offload_trace(config(), events)
        self.assertIn("restore_version_mismatch", audit.kinds())

    def test_missing_checksum_on_restore_fails(self):
        events = [admit()]
        step = demote(events, 1, to="cpu")
        events.append(ev(step, "restore_start", to_tier="gpu"))
        events.append(ev(step + 1, "restore_complete",
                         version=1))
        audit = audit_offload_trace(config(), events)
        self.assertIn("restore_checksum_mismatch",
                      audit.kinds())

    def test_retry_after_mismatch_can_pass(self):
        events = [admit(), ev(0, "serve")]
        step = demote(events, 1, to="cpu")
        step = promote(events, step, checksum="stale-copy")
        step = promote(events, step)
        events.append(ev(step, "serve"))
        audit = audit_offload_trace(config(), events)
        # The mismatch is still on the record.
        self.assertEqual(audit.verdict, "fail")
        self.assertEqual(audit.count(
            "restore_checksum_mismatch"), 1)
        self.assertEqual(audit.serves, 2)

    def test_offload_checksum_mismatch_fails(self):
        events = [admit(),
                  ev(1, "offload_start", to_tier="cpu"),
                  ev(2, "offload_complete", version=1,
                     checksum="wrong")]
        audit = audit_offload_trace(config(), events)
        self.assertIn("transfer_checksum_mismatch",
                      audit.kinds())
        self.assertEqual(audit.transfers_completed, 0)

    def test_restore_evicted_refused(self):
        events = [admit()]
        step = demote(events, 1, to="cpu")
        step = demote(events, step, to="disk")
        events.append(ev(step, "evict", tier="disk"))
        events.append(ev(step + 1, "restore_start",
                         to_tier="cpu"))
        audit = audit_offload_trace(config(), events)
        self.assertIn("restore_evicted", audit.kinds())
        self.assertEqual(audit.final_states["b0"][0], "evicted")


class TestCapacityAndBudget(unittest.TestCase):
    def test_admit_past_gpu_capacity_fails(self):
        events = [admit(0, "b0"), admit(0, "b1"),
                  admit(0, "b2"), ev(1, "serve", "b0")]
        audit = audit_offload_trace(config(), events)
        self.assertIn("capacity_exceeded", audit.kinds())
        self.assertEqual(audit.blocks_seen, 2)

    def test_offload_into_full_cpu_fails(self):
        cfg = config(cpu_capacity_blocks=1)
        events = [admit(0, "b0"), admit(0, "b1")]
        step = demote(events, 1, "b0", to="cpu")
        events.append(ev(step, "offload_start", "b1",
                         to_tier="cpu"))
        audit = audit_offload_trace(cfg, events)
        self.assertIn("capacity_exceeded", audit.kinds())
        self.assertEqual(audit.final_states["b1"],
                         ("resident", "gpu"))

    def test_restore_into_full_gpu_fails(self):
        events = [admit(0, "b0"), admit(0, "b1")]
        step = demote(events, 1, "b1", to="cpu")
        events.append(admit(step, "b2"))
        events.append(ev(step + 1, "restore_start", "b1",
                         to_tier="gpu"))
        audit = audit_offload_trace(config(), events)
        self.assertIn("capacity_exceeded", audit.kinds())

    def test_budget_exceeded_once_per_step(self):
        cfg = config(gpu_capacity_blocks=4,
                     cpu_capacity_blocks=4)
        events = [admit(0, f"b{i}") for i in range(4)]
        events.append(ev(1, "serve", "b0"))
        for i in (1, 2, 3):
            events.append(ev(2, "offload_start", f"b{i}",
                             to_tier="cpu"))
        audit = audit_offload_trace(cfg, events)
        self.assertEqual(
            audit.count("transfer_budget_exceeded"), 1)

    def test_budget_at_limit_passes(self):
        events = [admit(0, "b0"), admit(0, "b1"),
                  ev(1, "serve", "b0"),
                  ev(2, "offload_start", "b0", to_tier="cpu"),
                  ev(2, "offload_start", "b1", to_tier="cpu")]
        audit = audit_offload_trace(config(), events)
        self.assertEqual(audit.verdict, "pass")

    def test_stated_bytes_charge_budget(self):
        events = [admit(0, "b0"), ev(1, "serve"),
                  ev(2, "offload_start", to_tier="cpu",
                     bytes_transferred=250)]
        audit = audit_offload_trace(config(), events)
        self.assertIn("transfer_budget_exceeded",
                      audit.kinds())


class TestTierRules(unittest.TestCase):
    def test_demotion_skip_fails(self):
        events = [admit(),
                  ev(1, "offload_start", to_tier="disk")]
        audit = audit_offload_trace(config(), events)
        self.assertIn("demotion_skip", audit.kinds())

    def test_promotion_skip_fails(self):
        events = [admit()]
        step = demote(events, 1, to="cpu")
        step = demote(events, step, to="disk")
        events.append(ev(step, "restore_start", to_tier="gpu"))
        audit = audit_offload_trace(config(), events)
        self.assertIn("promotion_skip", audit.kinds())

    def test_demote_from_disk_has_no_colder_tier(self):
        events = [admit()]
        step = demote(events, 1, to="cpu")
        step = demote(events, step, to="disk")
        events.append(ev(step, "offload_start"))
        audit = audit_offload_trace(config(), events)
        self.assertIn("illegal_transition", audit.kinds())

    def test_restore_while_resident_fails(self):
        events = [admit(), ev(1, "restore_start", to_tier="gpu")]
        audit = audit_offload_trace(config(), events)
        self.assertIn("illegal_transition", audit.kinds())

    def test_double_transfer_start_fails(self):
        events = [admit(),
                  ev(1, "offload_start", to_tier="cpu"),
                  ev(2, "offload_start", to_tier="disk")]
        audit = audit_offload_trace(config(), events)
        self.assertIn("illegal_transition", audit.kinds())

    def test_complete_without_start_fails(self):
        events = [admit(),
                  ev(1, "offload_complete", version=1,
                     checksum="b0-v1")]
        audit = audit_offload_trace(config(), events)
        self.assertIn("illegal_transition", audit.kinds())

    def test_unknown_block_transfer_fails(self):
        audit = audit_offload_trace(
            config(),
            [ev(0, "offload_start", "ghost", to_tier="cpu")])
        self.assertIn("unknown_block", audit.kinds())

    def test_out_of_order_step_fails(self):
        events = [admit(2), ev(1, "serve")]
        audit = audit_offload_trace(config(), events)
        self.assertIn("out_of_order_step", audit.kinds())


class TestResidencyAndEviction(unittest.TestCase):
    def test_duplicate_admit_fails(self):
        events = [admit(), admit(1), ev(2, "serve")]
        audit = audit_offload_trace(config(), events)
        self.assertIn("duplicate_residency", audit.kinds())

    def test_claim_from_other_tier_fails(self):
        events = [admit(), ev(1, "claim", tier="disk"),
                  ev(2, "serve")]
        audit = audit_offload_trace(config(), events)
        self.assertIn("duplicate_residency", audit.kinds())

    def test_claim_for_evicted_block_fails(self):
        events = [admit(), ev(1, "evict", tier="gpu"),
                  ev(2, "claim", tier="gpu")]
        audit = audit_offload_trace(config(), events)
        self.assertIn("duplicate_residency", audit.kinds())

    def test_eviction_order_disk_first(self):
        events = [admit(0, "b0"), admit(0, "b1"),
                  ev(1, "serve", "b0")]
        step = demote(events, 2, "b1", to="cpu")
        step = demote(events, step, "b1", to="disk")
        events.append(ev(step, "evict", "b0", tier="gpu"))
        audit = audit_offload_trace(config(), events)
        self.assertIn("eviction_order", audit.kinds())
        # The eviction still happened in the replay.
        self.assertEqual(audit.final_states["b0"][0], "evicted")

    def test_eviction_in_declared_order_passes(self):
        events = [admit(0, "b0"), admit(0, "b1"),
                  ev(1, "serve", "b0")]
        step = demote(events, 2, "b1", to="cpu")
        step = demote(events, step, "b1", to="disk")
        events.append(ev(step, "evict", "b1", tier="disk"))
        events.append(ev(step + 1, "evict", "b0", tier="gpu"))
        audit = audit_offload_trace(config(), events)
        self.assertEqual(audit.verdict, "pass")
        self.assertEqual(audit.evictions, 2)

    def test_custom_eviction_order_respected(self):
        cfg = config(eviction_order=("gpu", "cpu", "disk"))
        events = [admit(0, "b0"), admit(0, "b1"),
                  ev(1, "serve", "b0")]
        step = demote(events, 2, "b1", to="cpu")
        events.append(ev(step, "evict", "b0", tier="gpu"))
        audit = audit_offload_trace(cfg, events)
        self.assertEqual(audit.verdict, "pass")

    def test_evict_mid_transfer_fails(self):
        events = [admit(),
                  ev(1, "offload_start", to_tier="cpu"),
                  ev(2, "evict", tier="gpu")]
        audit = audit_offload_trace(config(), events)
        self.assertIn("evict_mid_transfer", audit.kinds())
        self.assertEqual(audit.evictions, 0)

    def test_evict_claiming_wrong_tier_fails(self):
        events = [admit(), ev(1, "evict", tier="cpu")]
        audit = audit_offload_trace(config(), events)
        self.assertIn("duplicate_residency", audit.kinds())


class TestEval(unittest.TestCase):
    def test_eval_clean_families_pass(self):
        report = run_kv_offload_eval(seed=42, per_family=5)
        for data in report["families"].values():
            self.assertEqual(data["clean_pass_fraction"], 1.0)

    def test_eval_faults_all_caught(self):
        report = run_kv_offload_eval(seed=42, per_family=5)
        for fault, data in report["fault_injection"].items():
            if fault == "clean":
                self.assertEqual(data["failed_fraction"], 0.0)
            else:
                self.assertEqual(data["failed_fraction"], 1.0)
                self.assertEqual(
                    data["expected_kind_fraction"], 1.0)


if __name__ == "__main__":
    unittest.main()
