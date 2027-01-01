#!/usr/bin/env python3
"""Pipeline parallel schedule example.

Four stages stream eight microbatches under GPipe and
1F1B. Both finish together in this uniform shape, but
GPipe holds every microbatch activation on every stage
while 1F1B caps the early stages, and the contract picks
the cheaper peak. A second trace shows what the audit
names when a GPipe trace is graded as 1F1B.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from agent_loop_runtime.pipeline_schedule import (
    PipelineContract,
    PipelineEvent,
    PipelinePlanner,
    PipelineRequest,
    audit_pipeline_trace,
)


def main() -> int:
    request = PipelineRequest(
        stages=4,
        microbatches=8,
        forward_seconds=1.0,
        backward_seconds=2.0,
        activation_bytes_per_microbatch=64 * 1024 * 1024,
    )
    planner = PipelinePlanner(request)
    contract = PipelineContract(
        max_bubble_fraction=0.30, max_peak_inflight=8)
    choice = planner.compare(contract)
    for report in choice.reports:
        plan = report.plan
        print(f"{plan.policy}: makespan "
              f"{plan.makespan_seconds:.1f}s, bubble "
              f"{plan.bubble_fraction:.4f}, peak in flight "
              f"{plan.peak_inflight}, total peak activation "
              f"{plan.total_peak_activation_bytes} bytes, "
              f"passes {report.passes}")
    print(f"chosen: {choice.chosen}")

    gpipe = planner.plan("gpipe")
    events = [PipelineEvent(t.stage, t.microbatch, t.kind,
                            t.start, t.end) for t in gpipe.tasks]
    audit = audit_pipeline_trace(
        request, events, policy="one_f_one_b")
    print(f"GPipe trace graded as 1F1B: {audit.verdict}")
    for finding in audit.findings:
        print(f"  stage {finding.stage} {finding.kind}: "
              f"{finding.detail}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
