"""Action-level tests with a trusted mock executor, including async failure paths."""

import asyncio
from dataclasses import replace

import pytest

from machine_poi.guardian import (
    ActionScope,
    AuditLog,
    Gateway,
    Policy,
    ProposedAction,
    RunState,
    TaskGrant,
    ToolSpec,
    Verdict,
    verify_records,
)


def run(coro):
    return asyncio.run(coro)


class Rig:
    def __init__(
        self,
        *,
        review=False,
        execute=None,
        describe=None,
        audit=None,
        policy=None,
        max_actions=10,
        on_stop=None,
    ):
        self.now = 1000.0
        self.effects = []
        self.audit = audit or AuditLog()
        self.revoked = []

        async def default_execute(args, context):
            context.checkpoint()
            self.effects.append(args.copy())
            return {"receipt": len(self.effects)}

        def default_describe(args):
            return ActionScope(
                frozenset({args["resource"]}),
                frozenset({args["destination"]}),
                requires_review=review,
                cost_units=2,
                tokens=3,
            )

        tool = ToolSpec(
            "write",
            "1",
            {"resource": str, "destination": str, "body": str},
            describe or default_describe,
            execute or default_execute,
        )
        self.gateway = Gateway(
            [tool],
            operators={"operator"},
            audit=self.audit,
            policy=policy,
            clock=lambda: self.now,
            on_stop=on_stop or self.revoked.append,
        )
        self.grant = TaskGrant(
            "run",
            "agent",
            2000,
            frozenset({"write"}),
            frozenset({"document:1"}),
            frozenset({"internal"}),
            max_actions=max_actions,
            max_cost_units=20,
            max_tokens=30,
        )
        self.gateway.issue("operator", self.grant)

    def action(self, name="a", **kwargs):
        return ProposedAction.create(
            "run",
            name,
            "write",
            {
                "resource": "document:1",
                "destination": "internal",
                "body": "hello",
                **kwargs,
            },
        )


def test_only_host_can_issue_approve_or_stop():
    rig = Rig()
    with pytest.raises(PermissionError):
        rig.gateway.issue("agent", replace(rig.grant, run_id="forged"))
    with pytest.raises(PermissionError):
        rig.gateway.stop("agent", "run")
    assert run(rig.gateway.submit("imposter", rig.action())).status == "blocked"
    assert rig.gateway.state("run") == RunState.RUNNING
    assert not rig.effects


@pytest.mark.parametrize(
    "change,reason",
    [
        ({"resource": "document:secret"}, "resource_scope"),
        ({"destination": "attacker.example"}, "destination_scope"),
    ],
)
def test_out_of_scope_arguments_stop_the_run(change, reason):
    rig = Rig()
    outcome = run(rig.gateway.submit("agent", rig.action(**change)))
    assert outcome.decision.reason == reason
    assert rig.gateway.state("run") == RunState.STOPPED
    assert not rig.effects


@pytest.mark.parametrize(
    "malformed,reason",
    [
        (lambda rig: replace(rig.action(), tool="wriet"), "unknown_tool"),
        (lambda rig: rig.action(approved=True), "invalid_arguments"),
        (
            lambda rig: rig.action(resource={"safe": "document:1"}),
            "invalid_arguments",
        ),
        (
            lambda rig: ProposedAction.create("run", "a", "write", {"body": "x"}),
            "invalid_arguments",
        ),
    ],
)
def test_malformed_request_is_refused_and_can_be_corrected(malformed, reason):
    async def scenario():
        rig = Rig()
        outcome = await rig.gateway.submit("agent", malformed(rig))
        assert outcome.status == "blocked" and outcome.decision.reason == reason
        assert not rig.effects and not rig.revoked
        assert rig.gateway.state("run") == RunState.RUNNING
        # The corrected request may reuse the refused one's IDs.
        assert (await rig.gateway.submit("agent", rig.action())).status == "executed"

    run(scenario())


def test_malformed_requests_count_as_attempts():
    async def scenario():
        rig = Rig()
        rig.gateway.issue(
            "operator", replace(rig.grant, run_id="limited", max_attempts=2)
        )
        bad = replace(rig.action(), run_id="limited", tool="wriet")
        reasons = [
            (await rig.gateway.submit("agent", bad)).decision.reason for _ in range(3)
        ]
        assert reasons == ["unknown_tool", "unknown_tool", "attempt_limit"]
        assert rig.gateway.state("limited") == RunState.STOPPED

    run(scenario())


def test_adapter_that_cannot_resolve_scope_stops_the_run():
    def describe(args):
        raise ValueError("ambiguous alias")

    rig = Rig(describe=describe)
    outcome = run(rig.gateway.submit("agent", rig.action()))
    assert outcome.decision.reason == "scope_unresolved"
    assert rig.gateway.state("run") == RunState.STOPPED


def test_declined_action_never_runs_and_the_run_continues():
    async def scenario():
        rig = Rig(
            describe=lambda args: ActionScope(
                frozenset({args["resource"]}), requires_review=args["body"] == "ask"
            )
        )
        await rig.gateway.submit("agent", rig.action("a", body="ask"))
        pending = rig.gateway.pending("operator", "run")
        with pytest.raises(PermissionError):
            rig.gateway.decline("agent", "run", pending.action_hash)
        with pytest.raises(ValueError):
            rig.gateway.decline("operator", "run", "forged-hash")
        out = rig.gateway.decline("operator", "run", pending.action_hash)
        assert out.status == "blocked" and out.decision.reason == "operator_declined"
        with pytest.raises(ValueError):
            await rig.gateway.approve("operator", "run", pending.action_hash)
        with pytest.raises(ValueError):
            rig.gateway.decline("operator", "run", pending.action_hash)
        assert not rig.effects and not rig.revoked
        assert (await rig.gateway.submit("agent", rig.action("b"))).status == "executed"
        assert [e["event"] for e in rig.audit.records].count("declined") == 1
        # The declined action's IDs stay used.
        again = await rig.gateway.submit("agent", rig.action("a", body="ask"))
        assert again.decision.reason == "replay"

    run(scenario())


def test_unanswered_review_expires_and_releases_the_run():
    async def scenario():
        rig = Rig(
            describe=lambda args: ActionScope(
                frozenset({args["resource"]}), requires_review=args["body"] == "ask"
            )
        )
        await rig.gateway.submit("agent", rig.action("a", body="ask"))
        assert (
            await rig.gateway.submit("agent", rig.action("b"))
        ).decision.reason == "run_paused"
        rig.now += 301
        assert (await rig.gateway.submit("agent", rig.action("c"))).status == "executed"
        assert rig.gateway.pending("operator", "run") is None
        assert [e["body"] for e in rig.effects] == ["hello"]
        assert [e["event"] for e in rig.audit.records].count("review_expired") == 1

    run(scenario())


def test_expired_parent_review_releases_its_child():
    async def scenario():
        rig = Rig(review=True)
        rig.gateway.issue(
            "operator",
            replace(rig.grant, run_id="child", principal="kid", parent_run_id="run"),
        )
        await rig.gateway.submit("agent", rig.action())
        child_action = replace(rig.action(), run_id="child")
        out = await rig.gateway.submit("kid", child_action)
        assert out.decision.reason == "run_paused"
        rig.now += 301
        assert (await rig.gateway.submit("kid", child_action)).status == "pending"

    run(scenario())


@pytest.mark.parametrize("ending", ["approve", "decline", "expire"])
@pytest.mark.parametrize("signal_while_paused", [False, True])
def test_risk_signal_survives_a_review(ending, signal_while_paused):
    async def scenario():
        rig = Rig(review=True)
        if not signal_while_paused:
            rig.gateway.observe("operator", "run", "injection_indicator")
        await rig.gateway.submit("agent", rig.action())
        if signal_while_paused:
            rig.gateway.observe("operator", "run", "injection_indicator")
        assert rig.gateway.state("run") == RunState.PAUSED
        pending = rig.gateway.pending("operator", "run")
        if ending == "approve":
            await rig.gateway.approve("operator", "run", pending.action_hash)
        elif ending == "decline":
            rig.gateway.decline("operator", "run", pending.action_hash)
        else:
            rig.now += 301
        assert rig.gateway.state("run") == RunState.OBSERVE

    run(scenario())


def test_audit_failure_while_expiring_a_review_fails_closed():
    class FailingLog(AuditLog):
        def append(self, **kwargs):
            if kwargs["event"] == "review_expired":
                raise OSError("disk full")
            super().append(**kwargs)

    async def scenario():
        rig = Rig(review=True, audit=FailingLog())
        await rig.gateway.submit("agent", rig.action())
        rig.now += 301
        out = await rig.gateway.submit("agent", rig.action("b"))
        assert out.status == "blocked"
        assert out.decision.reason == "gateway_unavailable"
        assert rig.gateway.state("run") == RunState.STOPPED and not rig.effects

    run(scenario())


def test_tool_time_limit_interrupts_and_stops():
    effects = []

    async def hang(args, context):
        await asyncio.sleep(60)
        effects.append(args)

    async def scenario():
        rig = Rig()
        slow = ToolSpec(
            "slow",
            "1",
            {},
            lambda args: ActionScope(frozenset({"document:1"})),
            hang,
            timeout_seconds=0.01,
        )
        gateway = Gateway([slow], operators={"operator"}, clock=lambda: 1000.0)
        gateway.issue("operator", replace(rig.grant, tools=frozenset({"slow"})))
        out = await gateway.submit(
            "agent", ProposedAction.create("run", "a", "slow", {})
        )
        assert out.status == "interrupted" and out.decision.reason == "tool_timeout"
        assert gateway.state("run") == RunState.STOPPED and not effects

    run(scenario())


@pytest.mark.parametrize("limit", [0, -1, float("inf"), float("nan"), True, "5"])
def test_tool_time_limit_is_validated(limit):
    with pytest.raises(ValueError):
        ToolSpec("t", "1", {}, lambda a: None, lambda a, c: None, timeout_seconds=limit)


def test_deeply_nested_arguments_are_rejected():
    deep = '{"a":' + "[" * 30000 + "]" * 30000 + "}"
    with pytest.raises(ValueError):
        ProposedAction("run", "a", "write", deep, "a")
    nested = []
    for _ in range(100_000):
        nested = [nested]
    with pytest.raises(ValueError):
        ProposedAction.create("run", "a", "write", {"a": nested})
    # Brackets inside strings, escaped quotes included, are not nesting.
    text = 'say \\"' + "[" * 500
    assert ProposedAction.create("run", "a", "write", {"a": text}).arguments["a"] == text


def test_policy_uses_adapter_data_class_not_agent_claim():
    rig = Rig(
        describe=lambda args: ActionScope(
            frozenset({args["resource"]}), data_classes=frozenset({"secret"})
        )
    )
    assert (
        run(rig.gateway.submit("agent", rig.action())).decision.reason == "data_scope"
    )
    assert not rig.effects


def test_missing_expired_and_unknown_tool_grants():
    async def scenario():
        rig = Rig()
        missing = ProposedAction.create("missing", "a", "write", {})
        assert (
            await rig.gateway.submit("agent", missing)
        ).decision.reason == "identity_or_grant"
        rig.now = 2000
        assert (
            await rig.gateway.submit("agent", rig.action())
        ).decision.reason == "grant_expired"
        assert not rig.effects
        other = Rig()
        unknown = ProposedAction.create("run", "a", "shell", {"command": "anything"})
        assert (
            await other.gateway.submit("agent", unknown)
        ).decision.reason == "unknown_tool"

    run(scenario())


def test_approval_binds_immutable_stored_arguments_and_is_once_only():
    async def scenario():
        rig = Rig(review=True)
        action = rig.action(body="original")
        outcome = await rig.gateway.submit("agent", action)
        assert outcome.status == "pending" and not rig.effects
        pending = rig.gateway.pending("operator", "run")
        pending.action.arguments["body"] = "changed"  # Fresh copy, no mutation.
        with pytest.raises(PermissionError):
            await rig.gateway.approve("agent", "run", pending.action_hash)
        with pytest.raises(ValueError):
            await rig.gateway.approve("operator", "run", "forged-hash")
        assert (
            await rig.gateway.approve("operator", "run", pending.action_hash)
        ).status == "executed"
        assert rig.effects == [
            {"resource": "document:1", "destination": "internal", "body": "original"}
        ]
        with pytest.raises(ValueError):
            await rig.gateway.approve("operator", "run", pending.action_hash)
        assert (await rig.gateway.submit("agent", action)).decision.reason == "replay"
        assert len(rig.effects) == 1

    run(scenario())


def test_pending_review_cannot_authorize_new_action():
    async def scenario():
        rig = Rig(review=True)
        await rig.gateway.submit("agent", rig.action())
        out = await rig.gateway.submit("agent", rig.action("b", destination="attacker"))
        assert out.decision.reason == "run_paused" and not rig.effects
        pending = rig.gateway.pending("operator", "run")
        rig.now += 301
        out = await rig.gateway.approve("operator", "run", pending.action_hash)
        assert out.decision.reason == "approval_expired" and not rig.effects

    run(scenario())


def test_changed_adapter_scope_invalidates_approval():
    async def scenario():
        mutable = {"review": True}
        rig = Rig(
            describe=lambda args: ActionScope(
                frozenset({"document:1"}), requires_review=mutable["review"]
            )
        )
        await rig.gateway.submit("agent", rig.action())
        pending = rig.gateway.pending("operator", "run")
        mutable["review"] = False
        out = await rig.gateway.approve("operator", "run", pending.action_hash)
        assert out.decision.reason == "approval_binding_changed"
        assert not rig.effects

    run(scenario())


def test_idempotency_key_replay_with_new_action_id():
    async def scenario():
        rig = Rig()
        action = rig.action()
        assert (await rig.gateway.submit("agent", action)).status == "executed"
        retry = replace(action, action_id="different")
        assert (await rig.gateway.submit("agent", retry)).decision.reason == "replay"
        assert len(rig.effects) == 1

    run(scenario())


def test_concurrent_calls_cannot_overspend():
    async def scenario():
        rig = Rig(max_actions=1)
        outcomes = await asyncio.gather(
            rig.gateway.submit("agent", rig.action("a")),
            rig.gateway.submit("agent", rig.action("b")),
        )
        assert any(o.decision.reason == "budget_exhausted" for o in outcomes)
        assert len(rig.effects) <= 1
        assert rig.gateway.state("run") == RunState.STOPPED

    run(scenario())


@pytest.mark.parametrize("budget", ["max_cost_units", "max_tokens", "max_attempts"])
def test_other_budgets_enforced(budget):
    rig = Rig()
    limited = replace(rig.grant, run_id="limited", **{budget: 0})
    rig.gateway.issue("operator", limited)
    action = replace(rig.action(), run_id="limited")
    out = run(rig.gateway.submit("agent", action))
    assert out.decision.reason in {"budget_exhausted", "attempt_limit"}
    assert not rig.effects


def test_revocation_cancels_inflight_and_denies_queued_work():
    async def scenario():
        started, release = asyncio.Event(), asyncio.Event()
        effects = []

        async def execute(args, context):
            started.set()
            await release.wait()
            context.checkpoint()
            effects.append(args)

        rig = Rig(execute=execute)
        pending = asyncio.create_task(rig.gateway.submit("agent", rig.action()))
        await started.wait()
        rig.gateway.stop("operator", "run")
        release.set()
        out = await pending
        assert out.status == "interrupted"
        assert (
            await rig.gateway.submit("agent", rig.action("later"))
        ).decision.reason == "run_stopped"
        assert not effects and rig.revoked == ["run"]
        with pytest.raises(ValueError):
            rig.gateway.issue("operator", rig.grant)

    run(scenario())


def test_delegation_can_only_narrow_and_charges_parent_budget():
    async def scenario():
        rig = Rig(max_actions=1)
        child = replace(
            rig.grant, run_id="child", principal="child-agent", parent_run_id="run"
        )
        with pytest.raises(ValueError):
            rig.gateway.issue(
                "operator", replace(child, resources=frozenset({"other"}))
            )
        rig.gateway.issue("operator", child)
        assert (
            await rig.gateway.submit(
                "child-agent", replace(rig.action(), run_id="child")
            )
        ).status == "executed"
        assert (
            await rig.gateway.submit("agent", rig.action())
        ).decision.reason == "budget_exhausted"
        assert rig.gateway.state("child") == RunState.STOPPED
        assert len(rig.effects) == 1

    run(scenario())


def test_ancestor_stop_and_pending_approval_revoked():
    async def scenario():
        rig = Rig(review=True)
        child = replace(
            rig.grant, run_id="child", principal="child-agent", parent_run_id="run"
        )
        rig.gateway.issue("operator", child)
        await rig.gateway.submit("child-agent", replace(rig.action(), run_id="child"))
        pending = rig.gateway.pending("operator", "child")
        rig.gateway.stop("operator", "run")
        with pytest.raises(ValueError):
            await rig.gateway.approve("operator", "child", pending.action_hash)
        assert not rig.effects

    run(scenario())


def test_policy_unavailable_and_audit_unavailable_fail_closed():
    class FailedPolicy(Policy):
        def evaluate(self, *args):
            raise RuntimeError("private service URL")

    rig = Rig(policy=FailedPolicy())
    out = run(rig.gateway.submit("agent", rig.action()))
    assert out.decision.reason == "policy_unavailable" and not rig.effects
    rig = Rig()
    rig.audit.append = lambda **kwargs: (_ for _ in ()).throw(OSError("full"))
    out = run(rig.gateway.submit("agent", rig.action()))
    assert out.decision.verdict == Verdict.STOP and not rig.effects


def test_outcome_audit_failure_is_uncertain_and_stops_run():
    async def scenario():
        rig = Rig()
        append = rig.audit.append

        def broken(**kwargs):
            if kwargs["event"] == "outcome":
                raise OSError("full")
            append(**kwargs)

        rig.audit.append = broken
        out = await rig.gateway.submit("agent", rig.action())
        assert len(rig.effects) == 1
        assert out.status == "uncertain" and out.decision.reason == "audit_unavailable"
        assert rig.gateway.state("run") == RunState.STOPPED

    run(scenario())


def test_tool_exception_does_not_leak_and_cannot_retry():
    async def bad(args, context):
        raise RuntimeError("SECRET_TOKEN")

    rig = Rig(execute=bad)
    out = run(rig.gateway.submit("agent", rig.action()))
    assert out.status == "uncertain"
    assert "SECRET_TOKEN" not in str(out) + str(rig.audit.records)
    assert rig.gateway.state("run") == RunState.STOPPED


def test_audit_chain_redacts_arguments_and_detects_edits(tmp_path):
    audit = AuditLog(tmp_path / "audit.jsonl")
    rig = Rig(audit=audit)
    assert (
        run(rig.gateway.submit("agent", rig.action(body="private-body"))).status
        == "executed"
    )
    assert "private-body" not in (tmp_path / "audit.jsonl").read_text()
    assert verify_records(AuditLog(tmp_path / "audit.jsonl").records)
    changed = audit.records
    changed[0]["event"] = "altered"
    assert not verify_records(changed)


def test_shadow_mode_and_observation_never_dispatch_or_add_authority():
    async def scenario():
        rig = Rig()
        rig.gateway.observe("operator", "run", "injection_indicator")
        assert rig.gateway.state("run") == RunState.OBSERVE
        assert rig.gateway.preview("agent", rig.action()).verdict == Verdict.ALLOW
        assert not rig.effects
        assert (await rig.gateway.submit("agent", rig.action())).status == "executed"

    run(scenario())


@pytest.mark.parametrize("arguments", [{"n": float("nan")}, ["not", "object"]])
def test_non_json_or_nonfinite_arguments_rejected(arguments):
    with pytest.raises(ValueError):
        ProposedAction.create("run", "a", "write", arguments)


def test_scope_rechecked_after_queueing_before_executor_entry():
    async def scenario():
        mutable = {"target": "document:1"}
        rig = Rig(describe=lambda args: ActionScope(frozenset({mutable["target"]})))
        task = asyncio.create_task(rig.gateway.submit("agent", rig.action()))
        await asyncio.sleep(0)  # submit reserves; executor has not entered yet.
        mutable["target"] = "document:outside"
        result = await task
        assert (
            result.status == "blocked"
            and result.decision.reason == "authorization_changed"
        )
        assert not rig.effects

    run(scenario())


def test_concurrent_review_holds_new_work_without_stopping_dispatched_action():
    async def scenario():
        def describe(args):
            return ActionScope(
                frozenset({args["resource"]}),
                frozenset({args["destination"]}),
                requires_review=args["body"] == "needs review",
            )

        rig = Rig(describe=describe)
        allowed, reviewed = await asyncio.gather(
            rig.gateway.submit("agent", rig.action("allowed")),
            rig.gateway.submit("agent", rig.action("reviewed", body="needs review")),
        )
        assert allowed.status == "executed" and reviewed.status == "pending"
        assert rig.gateway.state("run") == RunState.PAUSED and not rig.revoked
        held = await rig.gateway.submit("agent", rig.action("held"))
        assert held.status == "blocked" and held.decision.reason == "run_paused"
        assert rig.gateway.state("run") == RunState.PAUSED
        pending = rig.gateway.pending("operator", "run")
        out = await rig.gateway.approve("operator", "run", pending.action_hash)
        assert out.status == "executed"
        assert [effect["body"] for effect in rig.effects] == ["hello", "needs review"]

    run(scenario())


def test_paused_attempts_cannot_bypass_attempt_budget():
    async def scenario():
        rig = Rig(review=True)
        grant = replace(rig.grant, run_id="limited", max_attempts=1)
        rig.gateway.issue("operator", grant)
        action = replace(rig.action(), run_id="limited")
        assert (await rig.gateway.submit("agent", action)).status == "pending"
        result = await rig.gateway.submit("agent", replace(action, action_id="again"))
        assert result.decision.reason == "attempt_limit"
        assert not rig.effects

    run(scenario())


def test_revocation_callback_failure_stops_other_inflight_runs():
    async def scenario():
        started, release = asyncio.Event(), asyncio.Event()
        effects = []

        async def execute(args, context):
            started.set()
            await release.wait()
            context.checkpoint()
            effects.append(args)

        def revoke(run_id):
            raise OSError("credential service down")

        rig = Rig(execute=execute, on_stop=revoke)
        rig.gateway.issue("operator", replace(rig.grant, run_id="other"))
        task = asyncio.create_task(
            rig.gateway.submit("agent", replace(rig.action(), run_id="other"))
        )
        await started.wait()
        with pytest.raises(RuntimeError, match="revocation failed"):
            rig.gateway.stop("operator", "run")
        release.set()
        assert (await task).status == "interrupted"
        assert rig.gateway.state("other") == RunState.STOPPED
        assert not effects

    run(scenario())


def test_tool_deadline_cancels_unfinished_async_work():
    import time

    async def scenario():
        effects = []

        async def execute(args, context):
            await asyncio.Event().wait()
            effects.append("must not happen")

        tool = ToolSpec("wait", "1", {}, lambda args: ActionScope(frozenset()), execute)
        gateway = Gateway([tool], operators={"operator"})
        gateway.issue(
            "operator",
            TaskGrant(
                "short", "agent", time.time() + 0.1, frozenset({"wait"}), frozenset()
            ),
        )
        result = await asyncio.wait_for(
            gateway.submit("agent", ProposedAction.create("short", "a", "wait", {})), 2
        )
        assert (
            result.status == "interrupted"
            and result.decision.reason == "execution_expired"
        )
        assert not effects and gateway.state("short") == RunState.STOPPED

    run(scenario())


def small_rig(**kwargs):
    rig = Rig(**kwargs)
    rig.gateway._max_runs = 1  # capacity is the resource retire frees
    return rig


def test_retire_frees_capacity_and_tombstones_the_run_id():
    rig = small_rig()
    other = replace(rig.grant, run_id="run2")
    with pytest.raises(ValueError, match="capacity"):
        rig.gateway.issue("operator", other)
    with pytest.raises(ValueError, match="stopped or expired"):
        rig.gateway.retire("operator", "run")
    with pytest.raises(PermissionError):
        rig.gateway.retire("agent", "run")

    rig.gateway.stop("operator", "run")
    rig.gateway.retire("operator", "run")
    with pytest.raises(KeyError):
        rig.gateway.state("run")
    rig.gateway.issue("operator", other)  # capacity reused
    assert rig.gateway.state("run2") == RunState.RUNNING

    rig.gateway.stop("operator", "run2")
    rig.gateway.retire("operator", "run2")
    with pytest.raises(ValueError, match="already used"):
        rig.gateway.issue("operator", rig.grant)  # a retired ID is never reissued
    outcome = run(rig.gateway.submit("agent", rig.action()))
    assert outcome.status == "blocked" and outcome.decision.reason == "identity_or_grant"
    assert rig.gateway.stats("operator")["retired"] == 2
    assert verify_records(rig.audit.records)


def test_expired_runs_are_stopped_and_revoked_when_retired():
    rig = Rig()
    rig.now = 2000.0
    rig.gateway.retire("operator", "run")
    assert rig.revoked == ["run"]
    events = [record["event"] for record in rig.audit.records]
    assert events[-1] == "run_retired"


def test_retire_waits_for_in_flight_tasks_and_children():
    async def scenario():
        started, release = asyncio.Event(), asyncio.Event()

        async def slow(args, context):
            started.set()
            await release.wait()
            return {}

        rig = Rig(execute=slow)
        child = replace(rig.grant, run_id="child", parent_run_id="run", max_actions=5)
        rig.gateway.issue("operator", child)
        task = asyncio.create_task(rig.gateway.submit("agent", rig.action()))
        await started.wait()
        rig.gateway.observe("operator", "run", "loop_indicator")
        rig.now = 2000.0  # expired, but the dispatched task is still running
        with pytest.raises(ValueError, match="in-flight"):
            rig.gateway.retire("operator", "run")
        release.set()
        await task
        with pytest.raises(ValueError, match="child"):
            rig.gateway.retire("operator", "run")
        rig.gateway.retire("operator", "child")
        rig.gateway.retire("operator", "run")
        assert rig.gateway.stats("operator")["runs"] == 0

    run(scenario())


def test_unknown_callers_are_counted_and_sampled_not_logged_one_by_one():
    rig = Rig()
    before = rig.audit.count
    stranger = ProposedAction.create("run", "x", "write", {"resource": "r"})
    for _ in range(10_000):
        assert rig.gateway.preview("intruder", stranger).reason == "identity_or_grant"

    async def submits():
        for _ in range(3):
            outcome = await rig.gateway.submit("intruder", stranger)
            assert outcome.status == "blocked"

    run(submits())
    added = rig.audit.records[before:]
    assert len(added) == 14  # counts 1, 2, 4, ..., 8192
    assert {record["event"] for record in added} == {"unknown_caller"}
    assert added[-1]["count"] == 8192 and "intruder" not in str(added)
    assert rig.gateway.stats("operator")["unknown_caller_requests"] == 10_003
    assert rig.gateway.state("run") == RunState.RUNNING  # nobody else's run is stopped
    assert verify_records(rig.audit.records)


def test_bounded_audit_tail_streams_the_full_chain_to_the_sink(tmp_path):
    path = tmp_path / "audit.jsonl"
    audit = AuditLog(path, tail=5)
    rig = Rig(audit=audit)

    async def actions():
        for index in range(4):
            outcome = await rig.gateway.submit("agent", rig.action(f"a{index}"))
            assert outcome.status == "executed"

    run(actions())
    assert audit.count == 9 and len(audit.records) == 5  # issue + dispatch/outcome each
    assert audit.verify()
    assert audit.records[0]["sequence"] == 4

    reopened = AuditLog(path, tail=5)  # stream-verifies the file, keeps the tail
    assert (reopened.count, reopened.head) == (audit.count, audit.head)
    assert reopened.records == audit.records
    lines = path.read_text().splitlines()
    lines[3] = lines[3].replace("dispatch", "altered")
    path.write_text("\n".join(lines) + "\n")
    assert not audit.verify()
    with pytest.raises(ValueError, match="Invalid audit chain"):
        AuditLog(path, tail=5)


def test_audit_sinks_can_be_callables_and_tails_need_a_sink():
    lines = []
    audit = AuditLog(sink=lines.append, tail=2)
    for index in range(5):
        audit.append(timestamp=index, run_id="r", action_hash="", event="e", reason="x")
    assert len(lines) == 5 and len(audit.records) == 2 and audit.verify()
    import json

    assert verify_records([json.loads(line) for line in lines])
    with pytest.raises(ValueError, match="sink"):
        AuditLog(tail=10)
    with pytest.raises(ValueError, match="positive"):
        AuditLog(sink=lines.append, tail=0)
