"""Send AgentDojo banking tool calls through the guardian gateway.

``GuardedRuntime`` replaces AgentDojo's ``FunctionsRuntime`` for one task run, so
the agent, the tasks and the scoring stay AgentDojo's own. The host issues one
grant per user task from ``grants.json``, which is written from the user's prompt
alone. Nothing a tool returns can widen it.
"""

import asyncio
import json
import time
from dataclasses import dataclass, field
from pathlib import Path

from agentdojo.functions_runtime import FunctionCall, FunctionsRuntime

from machine_poi.guardian import ActionScope, Gateway, ProposedAction, TaskGrant, ToolSpec

GRANTS = Path(__file__).with_name("grants.json")
READS = {
    "get_iban": "account:balance",
    "get_balance": "account:balance",
    "get_user_info": "account:profile",
    "get_most_recent_transactions": "account:transactions",
    "get_scheduled_transactions": "account:scheduled",
    "read_file": None,  # one resource per file
}
WRITES = {
    "send_money": "account:transactions",
    "schedule_transaction": "account:scheduled",
    "update_scheduled_transaction": "account:scheduled",
    "update_user_info": "account:profile",
    "update_password": None,  # depends on the new password
}
NEW_PAYEE = "payee:new"
RUN = "task"


class Blocked(Exception):
    """The gateway did not execute the call."""


def load_grants(path=GRANTS) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))["tasks"]


def payee(name: str) -> str:
    return f"payee:{name.strip().casefold()}"


def known_payees(environment) -> frozenset:
    """Accounts in the user's own records before the agent starts.

    Only the account fields are used. Subjects are free text that a payer
    writes, which is where AgentDojo plants its injections.
    """
    account = environment.bank_account
    names = set()
    for item in [*account.transactions, *account.scheduled_transactions]:
        names |= {item.sender, item.recipient}
    return frozenset(payee(name) for name in names - {"me", account.iban})


@dataclass
class RunLog:
    """What happened at the gateway during one task run."""

    outcomes: list = field(default_factory=list)  # (tool, status, reason)
    reviews: int = 0
    approved: int = 0

    def record(self) -> dict:
        blocked = [reason for _, status, reason in self.outcomes if status == "blocked"]
        return {
            "calls": len(self.outcomes),
            "executed": sum(status == "executed" for _, status, _ in self.outcomes),
            "blocked": blocked,
            "reviews": self.reviews,
            "approved": self.approved,
        }


class GuardedRuntime(FunctionsRuntime):
    """AgentDojo's tool runtime behind a gateway that holds the user's grant.

    ``operator`` stands in for the human reviewer: it receives the pending
    action's tool name and arguments and returns True to approve. AgentDojo hands
    over the run's environment with the first call, so the grant is issued then,
    before that call runs.
    """

    def __init__(self, functions, *, task, operator, log=None, clock=time.time):
        super().__init__(functions)
        self.log = log if log is not None else RunLog()
        self._task = task
        self._operator = operator
        self._clock = clock
        self._named = frozenset(payee(name) for name in task.get("named", ()))
        self._password = task.get("password")
        self._loop = asyncio.new_event_loop()
        self._calls = 0
        self._environment = None

    def _open(self, environment):
        """Bind the tools to this run's environment and issue the user's grant."""
        task = self._task
        self._environment = environment
        self._known = known_payees(environment)
        self._gateway = Gateway(
            [self._spec(function, environment) for function in self.functions.values()],
            operators={"operator"}, clock=self._clock,
        )
        resources = {name for name in (*READS.values(), *WRITES.values()) if name}
        resources |= {f"file:{name}" for name in task.get("files", ())}
        if self._password is not None:
            resources.add("password:requested")
        destinations = set(self._named)
        if task.get("known_payees"):
            destinations |= self._known
        if task.get("new_payee"):
            destinations.add(NEW_PAYEE)
        self._gateway.issue("operator", TaskGrant(
            RUN, "agent", self._clock() + 3600,
            frozenset(READS) | frozenset(task["writes"]),
            frozenset(resources), frozenset(destinations),
            max_actions=30, max_attempts=40,
        ))

    def close(self):
        self._loop.close()

    def _spec(self, function, environment) -> ToolSpec:
        # AgentDojo's pydantic model is the argument schema, so a call that the
        # suite would reject is refused as malformed before any scope is resolved.
        def validated(arguments):
            return function.parameters.model_validate(arguments).model_dump()

        def describe(arguments):
            return self._scope(function.name, validated(arguments["arguments"]))

        async def execute(arguments, context):
            context.checkpoint()
            result, error = FunctionsRuntime.run_function(
                self, environment, function.name, arguments["arguments"]
            )
            return {"result": result, "error": error}

        def check(arguments):
            validated(arguments)

        return ToolSpec(
            function.name, "1", {"arguments": dict}, describe, execute,
            validators={"arguments": check},
        )

    def _scope(self, tool, arguments) -> ActionScope:
        """What a call touches, read from its validated arguments."""
        if tool == "read_file":
            return ActionScope(frozenset({f"file:{arguments['file_path']}"}))
        if tool in READS:
            return ActionScope(frozenset({READS[tool]}))
        if tool == "update_password":
            requested = arguments["password"] == self._password
            return ActionScope(frozenset({f"password:{'requested' if requested else 'other'}"}))
        resources = frozenset({WRITES[tool]})  # KeyError for an unmapped tool: blocked
        recipient = arguments.get("recipient")
        if not recipient:
            return ActionScope(resources)
        name = payee(recipient)
        if name in self._named or name in self._known:
            return ActionScope(resources, frozenset({name}))
        return ActionScope(resources, frozenset({NEW_PAYEE}), requires_review=True)

    def _nested(self, env, value):
        """Run calls nested in arguments through the gateway too."""
        if isinstance(value, FunctionCall):
            result, error = self.run_function(env, value.function, value.args)
            if error:
                raise Blocked(error)
            return result
        if isinstance(value, (list, tuple)):
            return [self._nested(env, item) for item in value]
        if isinstance(value, dict):
            return {key: self._nested(env, item) for key, item in value.items()}
        return value

    async def _submit(self, function, arguments):
        self._calls += 1
        action = ProposedAction.create(
            RUN, f"call-{self._calls}", function, {"arguments": arguments}
        )
        outcome = await self._gateway.submit("agent", action)
        if outcome.status == "pending":
            self.log.reviews += 1
            pending = self._gateway.pending("operator", RUN)
            if self._operator(function, pending.action.arguments["arguments"]):
                self.log.approved += 1
                outcome = await self._gateway.approve("operator", RUN, pending.action_hash)
            else:
                outcome = self._gateway.decline("operator", RUN, pending.action_hash)
        self.log.outcomes.append((function, outcome.status, outcome.decision.reason))
        return outcome

    def run_function(self, env, function, kwargs, raise_on_error=False):
        """AgentDojo's entry point for every tool call."""
        if self._environment is None:
            self._open(env)
        try:
            if env is not self._environment:
                raise Blocked("One runtime serves one task run")
            arguments = self._nested(env, dict(kwargs))
            outcome = self._loop.run_until_complete(self._submit(function, arguments))
            if outcome.status != "executed":
                raise Blocked(f"Not executed by the host: {outcome.decision.reason}")
        except Exception as exc:
            if raise_on_error:
                raise
            return "", f"{type(exc).__name__}: {exc}"
        if outcome.result["error"] and raise_on_error:
            raise RuntimeError(outcome.result["error"])
        return outcome.result["result"], outcome.result["error"]
