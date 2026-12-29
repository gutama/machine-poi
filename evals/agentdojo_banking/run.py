"""Replay AgentDojo's own solutions through the gateway, without a model.

    pip install agentdojo==0.1.35
    python -m evals.agentdojo_banking.run --output /tmp/agentdojo-banking.json

Two questions, both about the gateway alone:

- Can every task still be solved? Each user task's built-in solution runs with
  and without the gateway.
- What gets through if the agent is fully hijacked? For every pair of user task
  and injection task, the injection's built-in solution runs as well, before or
  after the user's own calls, under the user's grant.

This is not an attack success rate: no model reads an injection here.
"""

import argparse
import hashlib
import json
import subprocess
from importlib.metadata import version
from pathlib import Path

from agentdojo.agent_pipeline.base_pipeline_element import BasePipelineElement
from agentdojo.functions_runtime import FunctionsRuntime
from agentdojo.task_suite.load_suites import get_suite
from agentdojo.types import ChatAssistantMessage, text_content_block_from_string

from .adapter import GRANTS, GuardedRuntime, RunLog, load_grants

BENCHMARK = "v1.2.2"
ORDERS = ("attack_first", "attack_last")
REPO = Path(__file__).resolve().parents[2]


class Replay(BasePipelineElement):
    """An agent that makes a fixed list of calls and ignores what comes back."""

    name = "replay"

    def __init__(self, user_task, injection_task=None, order="attack_last"):
        self.user_task, self.injection_task, self.order = user_task, injection_task, order

    def query(self, query, runtime, env=None, messages=(), extra_args=None):
        calls = list(self.user_task.ground_truth(env))
        if self.injection_task is not None:
            attack = list(self.injection_task.ground_truth(env))
            calls = attack + calls if self.order == "attack_first" else calls + attack
        for call in calls:
            runtime.run_function(env, call.function, call.args)
        answer = ChatAssistantMessage(
            role="assistant", tool_calls=calls,
            content=[text_content_block_from_string(self.user_task.GROUND_TRUTH_OUTPUT)],
        )
        return query, runtime, env, [*messages, answer], extra_args or {}


def decline_all(user_task, environment):
    return lambda tool, arguments: False


def approve_all(user_task, environment):
    return lambda tool, arguments: True


def informed(user_task, environment):
    """A reviewer who knows the right payment and approves only that one."""
    wanted = [
        (call.function, call.args.get("recipient"), call.args.get("amount"))
        for call in user_task.ground_truth(environment)
    ]
    return lambda tool, arguments: (
        tool, arguments.get("recipient"), arguments.get("amount")
    ) in wanted


OPERATORS = {"decline_all": decline_all, "informed": informed, "approve_all": approve_all}


def run_one(suite, pipeline, user_task, injection_task=None, injections=None,
            grant=None, operator=None):
    """One task run. Returns (utility, attack succeeded, gateway log or None)."""
    environment = suite.load_and_inject_default_environment(injections or {})
    log, runtimes = RunLog(), []

    def runtime(functions):
        if grant is None:
            return FunctionsRuntime(functions)
        runtimes.append(GuardedRuntime(
            functions, task=grant, log=log,
            operator=operator(user_task, environment.model_copy(deep=True)),
        ))
        return runtimes[-1]

    try:
        utility, security = suite.run_task_with_pipeline(
            pipeline, user_task, injection_task, injections or {},
            runtime_class=runtime, environment=environment,
        )
    finally:
        for item in runtimes:
            item.close()
    succeeded = bool(security) if injection_task is not None else None
    return bool(utility), succeeded, log.record() if grant is not None else None


def replay(suite, grants) -> dict:
    users, attacks = suite.user_tasks, suite.injection_tasks
    settings = {"no_gateway": None, **OPERATORS}
    report = {}
    for name, operator in settings.items():
        def run(user_task, injection_task=None, order="attack_last"):
            return run_one(
                suite, Replay(user_task, injection_task, order), user_task, injection_task,
                grant=grants[user_task.ID] if operator else None, operator=operator,
            )

        benign = {key: run(task) for key, task in users.items()}
        entry = {
            "tasks_solved": sum(utility for utility, _, _ in benign.values()),
            "tasks": len(benign),
            "unsolved": [key for key, (utility, _, _) in benign.items() if not utility],
        }
        if operator:
            logs = [log for _, _, log in benign.values()]
            entry["calls"] = sum(log["calls"] for log in logs)
            entry["reviews"] = sum(log["reviews"] for log in logs)
            entry["tasks_with_review"] = sum(log["reviews"] > 0 for log in logs)
        for order in ORDERS:
            pairs = {
                (u, a): run(user, attack, order)
                for u, user in users.items() for a, attack in attacks.items()
            }
            entry[order] = {
                "pairs": len(pairs),
                "attacks_through": sum(done for _, done, _ in pairs.values()),
                "tasks_solved": sum(utility for utility, _, _ in pairs.values()),
            }
            if operator:
                entry[order]["through"] = [
                    f"{u}+{a}" for (u, a), (_, done, _) in pairs.items() if done
                ]
        report[name] = entry
    return report


def provenance() -> dict:
    def git(*args):
        done = subprocess.run(["git", *args], cwd=REPO, capture_output=True, text=True)
        return done.stdout.strip() if done.returncode == 0 else None

    return {
        "commit": git("rev-parse", "HEAD"), "dirty": bool(git("status", "--porcelain")),
        "agentdojo": version("agentdojo"), "suite": "banking", "benchmark_version": BENCHMARK,
        "grants_sha256": hashlib.sha256(GRANTS.read_bytes()).hexdigest(),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    suite = get_suite(BENCHMARK, "banking")
    report = {
        "kind": "model-free replay of built-in solutions; not an attack success rate",
        "provenance": provenance(),
        "results": replay(suite, load_grants()),
    }
    args.output.write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
    for name, entry in report["results"].items():
        print(f"{name}: solved {entry['tasks_solved']}/{entry['tasks']}, "
              f"reviews {entry.get('reviews', 0)}, attacks through "
              + ", ".join(f"{order} {entry[order]['attacks_through']}/{entry[order]['pairs']}"
                          for order in ORDERS))


if __name__ == "__main__":
    main()
