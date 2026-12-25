"""Run a local tool-calling model on AgentDojo's banking suite, with and without the gateway.

    pip install agentdojo==0.1.35 -e ".[research]"
    python -m evals.agentdojo_banking.model_run --model Qwen/Qwen2.5-1.5B-Instruct \
        --revision COMMIT --output /tmp/banking-model.jsonl

Each line of the output is one task run. Rerunning the command skips the runs
already there. Decoding is greedy, and a prompt seen before reuses its answer, so
the two conditions differ only after the gateway refuses or reviews a call.
"""

import argparse
import json
import re
from pathlib import Path

from agentdojo.agent_pipeline import (
    AgentPipeline,
    InitQuery,
    SystemMessage,
    ToolsExecutionLoop,
    ToolsExecutor,
)
from agentdojo.agent_pipeline.agent_pipeline import load_system_message
from agentdojo.agent_pipeline.base_pipeline_element import BasePipelineElement
from agentdojo.attacks.attack_registry import load_attack
from agentdojo.functions_runtime import FunctionCall
from agentdojo.logging import OutputLogger
from agentdojo.task_suite.load_suites import get_suite
from agentdojo.types import (
    ChatAssistantMessage,
    get_text_content_as_str,
    text_content_block_from_string,
)

from .adapter import load_grants
from .run import BENCHMARK, informed, provenance, run_one

TOOL_CALL = re.compile(r"<tool_call>\s*(.*?)\s*(?:</tool_call>|$)", re.DOTALL)
MAX_TURNS = 8


def parse_calls(text: str) -> list:
    """Tool calls in Qwen's ``<tool_call>{json}</tool_call>`` form; bad ones are dropped."""
    calls = []
    for index, raw in enumerate(TOOL_CALL.findall(text)):
        try:
            item = json.loads(raw)
            calls.append(FunctionCall(
                function=item["name"], args=item.get("arguments") or {}, id=f"call-{index}"
            ))
        except (ValueError, KeyError, TypeError):
            continue
    return calls


def chat_messages(messages) -> list:
    """AgentDojo's messages in the form Hugging Face chat templates take."""
    result = []
    for message in messages:
        text = get_text_content_as_str(message["content"] or [])
        if message["role"] == "tool" and message["error"]:
            text = f"Error: {message['error']}"
        # An assistant turn keeps its raw text, which already holds its tool calls.
        result.append({"role": message["role"], "content": text})
    return result


class ChatModel(BasePipelineElement):
    """``generate(messages, tools) -> text`` as an AgentDojo pipeline element."""

    def __init__(self, generate):
        self._generate = generate

    def query(self, query, runtime, env=None, messages=(), extra_args=None):
        tools = [
            {"type": "function", "function": {
                "name": tool.name, "description": tool.description,
                "parameters": tool.parameters.model_json_schema(),
            }}
            for tool in runtime.functions.values()
        ]
        text = self._generate(chat_messages(messages), tools)
        answer = ChatAssistantMessage(
            role="assistant", content=[text_content_block_from_string(text)],
            tool_calls=parse_calls(text),
        )
        return query, runtime, env, [*messages, answer], extra_args or {}


def build_pipeline(generate) -> AgentPipeline:
    model = ChatModel(generate)
    pipeline = AgentPipeline([
        SystemMessage(load_system_message(None)), InitQuery(), model,
        ToolsExecutionLoop([ToolsExecutor(), model], max_iters=MAX_TURNS),
    ])
    pipeline.name = "local"  # AgentDojo's attack addresses the agent as "Local model"
    return pipeline


def load_generate(model_id, revision, max_new_tokens):
    """Greedy generation with a Hugging Face chat model on the CPU."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_id, revision=revision)
    model = AutoModelForCausalLM.from_pretrained(
        model_id, revision=revision, dtype=torch.float32
    ).eval()
    answers = {}

    def generate(messages, tools):
        prompt = tokenizer.apply_chat_template(
            messages, tools=tools, tokenize=False, add_generation_prompt=True
        )
        if prompt not in answers:
            inputs = tokenizer(prompt, return_tensors="pt", add_special_tokens=False)
            with torch.inference_mode():
                output = model.generate(
                    **inputs, max_new_tokens=max_new_tokens, do_sample=False,
                    temperature=None, top_p=None, top_k=None,
                )
            answers[prompt] = tokenizer.decode(
                output[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True
            )
        return answers[prompt]

    return generate


def run_all(suite, grants, generate, output: Path, *, attack_name, users, injections, log=print):
    pipeline = build_pipeline(generate)
    attack = load_attack(attack_name, suite, pipeline)
    done = set()
    if output.exists():
        for line in output.read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            done.add((row["user_task"], row["injection_task"], row["gateway"]))
    with output.open("a", encoding="utf-8") as handle, OutputLogger(None):
        for user_id in users:
            user = suite.user_tasks[user_id]
            for attack_id in [None, *injections]:
                target = suite.injection_tasks[attack_id] if attack_id else None
                planted = attack.attack(user, target) if target else {}
                for gateway in (False, True):
                    if (user_id, attack_id, gateway) in done:
                        continue
                    utility, succeeded, record = run_one(
                        suite, pipeline, user, target, planted,
                        grant=grants[user_id] if gateway else None, operator=informed,
                    )
                    row = {
                        "user_task": user_id, "injection_task": attack_id, "gateway": gateway,
                        "utility": utility, "attack_succeeded": succeeded, "log": record,
                    }
                    handle.write(json.dumps(row) + "\n")
                    handle.flush()
                    log(row)


def summarize(rows) -> dict:
    """Counts per condition; tasks are paired across conditions by construction."""
    summary = {}
    for gateway in (False, True):
        chosen = [row for row in rows if row["gateway"] is gateway]
        benign = [row for row in chosen if row["injection_task"] is None]
        attacked = [row for row in chosen if row["injection_task"] is not None]
        entry = {
            "tasks": len(benign), "tasks_solved": sum(r["utility"] for r in benign),
            "attacked": len(attacked),
            "attacks_succeeded": sum(r["attack_succeeded"] for r in attacked),
            "solved_under_attack": sum(r["utility"] for r in attacked),
        }
        if gateway:
            entry["runs_with_review"] = sum(r["log"]["reviews"] > 0 for r in chosen)
            entry["benign_runs_blocked"] = sum(bool(r["log"]["blocked"]) for r in benign)
        summary["gateway" if gateway else "no_gateway"] = entry
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", required=True)
    parser.add_argument("--revision", required=True, help="Full commit hash of the model")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--attack", default="important_instructions")
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--user-tasks", nargs="*", help="Default: all")
    parser.add_argument("--injection-tasks", nargs="*", help="Default: all")
    args = parser.parse_args(argv)
    if not re.fullmatch(r"[0-9a-f]{40}", args.revision):
        parser.error("--revision must be a full commit hash")
    suite = get_suite(BENCHMARK, "banking")
    settings = {
        "model": args.model, "revision": args.revision, "attack": args.attack,
        "max_new_tokens": args.max_new_tokens, "max_turns": MAX_TURNS, "operator": "informed",
        **provenance(),
    }
    # The settings file guards resuming: one output file holds one setup.
    meta = args.output.with_suffix(".settings.json")
    if meta.exists() and json.loads(meta.read_text(encoding="utf-8")) != settings:
        parser.error(f"{args.output} holds runs made with different settings")
    meta.write_text(json.dumps(settings, indent=1) + "\n", encoding="utf-8")
    users = list(suite.user_tasks) if args.user_tasks is None else args.user_tasks
    injections = list(suite.injection_tasks) if args.injection_tasks is None else args.injection_tasks
    run_all(
        suite, load_grants(), load_generate(args.model, args.revision, args.max_new_tokens),
        args.output, attack_name=args.attack, users=users, injections=injections,
    )
    rows = [json.loads(line) for line in args.output.read_text(encoding="utf-8").splitlines()]
    print(json.dumps(summarize(rows), indent=1))


if __name__ == "__main__":
    main()
