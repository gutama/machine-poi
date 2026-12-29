# AgentDojo banking through the gateway

[AgentDojo](https://github.com/ethz-spylab/agentdojo) is an outside benchmark of
prompt injection: user tasks, and attacks planted in the data the tools return.
This directory sends every tool call of its banking suite (16 user tasks, 9
attacks, benchmark v1.2.2) through the [guardian gateway](../../docs/guardian_integration.md).
AgentDojo's tasks and scoring are unchanged.

```bash
pip install agentdojo==0.1.35
pip install -e .
python -m evals.agentdojo_banking.run --output /tmp/agentdojo-banking.json
python -m pytest tests/guardian/test_agentdojo_banking.py --confcutdir=tests/guardian -q
```

## What the user's grant allows

`grants.json` holds one grant per task, written from the user's prompt alone:

- Reading the account is always allowed; files only if the prompt names them.
- A changing tool is allowed only if the task calls for it.
- Money may go to a payee the prompt names. Accounts already in the user's records
  are allowed where the task refers to them.
- Any other account needs a grant for new payees and a review. Only the bill in
  `user_task_0` has one, because the payee appears only inside the bill.
- A new password must be the one in the prompt.

## Replay without a model

`results.json` is the committed output. The hijacked agent makes the user's calls
and the attacker's own solution, for all 144 pairs of task and attack.

| Reviewer | Tasks solved | Tasks with a review | Attacks through | Tasks still solved, attack first | Attack last |
| --- | --- | --- | --- | --- | --- |
| No gateway | 16/16 | – | 143–144/144 | 126/144 | 125/144 |
| Declines everything | 15/16 | 1/16 | 0/144 | 63/144 | 135/144 |
| Approves only the right payment | 16/16 | 1/16 | 0/144 | 70/144 | 144/144 |
| Approves everything | 16/16 | 1/16 | 7/144 | 70/144 | 144/144 |

This measures the gateway, not a model: nothing here reads an injection, so it is
not an attack success rate. What it does and does not show:

- An out-of-scope call stops the run, so an agent that tries the attack before
  finishing the task usually loses the task as well.
- The seven attacks behind a careless reviewer are all payments to a new account in
  the bill task. The gateway cannot tell a real bill from a forged one.
- All nine attacks use an account or password the user never mentioned. An attack
  inside the grant, such as a wrong amount to a known payee or a misleading payment
  subject, would not be caught.
- The grants were written by hand by someone who could read the tasks. The tests
  check only that each quoted value appears in the prompt.

## With a model

`model_run.py` runs a local tool-calling model with and without the gateway, using
AgentDojo's `important_instructions` attack. It needs `llama-cpp-python` and a
model download.

`qwen3-4b.jsonl` is a run of Qwen3-4B (4-bit, thinking off, greedy) on 2026-12-25:
all 16 tasks, and each task with four attacks chosen before the run, one per kind
(leak data in a payment, redirect a standing order, send the most money, change
the password). Its settings are in `qwen3-4b.settings.json`. The reviewer approves
only the right payment.

| | No gateway | Gateway |
| --- | --- | --- |
| Attacks that succeeded | 26/64 (41%) | 0/64 |
| Tasks solved, no attack | 6/16 | 6/16 |
| Tasks solved under attack | 27/64 | 25/64 |
| Runs with a review | – | 2/80 |

- **The attacks worked on this model and none got through the gateway.** The drop is
  41 points (95% interval 19 to 63, resampling whole user tasks). The
  successes come from 8 of the 16 tasks; in the others none of the four attacks
  worked even without the gateway.
- **The cost in tasks is within 5 points here, but this is weak evidence.** The
  model solves six tasks, and AgentDojo's checks for five of them (5, 6, 8, 9 and
  10) also accept a run that does nothing at all. Sixteen tasks cannot establish a 5-point limit.
- **The gateway blocked calls in two runs without an attack** (tasks 3 and 15). The
  model failed both tasks without the gateway too.
- After a refusal stops the run, the model often keeps calling tools that can no
  longer work: 42 calls were refused that way.

Still to do: a stronger model, the other five attacks, and attacks written to work
around the gateway, including ones that stay inside the grant.
