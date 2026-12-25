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
AgentDojo's `important_instructions` attack. It needs the `research` extra and a
model download. No model result is committed yet.
