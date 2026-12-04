# Refund Support Agent

A Python demo of a tool-using customer-support agent and an evaluation suite.
The agent handles refund requests against synthetic purchase records, while
DeepEval metrics assess its task completion, planning, tool use, and responses.

> **Demo data:** The agent uses synthetic purchase records and simulates ticket
> issuance; it does not initiate real refunds.

## What it demonstrates

- A Gemini-backed LangChain agent that calls tools to look up purchase
  history, check the current date, calculate a requested refund amount, and
  simulate issuing a ticket.
- Structured agent responses and conversation state.
- Seven synthetic evaluation cases covering refund eligibility, requested
  items, invalid customers, and information-only requests.
- A DeepEval suite with seven metrics:
  task completion, plan quality, plan adherence, step efficiency, argument
  correctness, tool correctness, and answer correctness.
- Per-run evaluation reports with per-case results and model/configuration
  metadata.

## Technology

- Python 3.14+
- LangChain and LangGraph
- Google Gemini
- DeepEval
- [uv](https://docs.astral.sh/uv/) for dependency management

## Project structure

```text
agent/
  agent.py       Agent setup and interactive conversation
  prompts.py     Refund-support instructions
  tools.py       Purchase lookup and simulated refund tools
  data.py        Synthetic purchase records
  objects.py     Structured response models
evaluations/
  dataset.py     Golden evaluation cases
  model.py       DeepEval evaluator model
  eval_all.py    Combined evaluation entry point
  reporting.py   JSON reports and CSV summary
  *.py           Individual metric entry points
```

## Setup

Install the locked dependencies from the repository root:

```powershell
uv sync
```

Create a `.env` file in the repository root:

```dotenv
GEMINI_API_KEY=your_api_key
```

The agent and evaluator models are configured separately in
`agent/models.py` and `evaluations/model.py`. Keep `.env` private; it is
excluded from Git.

## Run the agent

From the repository root:

```powershell
uv run python -c "import sys; sys.path.insert(0, 'agent'); from agent import run_conversation; run_conversation()"
```

## Run evaluations

Run all seven metrics:

```powershell
uv run python .\evaluations\eval_all.py
```

Or run a single metric:

| Script | Evaluation |
| --- | --- |
| `evaluations\task_completion.py` | Task completion |
| `evaluations\plan_quality.py` | Plan quality |
| `evaluations\plan_adherence.py` | Plan adherence |
| `evaluations\step_efficiency.py` | Step efficiency |
| `evaluations\argument_correctness.py` | Tool argument correctness |
| `evaluations\tool_correctness.py` | Tool selection correctness |
| `evaluations\answer_correctness.py` | Answer correctness |

For example:

```powershell
uv run python .\evaluations\plan_adherence.py
```

Evaluation runs make Gemini requests for both agent responses and metric
judgments; evaluation usage depends on the selected model and dataset size.

## Evaluation reports

Completed runs write a detailed JSON report to
`evaluations\results\<evaluation-name>\` and append aggregate metric rows to
`evaluations\results\summary.csv`. Reports include scores, thresholds,
per-case outcomes, metric reasons, model names, Python and DeepEval versions,
and SHA-256 hashes of project source files. API keys and raw conversation
inputs/outputs are not stored; metric reasons may still refer to case content.

Some individual scripts record metric request failures in the report and
continue with other cases. Review `error_cases` before interpreting or sharing
a pass rate. The results directory is ignored by Git; copy reports to a
separate location if you want to retain them with portfolio materials.