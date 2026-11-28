# Agent Eval

A LangChain-based customer-support agent that handles refund requests, plus a
DeepEval suite for checking the agent's behavior.

The agent uses in-memory sample purchase data. Refund tickets are simulated;
the project does not connect to a payment provider or issue real refunds.

## Requirements

- Python 3.14 or newer
- [uv](https://docs.astral.sh/uv/)
- A Google Gemini API key

## Setup

Install the project and its locked dependencies:

```powershell
uv sync
```

Create a `.env` file in the repository root and add your Gemini API key:

```dotenv
GEMINI_API_KEY=your_api_key
```

The agent model is configured in `agent/models.py`; the evaluator model is
configured separately in `evaluations/model.py`. The LangChain provider string
used by the agent is not automatically a DeepEval model configuration. If
DeepEval treats the evaluator as OpenAI or asks for `OPENAI_API_KEY`, configure
it explicitly with DeepEval's Gemini model instead:

```python
import os

from deepeval.models import GeminiModel
from dotenv import load_dotenv

load_dotenv()
eval_model = GeminiModel(
    model="gemma-4-31b-it",
    api_key=os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY"),
)
```

Keep `.env` private; it is ignored by Git.

## Run the agent

From the repository root, start the interactive refund conversation:

```powershell
uv run python -c "import sys; sys.path.insert(0, 'agent'); from agent import run_conversation; run_conversation()"
```

The agent asks for details as needed, looks up the customer's purchases,
checks the refund window, calculates eligible amounts, and simulates issuing a
refund ticket.

## Run evaluations

The test cases are defined in `evaluations/dataset.py`. Each case includes a
user request, expected response, and expected tool calls.

Run the combined suite:

```powershell
uv run python .\evaluations\eval_all.py
```

The combined suite applies four trace metrics (task completion, step
efficiency, plan quality, and plan adherence), then three single-turn metrics
(argument correctness, tool correctness, and answer correctness). Individual
metric scripts are also available:

| Script | Metric |
| --- | --- |
| `evaluations\task_completion.py` | Task completion |
| `evaluations\step_efficiency.py` | Step efficiency |
| `evaluations\plan_quality.py` | Plan quality |
| `evaluations\plan_adherence.py` | Plan adherence |
| `evaluations\argument_correctness.py` | Tool argument correctness |
| `evaluations\tool_correctness.py` | Tool selection correctness |
| `evaluations\answer_correctness.py` | Answer correctness |

For example, run one metric with:

```powershell
uv run python .\evaluations\task_completion.py
```

## Gemini free-tier limits

The evaluation scripts make Gemini calls both for the agent and for the
evaluation metrics. Running synchronously prevents concurrent evaluation, but
does not reduce the total number of requests or input tokens. The combined
suite evaluates seven metrics across the dataset, so it can take a long time
and hit free-tier rate limits. Start with an individual metric or a smaller
dataset when developing. `eval_all.py` currently disables DeepEval's cache,
so rerunning it makes fresh evaluation calls.

## Latest evaluation run

The run observed on 2026-11-28 was interrupted before completion, so it
produced no final metric scores. At 14% progress, Gemini returned
`429 RESOURCE_EXHAUSTED` errors for the free-tier limits of 15 requests per
minute and 250,000 input tokens per minute. There were also intermittent
`503 UNAVAILABLE` responses. Some requests succeeded after retries, but the
run ended with `KeyboardInterrupt` while waiting for a response.