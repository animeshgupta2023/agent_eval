import sys
from pathlib import Path
from uuid import uuid4
import time

sys.path.insert(
    0,
    str(Path(__file__).resolve().parents[1] / "agent") 
)

from agent import agent
from dataset import dataset
from model import eval_model
from reporting import get_agent_model, save_evaluation_report

from deepeval.metrics import GEval
from deepeval.integrations.langchain import CallbackHandler
from deepeval.evaluate.configs import AsyncConfig
from deepeval.test_case import LLMTestCase, ToolCall, SingleTurnParams
from deepeval import evaluate
from dotenv import load_dotenv

load_dotenv()



async_config = AsyncConfig(
    run_async=True,
    max_concurrent=1,      # Only one test case at a time
    throttle_value=5,      # Wait 5 seconds between dispatching each case
)
# .evals_iterator(metrics=metrics, async_config=async_config)
for golden in dataset.goldens:
    response = agent.invoke(
        {"messages": [{"role": "user", "content": golden.input}]},
        config = {"configurable": {"thread_id": str(uuid4())}, "callbacks": [CallbackHandler()]}
    )

    actual_output = response["structured_response"].answer

    test_case = LLMTestCase(
        input=golden.input,
        actual_output=actual_output,
        expected_output=golden.expected_output,
    )

    dataset.add_test_case(test_case)
    time.sleep(10)

metrics = [GEval(
    name="Answer Correctness",
    evaluation_params = [
        SingleTurnParams.INPUT,
        SingleTurnParams.ACTUAL_OUTPUT,
        SingleTurnParams.EXPECTED_OUTPUT
    ],
    evaluation_steps=[
        "make sure that the actual output and the expected output have the same logical conclusion"
    ],
    threshold=0.8,
    model=eval_model,
    verbose_mode=True
)]

result = evaluate(test_cases=dataset.test_cases, metrics=metrics, async_config=async_config)
save_evaluation_report(
    evaluation_name="answer_correctness",
    results={"answer_correctness": result},
    dataset_size=len(dataset.goldens),
    agent_model=get_agent_model(),
    evaluator_model=eval_model,
)