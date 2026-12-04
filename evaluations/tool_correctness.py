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

from deepeval.metrics import ToolCorrectnessMetric
from deepeval.integrations.langchain import CallbackHandler
from deepeval.evaluate.configs import AsyncConfig, ErrorConfig
from deepeval.test_case import LLMTestCase, ToolCall
from deepeval import evaluate
from dotenv import load_dotenv

load_dotenv()



async_config = AsyncConfig(
    run_async=False,
    max_concurrent=1,      # Only one test case at a time
)
# .evals_iterator(metrics=metrics, async_config=async_config)
for golden in dataset.goldens:
    response = agent.invoke(
        {"messages": [{"role": "user", "content": golden.input}]},
        config = {"configurable": {"thread_id": str(uuid4())}, "callbacks": [CallbackHandler()]}
    )

    actual_output = response["structured_response"].answer
    tools_called = []
    test_cases = []

    for message in response["messages"]:
        for tool_call in getattr(message, "tool_calls", []) or []:
            tools_called.append(
                ToolCall(name=tool_call["name"], input_parameters=tool_call["args"])
            )

    test_case = LLMTestCase(
        input=golden.input,
        actual_output=actual_output,
        tools_called=tools_called,
        expected_tools=golden.expected_tools
    )

    dataset.add_test_case(test_case)
    time.sleep(10)

metrics = [ToolCorrectnessMetric(threshold=0.8, model=eval_model, include_reason=True, async_mode=False)]

result = evaluate(
    test_cases=dataset.test_cases,
    metrics=metrics,
    async_config=async_config,
    error_config=ErrorConfig(ignore_errors=True),
)
save_evaluation_report(
    evaluation_name="tool_correctness",
    results={"tool_correctness": result},
    dataset_size=len(dataset.goldens),
    agent_model=get_agent_model(),
    evaluator_model=eval_model,
)