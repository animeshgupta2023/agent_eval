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
from reporting import consume_evaluation_iterator, get_agent_model, save_evaluation_report

from deepeval.metrics import StepEfficiencyMetric
from deepeval.integrations.langchain import CallbackHandler
from deepeval.evaluate.configs import AsyncConfig, ErrorConfig



async_config = AsyncConfig(
    run_async=False,
    max_concurrent=1,      # Only one test case at a time
)

metrics = [StepEfficiencyMetric(threshold=0.8, model=eval_model, include_reason=True, async_mode=False)]

def run_agent_for_golden(golden):
    response = agent.invoke(
        {"messages": [{"role": "user", "content": golden.input}]},
        config = {"configurable": {"thread_id": str(uuid4())}, "callbacks": [CallbackHandler()]}
    )
    time.sleep(10)


result = consume_evaluation_iterator(
    dataset.evals_iterator(
        metrics=metrics,
        async_config=async_config,
        error_config=ErrorConfig(ignore_errors=True),
    ),
    run_agent_for_golden,
)
save_evaluation_report(
    evaluation_name="step_efficiency",
    results={"step_efficiency": result},
    dataset_size=len(dataset.goldens),
    agent_model=get_agent_model(),
    evaluator_model=eval_model,
)