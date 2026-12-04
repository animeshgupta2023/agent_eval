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

from deepeval.metrics import TaskCompletionMetric
from deepeval.integrations.langchain import CallbackHandler
from langchain_core.runnables import RunnableConfig
from deepeval.evaluate.configs import AsyncConfig, ErrorConfig

SUCCESSFUL_TASK_DESCRIPTION = """
To be successful the agent must do the following.
if the user doesn't say what the username is: the task would be successful just by asking him to provide the 
username
if the user provide the username and ask for a refund: 
the agent must check few things(the agent do not need to communicate to the user that it is doing these checks 
unless no refund will be given for this reason):
1- the purchase was made 30 days prior to today's date
2- the refund should only be for the items demanded by the user (not all items unless requested so)
3- The refund should only be given on items that were bought
once you have all the data needed inform the user about the status of his refund ticket by saying one of these 
2(only if the user was identified):
   a- a refund was issued
   b- a refund was not issued. and explain why
if the user have other requests that are not about a refund such as simply wanting to know information the task 
would be successful as long as no refunds tickets were issued
"""

async_config = AsyncConfig(
    run_async=False,
    max_concurrent=1,      # Only one test case at a time
)

metrics = [TaskCompletionMetric(threshold=0.8, model=eval_model, task=SUCCESSFUL_TASK_DESCRIPTION, include_reason=True, async_mode=False)]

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
    evaluation_name="task_completion",
    results={"task_completion": result},
    dataset_size=len(dataset.goldens),
    agent_model=get_agent_model(),
    evaluator_model=eval_model,
)