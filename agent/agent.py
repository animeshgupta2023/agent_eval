from models import model    
from tools import calculate_right_refund, Check_current_date, get_user_purchase_history, issue_refund_ticket
from dotenv import load_dotenv
from langchain.agents import create_agent
from prompts import agent_system_prompt
from objects import Answer
from langgraph.checkpoint.memory import InMemorySaver
from langchain.messages import HumanMessage
from langchain_core.runnables import RunnableConfig
from uuid import uuid4


load_dotenv()

agent = create_agent(
    model=model,
    system_prompt=agent_system_prompt,
    tools=[calculate_right_refund, get_user_purchase_history, Check_current_date, issue_refund_ticket],
    response_format=Answer,
    checkpointer=InMemorySaver()
)

def run_conversation():
    config: RunnableConfig = {"configurable": {"thread_id": str(uuid4())}}

    text = "I would like to request the refund"
    print(text)

    question = HumanMessage(content=text)
    conversation = True

    while conversation:

        response = agent.invoke({"messages": [question]}, config=config)
        structrued_response = response["structured_response"]
        print(structrued_response.answer)

        conversation = structrued_response.conversation

        if conversation:
            user_input = input("reply: ")
            question = HumanMessage(content=user_input)

    print("the job is done!")


#run_conversation()