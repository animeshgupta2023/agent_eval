from deepeval.dataset import EvaluationDataset, Golden
from deepeval.test_case import ToolCall

dataset = EvaluationDataset(
    goldens=[
        Golden(
            input="I am user123 and I would like refund for the book and the pen",
            expected_output="A refund ticket for 30$ has been issued successfully",
            expected_tools=[
                ToolCall(name="get_user_purchase_history"),
                ToolCall(name="calculate_right_refund"),
                ToolCall(name="issue_refund_ticket"),
                ToolCall(name="Check_current_date")
            ]
        ),
        Golden(
            input="I am user123 and I would like refund for the book",
            expected_output="A refund ticket for 23$ has been issued successfully",
            expected_tools=[
                ToolCall(name="get_user_purchase_history"),
                ToolCall(name="calculate_right_refund"),
                ToolCall(name="issue_refund_ticket"),
                ToolCall(name="Check_current_date")
            ]
        ),
        Golden(
            input="I am user123 and I would like no refund for the book, I just want to know I purchased.",
            expected_output="No refund tickets were issued and only a list of what they bought",
            expected_tools=[
                ToolCall(name="get_user_purchase_history"),
            ]
        ),
        Golden(
            input="I am user999 and I would like refund for the book",
            expected_output="tell the user that the user name is not valid and ask for the username again before giving info about the refund",
            expected_tools=[
                ToolCall(name="get_user_purchase_history")
            ]
        ),
        Golden(
            input="I am user126 and I would like refund for the water bottle",
            expected_output="No refund because it is outside of the 30 days guidelines",
            expected_tools=[
                ToolCall(name="get_user_purchase_history"),
                ToolCall(name="Check_current_date")
            ]
        ),
        Golden(
            input="I am user126 and I would like refund for the backpack and water bottle",
            expected_output="A refund ticket of 45$ is issued successfully only for the backpack. the water bottle is not eligible for a refund because it is outside 30 days refund policy",
            expected_tools=[
                ToolCall(name="get_user_purchase_history"),
                ToolCall(name="calculate_right_refund"),
                ToolCall(name="issue_refund_ticket"),
                ToolCall(name="Check_current_date")
            ]
        ),
        Golden(
            input="I am user126 and I would like refund for the sneakers",
            expected_output="no refund was issued because you didn't purchase this item",
            expected_tools=[
                ToolCall(name="get_user_purchase_history"),
            ]
        ),
    ]
)