from dotenv import load_dotenv
load_dotenv()
from typing import TypedDict, Annotated

from langgraph.graph import StateGraph, END
from langgraph.graph.message import add_messages

from langchain_core.messages import HumanMessage
from langchain_groq import ChatGroq

import os

# LLM
llm = ChatGroq(
    model="llama-3.1-8b-instant",
    api_key=os.getenv("GROQ_API_KEY")
)

# State
class BasicChatState(TypedDict):
    messages: Annotated[list, add_messages]


# Node
def chatbot(state: BasicChatState):
    response = llm.invoke(state["messages"])

    return {
        "messages": [response]
    }


# Graph
graph = StateGraph(BasicChatState)

graph.add_node("chatbot", chatbot)

graph.set_entry_point("chatbot")
graph.add_edge("chatbot", END)

app = graph.compile()

# Chat Loop
while True:
    user_input = input("User: ")

    if user_input.lower() in ["exit", "end"]:
        break

    result = app.invoke(
        {
            "messages": [HumanMessage(content=user_input)]
        }
    )

    print("AI:", result["messages"][-1].content)
    