from typing import List
import json

from langchain_core.messages import (
    AIMessage,
    ToolMessage,
    BaseMessage
)

from langchain_community.tools.tavily_search import TavilySearchResults

tavily_tools = TavilySearchResults(max_results=5)

def execute_tool(state: List[BaseMessage]) -> List[ToolMessage]:
    last_ai_message: AIMessage = state[-1]

    if not hasattr(last_ai_message, "tool_calls") or not last_ai_message.tool_calls:
        return []

    tool_messages = []

    for tool_call in last_ai_message.tool_calls:

        if tool_call["name"] in ["AnswerQuestion", "ReviseAnswer"]:

            call_id = tool_call["id"]
            search_queries = tool_call["args"].get("search_queries", [])

            query_results = {}

            for query in search_queries:
                result = tavily_tools.invoke(query)
                query_results[query] = result

            tool_messages.append(
                ToolMessage(
                    content=json.dumps(query_results),
                    tool_call_id=call_id
                )
            )

    return tool_messages