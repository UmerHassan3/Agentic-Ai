from dotenv import load_dotenv
load_dotenv()

import os
import datetime

from langchain_core.prompts import (
    ChatPromptTemplate,
    MessagesPlaceholder
)

from langchain_groq import ChatGroq
from langchain_core.output_parsers.openai_tools import PydanticToolsParser

from Reflexion_agents.schema import (
    AnswerQuestion,
    ReviseAnswer
)

pydantic_parser = PydanticToolsParser(
    tools=[AnswerQuestion]
)

actor_prompt_template = ChatPromptTemplate.from_messages([
    (
        "system",
        """
        You are an expert AI researcher.

        Current Time: {time}

        1. {instruction}
        2. Reflect and critique your answer. Be severe to maximize improvement.
        3. After reflection, list 1-3 search queries separately.
        """
    ),
    MessagesPlaceholder(variable_name="messages"),
    (
        "system",
        "Answer the user's question using the required format."
    )
]).partial(
    time=lambda: datetime.datetime.now().isoformat()
)

first_responder_prompt_template = actor_prompt_template.partial(
    instruction="Provide a detailed 250-word answer."
)

llm = ChatGroq(
    model="llama-3.1-8b-instant",
    api_key=os.getenv("GROQ_API_KEY")
)

first_responder_chain = (
    first_responder_prompt_template
    | llm.bind_tools(
        tools=[AnswerQuestion],
        tool_choice="AnswerQuestion"
    )
    | pydantic_parser
)

revise_instruction = """
Revise your previous answer using new information.

- Use previous critique to improve the answer.
- Include numerical citations.
- Add a References section.
- Keep answer under 250 words.
"""

revisor_chain = (
    actor_prompt_template.partial(
        instruction=revise_instruction
    )
    | llm.bind_tools(
        tools=[ReviseAnswer],
        tool_choice="ReviseAnswer"
    )
)