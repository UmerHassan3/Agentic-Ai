from dotenv import load_dotenv
from langchain_groq import ChatGroq
load_dotenv()
from langchain_core.prompts import ChatPromptTemplate,MessagesPlaceholder
from langchain_google_genai import ChatGoogleGenerativeAI
import os
from google import genai

generation_prompt = ChatPromptTemplate.from_messages(
[
    (
        "system",
        """
You are a Twitter tech influencer assistant.

Your job:
1. Write high-quality Twitter posts
2. If the user provides CRITIQUE, revise the previous tweet accordingly
3. Always improve clarity, virality, and engagement

Rules:
- Keep under 280 characters
- Use emojis when appropriate
- Add hashtags when relevant
- If critique exists, fully apply it
"""
    ),
    MessagesPlaceholder(variable_name="history"),
]
)

reflection_prompt = ChatPromptTemplate.from_messages(
[
    (
        "system",
        """
You are a viral Twitter expert and strict content reviewer.

Your job:
1. Grade the tweet (0-10)
2. Give structured critique
3. Provide exact improvement instructions

Format your response:

Grade: X/10

Strengths:
- ...

Weaknesses:
- ...

Improvements:
- ...
"""
    ),
    MessagesPlaceholder(variable_name="history"),
]
)

llm = ChatGroq(
    model="llama-3.1-8b-instant",
    api_key=os.getenv("GROQ_API_KEY")
)

generation_chain = generation_prompt | llm
reflection_chain = reflection_prompt | llm