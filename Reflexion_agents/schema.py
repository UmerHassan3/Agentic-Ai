
from typing import List

from pydantic import BaseModel, Field


class AnswerQuestion(BaseModel):
    """Answer the Questions"""

    answer:str=Field(
        description="Answer the question in 250 words"
    )
    search_queries:List[str]=Field(
        description="List 1-3 Search queries separately for researching improvements to address the critique of your current answer." 
           
    )
    reflection:Reflection=Field(
        description="Your Reflection on current answer"
    )


class Reflection(BaseModel):
    """Reflection on the answer"""

    missing:str=Field(
        description="What is missing in the answer?"
    )
    superfluous:str=Field(
        description="critique of what is superfluous in the answer?"
    )


class ReviseAnswer(AnswerQuestion):
    """Revise your orignal answer to your question"""

    reference:List[str]=Field(
        description="List of references on your initial answer"
    )