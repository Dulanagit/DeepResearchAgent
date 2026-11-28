import asyncio
from agents import Agent, Runner, function_tool, ModelSettings
from pydantic import BaseModel, Field
from dotenv import load_dotenv
import os

load_dotenv()

HOW_MANY_SEARCHES=5

INSTRUCTIONS = """
You are a research assistant. Given a user query, come up with a set of web searches
to perform to best answer the query. Output {HOW_MANY_SEARCHES} terms to query for.
"""

GPT_LUNA_MODEL='gpt-6-luna'

class WebSearchItem(BaseModel):
    search:str = Field(description="The query (set of words) that should be searched")
    reason: str = Field(description="The reason for chosing that query")

class WebSearchPlan(BaseModel):
    search_list: list[WebSearchItem] = Field(description="The list of search items that should be performend to get best results for the user query")

planner_agent = Agent(name="Planner Agent", instructions=INSTRUCTIONS, model=GPT_LUNA_MODEL, output_type=WebSearchPlan)

