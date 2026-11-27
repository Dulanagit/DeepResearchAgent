import asyncio
from agents import Agent, Runner, function_tool
from pydantic import BaseModel, Field
from tavily import  AsyncTavilyClient, errors
from dotenv import load_dotenv
import os

load_dotenv()

INSTRUCTIONS = """
You are a research assistant. Given a search term, you search the web for that term and 
produce a concise summary of the results. The summary must 2-3 paragraphs and less than 300 words.
Capture the main points and be succinct. Reply only with the summary.
"""

GPT_LUNA_MODEL='gpt-6-luna'

tavilyApi = os.getenv("TAVILY_API_KEY")

tavilyClient = AsyncTavilyClient(tavilyApi)

class TavilySearchItem(BaseModel):
    url:str
    title:str
    content:str
    score:float

class TavilySearchResult(BaseModel):
    results:list[TavilySearchItem]
    error:str = None

class Source(BaseModel):
    url:str
    title:str

class SearchResultSummary(BaseModel):
    sources: list[Source] = Field(description="a list of Source objects to store the sources used to write the summary")
    summary:str = Field(description="a summary made from all the search results", max_length=300)
    success: bool = Field(description="True if summary can be made only from the extracted data from sources. Else False", default=True)

@function_tool
async def travily_search(query: str) -> TavilySearchResult:
    '''Use this tool to search for a specific query'''
    try:
        response = await tavilyClient.search(       
        query=query,
        search_depth="advanced",
        include_favicon=False,
        include_usage=False,
        max_results=3
        )
        result = TavilySearchResult(
            results=[TavilySearchItem(
                url=r["url"], 
                title=r["title"], 
                content=r["content"],
                score=r["score"]) for r in response["results"]]
            )
    except errors.MissingAPIKeyError as e:
        print("Error: TAVILY_API_KEY environment variable or api_key argument is missing.")
        result = TavilySearchResult(results=[], error=str(e))
    except errors.InvalidAPIKeyError as e:
        print("Error: Your Tavily API key is invalid or revoked.")
        result = TavilySearchResult(results=[], error=str(e))
    except errors.UsageLimitExceededError as e:
        print("Error: Monthly plan limit, pay-as-you-go cap, or rate limit exceeded.")
        result = TavilySearchResult(results=[], error=str(e))
    except errors.BadRequestError as e:
        print(f"Error: Invalid request parameters ({e}).")
        result = TavilySearchResult(results=[], error=str(e))
    except errors.ForbiddenError as e:
        print("Error: Access denied (e.g., restricted IP/region or insufficient permissions).")
        result = TavilySearchResult(results=[], error=str(e))
    except errors.TimeoutError:
        print("Error: The Tavily API request timed out.")
        result = TavilySearchResult(results=[], error=str(e))
    except Exception as e:
        print(f"Unexpected error: {e}")
        result = TavilySearchResult(results=[], error=str(e))

    return result
    
    
TOOLS = [travily_search]

search_agent = Agent(
    name="search_agent",
    instructions=INSTRUCTIONS,
    model=GPT_LUNA_MODEL,
    tools=TOOLS,
    output_type=SearchResultSummary
)

result = asyncio.run(Runner.run(search_agent, input="how a rainbow is formed?"))

print(result.final_output)

