from planner_agent import planner_agent
from search_agent import search_agent
from writer_agent import writer_agent, ReportData
import asyncio
from agents import Runner
from pprint import pprint


USER_QUERY = "What are the best movies in 2026?"

def write_report(report:ReportData):
    with open("report.md", "w", encoding="utf-8") as f:
        f.write(report.markdown_report + "\n\n")
        

async def main():
    plan = await Runner.run(planner_agent, input=USER_QUERY)

    tasks = [Runner.run(search_agent, input=item.search) for item in plan.final_output.search_list]

    search_results = await asyncio.gather(*tasks, return_exceptions=True)

    search_summaries = []
    for res in search_results:
        if isinstance(res, Exception):
            print(f"Search failed: {res}")
        else:
            search_summaries.append(res.final_output)

    report = await Runner.run(writer_agent, input=f"Original Query: {USER_QUERY}, Search Results: {search_summaries}")

    print(report.final_output.short_summary)

    write_report(report=report.final_output)

    

if __name__ == "__main__":     
    asyncio.run(main()) 