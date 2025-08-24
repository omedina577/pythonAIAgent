"""LangChain tool wrappers for saving output, web search, and Wikipedia."""

from datetime import datetime
import os

from dotenv import load_dotenv
from langchain.tools import Tool
from langchain_community.utilities import WikipediaAPIWrapper, SerpAPIWrapper
from langchain_community.tools import WikipediaQueryRun

# Load env for tool configuration
load_dotenv()

if not os.getenv("SERPAPI_API_KEY"):
    raise EnvironmentError("SERPAPI_API_KEY not found in .env file")

def save_to_txt(data: str, filename: str = "research_output.txt") -> str:
    """Append a timestamped record to a local text file."""
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    formatted_text = f"--- Research Output ---\nTimestamp: {timestamp}\n\n{data}\n\n"
    with open(filename, "a", encoding="utf-8") as f:
        f.write(formatted_text)
    return f"Data successfully saved to {filename}"

save_tool = Tool(
    name="save_text_to_file",
    func=save_to_txt,
    description="Persist structured research data to a local text file.",
)

search = SerpAPIWrapper(serpapi_api_key=os.getenv("SERPAPI_API_KEY"))
search_tool = Tool(
    name="search",
    func=search.run,
    description="Search the web for information using SerpAPI.",
)

api_wrapper = WikipediaAPIWrapper(top_k_results=1, doc_content_chars_max=1000)
wiki_tool = WikipediaQueryRun(api_wrapper=api_wrapper)
