"""Core agent pipeline and desktop loop (voice optional).

- Provides `process_query()` that returns structured results (dict) for reuse
  by Streamlit or CLI.
- Provides `listen_for_question()` for desktop voice capture (not used in web).
- When run directly, enters vision-trigger mode (webcam) via vision_trigger.py.
"""

import textwrap
from typing import Optional, Dict, Any

from dotenv import load_dotenv
from pydantic import BaseModel
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import PydanticOutputParser
from langchain.agents import create_tool_calling_agent, AgentExecutor
from tools import search_tool, wiki_tool, save_tool
from speech_summary import summarize_sources
import speech_recognition as sr

# Load environment variables from .env
load_dotenv()

# Pydantic model describing expected agent output
class ResearchResponse(BaseModel):
    topic: str
    summary: str
    sources: list[str]
    tools_used: list[str]

# LLM + parser + prompt
llm = ChatOpenAI(model="gpt-4o")
parser = PydanticOutputParser(pydantic_object=ResearchResponse)

prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You are a research assistant. Use tools as needed and return ONLY JSON:\n{format_instructions}",
        ),
        ("placeholder", "{chat_history}"),
        ("human", "{query}"),
        ("placeholder", "{agent_scratchpad}"),
    ]
).partial(format_instructions=parser.get_format_instructions())

# Agent setup
tools = [search_tool, wiki_tool, save_tool]
agent = create_tool_calling_agent(llm=llm, prompt=prompt, tools=tools)
agent_executor = AgentExecutor(agent=agent, tools=tools, verbose=True)

def listen_for_question() -> str:
    """Capture a single spoken question from the default microphone."""
    recognizer = sr.Recognizer()
    mic = sr.Microphone()
    with mic as source:
        print("Listening for your question...")
        recognizer.adjust_for_ambient_noise(source)
        audio = recognizer.listen(source)

    try:
        question = recognizer.recognize_google(audio)
        print(f"You said: {question}")
        return question
    except sr.UnknownValueError:
        print("Could not understand audio. You can type instead.")
        return input("Type your question instead: ")
    except sr.RequestError as e:
        print(f"Speech service error: {e}. You can type instead.")
        return input("Type your question instead: ")

def process_query(query: str, *, speak: bool = True) -> Optional[Dict[str, Any]]:
    """Run the agent, parse output, optionally speak a rephrased summary.

    Returns a dict suitable for printing or rendering in Streamlit:
    {
      "topic": str,
      "summary": str,
      "sources": List[str],
      "tools_used": List[str],
      "rephrased": str
    }
    """
    raw_response = agent_executor.invoke({"query": query})

    try:
        output = raw_response.get("output")
        if isinstance(output, str):
            parsed = parser.parse(output)
        elif isinstance(output, list) and output and isinstance(output[0], dict) and "text" in output[0]:
            parsed = parser.parse(output[0]["text"])
        else:
            raise ValueError("Unexpected output format from agent.")

        print("\nStructured Research Result:\n")
        print(f"Topic: {parsed.topic}\n")
        print("Summary:")
        print(textwrap.fill(parsed.summary, width=80))
        print("\nSources:")
        for src in parsed.sources:
            print(f"- {src}")
        print("\nTools Used:")
        print(", ".join(parsed.tools_used))

        rephrased_msg = llm.invoke(
            f"Rewrite this research summary in plain English:\n\n{parsed.summary}"
        )
        # LangChain ChatOpenAI returns an AIMessage; access `.content`
        rephrased = getattr(rephrased_msg, "content", str(rephrased_msg))

        print("\nPlain-English Rephrased Summary:\n")
        print(textwrap.fill(rephrased, width=80))

        # Speak only in desktop mode
        if speak:
            summarize_sources(parsed.topic, parsed.sources)

        return {
            "topic": parsed.topic,
            "summary": parsed.summary,
            "sources": parsed.sources,
            "tools_used": parsed.tools_used,
            "rephrased": rephrased,
        }

    except Exception as e:
        print("Error parsing response:", e)
        print("Raw Response:", raw_response)
        return None

def run_agent_loop() -> None:
    """Simple desktop loop: listen and answer repeatedly."""
    while True:
        q = listen_for_question()
        if not q or q.lower() in {"stop", "exit", "quit"}:
            print("Goodbye!")
            break
        process_query(q, speak=True)

if __name__ == "__main__":
    from vision_trigger import run_vision_mode
    run_vision_mode()
