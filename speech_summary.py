"""TTS helper for desktop mode (not used in Streamlit)."""

from gtts import gTTS
from playsound import playsound
import os
import textwrap
from langchain_openai import ChatOpenAI

llm = ChatOpenAI(model="gpt-4o")

def summarize_sources(topic: str, sources: list[str]) -> str:
    """Create a short combined summary and play it via system audio."""
    print("Summarize_sources() called")

    if not sources:
        return "No sources provided."

    combined_sources = "\n\n".join(sources)
    prompt = (
        f'Based on the following source titles, summarize what they likely cover regarding "{topic}". '
        "Provide a 3–5 sentence summary that integrates their combined value:\n\n"
        f"{combined_sources}"
    )
    summary_msg = llm.invoke(prompt)
    summary_text = getattr(summary_msg, "content", str(summary_msg))
    formatted_summary = textwrap.fill(summary_text, width=80)

    output_path = os.path.abspath("summary.mp3")
    print("Saving audio...")
    tts = gTTS(formatted_summary, lang="en", tld="co.uk")
    tts.save(output_path)

    print("Playing summary audio...")
    playsound(output_path)

    return formatted_summary
