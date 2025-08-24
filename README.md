# AI Agent with Vision Trigger

## Overview
An AI assistant that activates via face detection (webcam), listens for a spoken or typed query, gathers information using LangChain tools (Wikipedia/SerpAPI), summarizes with GPT-4o, and optionally speaks the result (desktop mode).

## Features
- Face detection via OpenCV (desktop)
- Voice input with fallback to text (desktop)
- LangChain agent with GPT-4o
- Wikipedia & SerpAPI tools
- Summarized audio responses via gTTS (desktop)
- Streamlit web UI for typed queries

## Tech
- Python 3.x
- OpenCV
- LangChain / langchain-openai
- gTTS / playsound (desktop)
- SerpAPI / Wikipedia
- SpeechRecognition (desktop)
- Streamlit (web UI)
- python-dotenv

## Setup
```bash
git clone https://github.com/yourusername/ai-agent-vision.git
cd ai-agent-vision

python3 -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate
pip install -r requirements.txt

cp .env.example .env
# Fill in:
# OPENAI_API_KEY=sk-REPLACE_ME
# SERPAPI_API_KEY=REPLACE_ME
