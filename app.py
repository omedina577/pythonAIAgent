"""Streamlit web UI for the AI Research Assistant.

Notes:
- This UI uses text input. Local microphone capture via `speech_recognition`
  is not supported in browsers; keep voice flow in desktop mode.
- It imports core logic from main.py and displays results in the page.
"""

import streamlit as st
from main import process_query  # Use returned dict to render in Streamlit

# Must be the first Streamlit call
st.set_page_config(page_title="AI Research Assistant", page_icon="🤖")
st.title("AI-Powered Research Assistant")

st.markdown(
    """
This assistant can:
- Accept typed input
- Search for information (via tools)
- Summarize results
- Optionally speak results in desktop mode (not in the browser)
"""
)

query = st.text_input("Enter your question:")

if st.button("Ask"):
    if not query.strip():
        st.warning("Please enter a question.")
    else:
        with st.spinner("Processing..."):
            # Disable TTS in web context
            result = process_query(query, speak=False)

        # Render results
        if result is None:
            st.error("No result produced.")
        else:
            st.subheader("Structured Research Result")
            st.write(f"**Topic:** {result['topic']}")
            st.write("**Summary:**")
            st.write(result["summary"])

            if result.get("rephrased"):
                st.write("**Plain-English Rephrasing:**")
                st.write(result["rephrased"])

            if result.get("sources"):
                st.write("**Sources:**")
                for s in result["sources"]:
                    st.write(f"- {s}")

            if result.get("tools_used"):
                st.write("**Tools Used:** " + ", ".join(result["tools_used"]))
