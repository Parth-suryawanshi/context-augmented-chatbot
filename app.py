import streamlit as st

from direct_cag import (
    ingest_document,
    ask_direct_cag,
    load_document_context,
    clear_document_context,
)


st.set_page_config(
    page_title="Direct CAG Chatbot",
    page_icon="🧠",
    layout="wide",
)

st.title("🧠 Direct CAG Chatbot using Groq")

st.write(
    "This app uses Direct Context-Augmented Generation. "
    "It stores the document context directly and sends it to Groq for answering."
)


if "messages" not in st.session_state:
    st.session_state.messages = []


with st.sidebar:
    st.header("Document Upload")

    uploaded_file = st.file_uploader(
        "Upload PDF, DOCX, or TXT",
        type=["pdf", "docx", "txt"],
    )

    if uploaded_file:
        if st.button("Process Document"):
            with st.spinner("Extracting and storing document context..."):
                try:
                    result = ingest_document(
                        file_name=uploaded_file.name,
                        file_bytes=uploaded_file.getvalue(),
                    )

                    st.success(result["message"])
                    st.write("File:", result["file_name"])
                    st.write("Characters:", result["total_characters"])

                except Exception as error:
                    st.error(f"Error: {error}")

    context_data = load_document_context()

    if context_data:
        st.divider()
        st.subheader("Active Document")
        st.write("File:", context_data.get("file_name"))
        st.write("Characters:", context_data.get("total_characters"))

    if st.button("Clear Document and Cache"):
        clear_document_context()
        st.session_state.messages = []
        st.success("Document context and cache cleared.")
        st.rerun()

    if st.button("Clear Chat"):
        st.session_state.messages = []
        st.rerun()


for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.write(message["content"])


question = st.chat_input("Ask a question from the uploaded document...")

if question:
    st.session_state.messages.append(
        {
            "role": "user",
            "content": question,
        }
    )

    with st.chat_message("user"):
        st.write(question)

    with st.chat_message("assistant"):
        with st.spinner("Generating answer using Direct CAG..."):
            try:
                result = ask_direct_cag(question)
                answer = result["answer"]

                st.write(answer)

                if result["source"] == "cache":
                    st.success("Answer came from cache.")
                elif result["source"] == "llm":
                    st.info("Answer generated using direct document context.")
                    st.caption(
                        f"Context used: {result['context_characters_used']} / "
                        f"{result['total_context_characters']} characters"
                    )
                else:
                    st.warning("Please check the document upload.")

            except Exception as error:
                answer = f"Something went wrong: {error}"
                st.error(answer)

    st.session_state.messages.append(
        {
            "role": "assistant",
            "content": answer,
        }
    )