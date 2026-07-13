import os
from dotenv import load_dotenv

import streamlit as st
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_google_genai import ChatGoogleGenerativeAI

load_dotenv()

LLM_MODEL = os.getenv("LLM_MODEL", "gemini-1.5-pro")

CLASSIFY_TEMPLATE = """
You are a prompt classifier. Given a user prompt, classify it into one of these categories:

- coding
- writing
- explanation
- brainstorming
- other

Return ONLY the category name, nothing else.

User prompt:
{user_prompt}
"""

REFINE_TEMPLATE = """
You are a prompt engineering assistant.

Given a user's raw prompt, do the following:
1. Rewrite it as an improved, structured prompt for a general-purpose chat model.
2. Explain in 3-4 bullet points why this refined prompt is better.
3. Suggest 2 alternative prompts with slightly different goals or styles.

Return the result in this JSON-like text format (but no backticks):

REFINED_PROMPT:
<refined prompt here>

WHY_BETTER:
- point 1
- point 2
- point 3

ALTERNATIVES:
1. <alt prompt 1>
2. <alt prompt 2>

User prompt:
{user_prompt}
"""

def get_llm() -> ChatGoogleGenerativeAI:
    api_key = os.getenv("GOOGLE_API_KEY")
    if api_key is None:
        raise ValueError("GOOGLE_API_KEY not set in .env")

    llm = ChatGoogleGenerativeAI(
        model=LLM_MODEL,
        temperature=0.3,
        max_output_tokens=512,
    )
    return llm

def build_lcel_chains(llm: ChatGoogleGenerativeAI):
    parser = StrOutputParser()

    classify_prompt = ChatPromptTemplate.from_template(CLASSIFY_TEMPLATE)
    refine_prompt = ChatPromptTemplate.from_template(REFINE_TEMPLATE)

    classify_chain = classify_prompt | llm | parser
    refine_chain = refine_prompt | llm | parser

    return classify_chain, refine_chain

def main():
    st.set_page_config(
        page_title="Prompt Refiner & Sanity Checker",
        page_icon="🧠",
        layout="wide",
    )

    st.title("🧠 Prompt Refiner & Sanity Checker")
    st.write(
        "Paste any raw prompt, and this app will classify it, refine it, "
        "and suggest better alternatives using a Gemini LLM via LangChain."
    )

    st.sidebar.header("Model settings")
    st.sidebar.write(f"Model: `{LLM_MODEL}`")

    google_api_key = os.getenv("GOOGLE_API_KEY")
    token_ok = google_api_key is not None

    if not token_ok:
        st.sidebar.error("Missing GOOGLE_API_KEY in .env")

    col_left, col_right = st.columns([1, 1.2])

    with col_left:
        st.subheader("Your raw prompt")
        user_prompt = st.text_area(
            "Enter any prompt:",
            value="Write a short LinkedIn post about my new LangChain + Streamlit project.",
            height=200,
        )

        refine_button = st.button("Refine prompt ✅")

    with col_right:
        st.subheader("Analysis & refined prompt")
        if refine_button:
            if not user_prompt.strip():
                st.warning("Please enter a prompt first.")
                return
            if not token_ok:
                st.warning("Set your GOOGLE_API_KEY first.")
                return

            with st.spinner("Calling LLM via LangChain..."):
                llm = get_llm()
                classify_chain, refine_chain = build_lcel_chains(llm)

                prompt_type = classify_chain.invoke(
                    {"user_prompt": user_prompt}
                ).strip()

                refine_result = refine_chain.invoke(
                    {"user_prompt": user_prompt}
                ).strip()

            st.markdown(f"**Prompt type:** `{prompt_type}`")

            st.markdown("### 🔍 Refined prompt & guidance")
            st.markdown(refine_result)

            st.markdown("### 📋 Quick copy")
            refined_only = extract_refined_prompt(refine_result)
            st.text_area(
                "Refined prompt (ready to copy):",
                value=refined_only,
                height=150,
            )

def extract_refined_prompt(text: str) -> str:
    start = text.find("REFINED_PROMPT:")
    if start == -1:
        return text
    start += len("REFINED_PROMPT:")

    end = text.find("WHY_BETTER:")
    if end == -1:
        refined = text[start:].strip()
    else:
        refined = text[start:end].strip()
    return refined

if __name__ == "__main__":
    main()