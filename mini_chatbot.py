"""
Mini Chatbot (console)
A simple interactive chatbot built on the summary-memory pattern from
conversation_memory.py::demo_summary_memory.

- Type your message and press Enter; the AI replies.
- Older turns are compressed into a running summary so the prompt stays small.
- Press Ctrl + C (or type 'exit' / 'quit') to stop.
"""
import os
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.messages import HumanMessage, AIMessage
from langchain_core.output_parsers import StrOutputParser
from dotenv import load_dotenv

load_dotenv(override=True)  # Load .env file for API keys, override existing env vars if needed


def build_chains():
    """Create the chat chain and the summarization chain."""
    chat_llm = ChatOpenAI(
        base_url=os.getenv("LLM_BASE_URL"),
        api_key=os.getenv("LLM_API_KEY"),
        model=os.getenv("LLM_MODEL", "google/gemma-4-31b-it"),
        temperature=0.7,
    )
    summary_llm = ChatOpenAI(
        base_url=os.getenv("LLM_BASE_URL"),
        api_key=os.getenv("LLM_API_KEY"),
        model=os.getenv("LLM_MODEL", "google/gemma-4-31b-it"),
        temperature=0,
    )

    # Conversation prompt: running summary of old context + recent messages + new input
    chat_prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "You are a helpful assistant. Be concise.\n\n"
                "Summary of earlier conversation:\n{summary}",
            ),
            MessagesPlaceholder(variable_name="recent_messages"),
            ("human", "{input}"),
        ]
    )
    chat_chain = chat_prompt | chat_llm | StrOutputParser()

    # Summarization prompt: compress old messages into a running summary
    summarize_prompt = ChatPromptTemplate.from_template(
        "Condense the current summary and new messages into a single updated summary "
        "(2-3 sentences). Preserve all key facts about the user.\n\n"
        "Current summary:\n{current_summary}\n\n"
        "New messages:\n{new_messages}\n\n"
        "Updated summary:"
    )
    summarize_chain = summarize_prompt | summary_llm | StrOutputParser()

    return chat_chain, summarize_chain


def chat():
    chat_chain, summarize_chain = build_chains()

    # --- State ---
    running_summary = ""   # starts empty
    recent_messages = []   # full message objects kept verbatim
    MAX_RECENT = 4         # keep last 4 messages (2 exchanges) before summarizing

    print("=" * 60)
    print("MINI CHATBOT")
    print("Type your message and press Enter. Ctrl + C (or 'exit') to quit.")
    print("=" * 60)

    while True:
        user_input = input("\nYou: ").strip()

        if not user_input:
            continue
        if user_input.lower() in {"exit", "quit"}:
            break

        # 1. Call the LLM with summary + recent messages + new input
        response = chat_chain.invoke(
            {
                "summary": running_summary if running_summary else "No prior conversation.",
                "recent_messages": recent_messages,
                "input": user_input,
            }
        )
        print(f"AI: {response}", flush=True)

        # 2. Add this exchange to the recent buffer
        recent_messages.append(HumanMessage(content=user_input))
        recent_messages.append(AIMessage(content=response))

        # 3. If the buffer exceeds the limit, summarize the oldest messages away
        if len(recent_messages) > MAX_RECENT:
            messages_to_summarize = recent_messages[:-MAX_RECENT]
            formatted = "\n".join(
                f"{'Human' if isinstance(m, HumanMessage) else 'AI'}: {m.content}"
                for m in messages_to_summarize
            )
            running_summary = summarize_chain.invoke(
                {
                    "current_summary": running_summary if running_summary else "None yet.",
                    "new_messages": formatted,
                }
            )
            recent_messages = recent_messages[-MAX_RECENT:]

    print("\nGoodbye!")


if __name__ == "__main__":
    try:
        chat()
    except KeyboardInterrupt:
        print("\n\nGoodbye!")
