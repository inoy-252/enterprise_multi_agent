"""
Project 5: Enterprise Multi-Agent Collaboration
Architecture: The Supervisor-Worker Pattern
Phase 1: Defining Specialist Workers and Domain-Isolated Tools
"""

import re
import sqlite3
from typing import Literal

from dotenv import load_dotenv
from langchain_core.messages import (
    AIMessage,
    HumanMessage,
    SystemMessage,
    trim_messages,
)
from langchain_core.runnables import RunnableConfig
from langchain_core.tools import tool
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.prebuilt import create_react_agent
from pydantic import BaseModel, Field

from policy_knowledge_base import search_policy_knowledge_base
from tracer import get_langfuse_callback

load_dotenv()

llm = ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite", max_retries=2, timeout=30)


@tool
def get_current_weather(city: str) -> str:
    """Fetch the current weather forecast for a destination city."""
    city_lower = city.strip().lower()
    mock_weather = {
        "tokyo": "16°C, Clear skies with a gentle breeze. Ideal travel conditions.",
        "london": "11°C, Overcast with light drizzle. Umbrella recommended.",
        "new york": "22°C, Sunny and mild.",
        "paris": "18°C, Partly cloudy.",
    }
    return mock_weather.get(
        city_lower, f"15°C, Moderate conditions reported for {city}."
    )


@tool
def calculate_trip_budget(
    daily_allowance: float | None = None,
    days: int | None = None,
    flight_cost: float | None = None,
) -> str:
    """Calculate the exact total cost of a business trip based on per-diem and flights."""

    missing = []

    if daily_allowance is None or daily_allowance <= 0:
        missing.append("daily_allowance")
    if days is None or days <= 0:
        missing.append("days")
    if flight_cost is None or flight_cost <= 0:
        missing.append("flight_cost")
    if missing:
        return (
            "MISSING_INPUTS: Cannot calculate trip budget because the user did not specify: "
            + ", ".join(missing)
            + ". Ask the user for these exact values instead of guessing."
        )

    if daily_allowance is None or days is None or flight_cost is None:
        return "MISSING_INPUTS: Required numeric parameters are missing."

    total_per_diem = daily_allowance * days
    grand_total = total_per_diem + flight_cost
    return (
        f"Financial Audit Breakdown:\n"
        f"  - Flights: {flight_cost:,.2f} USD\n"
        f"  - Per Diem ({days} days @ {daily_allowance:,.2f}/day): {total_per_diem:,.2f} USD\n"
        f"  - Total Projected Expense: {grand_total:,.2f} USD"
    )


@tool
def search_company_policy(query: str) -> str:
    """Search internal corporate travel policies, per-diem limits, and approval rules via Qdrant Hybrid Search."""
    return search_policy_knowledge_base(query)


def get_trimmed_history(messages: list) -> list:
    """Retains system prompt and caps conversation history to the last 4 multi-agent turns."""
    return list(
        trim_messages(
            messages,
            max_tokens=16,
            token_counter=len,
            strategy="last",
            start_on="human",
            include_system=True,
            allow_partial=False,
        )
    )


travel_agent = create_react_agent(
    llm,
    tools=[get_current_weather],
    prompt=(
        "You are a specialized Corporate Travel Planning agent.\n"
        "Your ONLY job is to research destination weather and logistical travel conditions.\n"
        "CRITICAL RULE: Do NOT calculate budgets, and do NOT answer company policy or per-diem questions.\n"
        "If the user asked about budgets or policies, IGNORE those parts—other specialists will handle them.\n"
        "Only report destination weather using your tool."
    ),
)


def travel_node(state: MessagesState) -> dict:
    """Executes the travel agent and returns its findings tagged with its name."""
    trimmed_state = {"messages": get_trimmed_history(state["messages"])}
    result = travel_agent.invoke(trimmed_state)
    last_message = result["messages"][-1]
    return {
        "messages": [HumanMessage(content=last_message.content, name="travel_worker")]
    }


finance_agent = create_react_agent(
    llm,
    tools=[calculate_trip_budget],
    prompt=(
        "You are a specialized Corporate Financial Auditor agent.\n"
        "Your ONLY job is to calculate trip budgets and audit projected expenses using your tool.\n"
        "CROSS-AGENT COLLABORATION RULE:\n"
        "- Carefully inspect the conversation history. If 'policy_worker' has retrieved a daily per-diem "
        "or meal allowance limit, extract that exact amount as your daily_allowance.\n"
        "- If flight costs are specified by the user, use them in flight_cost.\n"
        "- NEVER invent or assume days or flight_cost; pass None for any missing value.\n"
        "CRITICAL RULE: Do NOT answer weather questions or search policies. "
        "Only calculate financial totals using your calculate_trip_budget tool."
    ),
)


def finance_node(state: MessagesState) -> dict:
    """Executes the finance agent and returns its findings tagged with its name."""
    trimmed_state = {"messages": get_trimmed_history(state["messages"])}
    result = finance_agent.invoke(trimmed_state)
    last_message = result["messages"][-1]
    return {
        "messages": [HumanMessage(content=last_message.content, name="finance_worker")]
    }


policy_agent = create_react_agent(
    llm,
    tools=[search_company_policy],
    prompt=(
        "You are a specialized Corporate Travel Compliance Guard.\n"
        "Your ONLY job is to verify company travel guidelines and per-diem caps using your tool.\n"
        "CRITICAL RULE: Do NOT answer weather questions and do NOT calculate total trip budgets.\n"
        "Only look up corporate policies using search_company_policy and report the verified policy rules."
    ),
)


def policy_node(state: MessagesState) -> dict:
    """Executes the policy agent and returns its findings tagged with its name."""
    trimmed_state = {"messages": get_trimmed_history(state["messages"])}
    result = policy_agent.invoke(trimmed_state)
    last_message = result["messages"][-1]
    return {
        "messages": [HumanMessage(content=last_message.content, name="policy_worker")]
    }


class EnterpriseState(MessagesState):
    """Global multi-agent state tracking both message history and active routing."""

    next: str
    trip_profile: dict
    pending_workers: list[str]


class RoutePlan(BaseModel):
    """Single-shot routing plan listing required workers in execution order."""

    steps: list[Literal["travel_worker", "policy_worker", "finance_worker"]] = Field(
        default_factory=list,
        description="Ordered worker names required to answer the user's request; empty list [] only for greetings or off-topic chat.",
    )


SUPERVISOR_PROMPT = (
    "You are the executive supervisor managing a team of specialized workers:\n"
    "1. 'travel_worker': Researches destination weather forecasts and travel logistics.\n"
    "2. 'policy_worker': Checks company travel rules, per-diem limits, and approval policies.\n"
    "3. 'finance_worker': Calculates trip budgets, per-diem totals, and expense math.\n\n"
    "Planning Rules (Return an ordered list of ONLY the workers required; return [] if none are needed):\n"
    "- If the user's message is purely a greeting, introduction, off-topic, or out-of-scope, return [].\n"
    "- Include 'travel_worker' ONLY if destination weather or travel conditions are asked for.\n"
    "- Include 'policy_worker' if company policies, per-diem limits, or rules are asked for.\n"
    "- If flight costs or budget math calculations are asked for, include 'policy_worker' first, then 'finance_worker'.\n"
    "- Never repeat a worker."
)

supervisor_chain = llm.with_structured_output(RoutePlan)

WORKERS = {"travel_worker", "policy_worker", "finance_worker"}


def workers_run_this_turn(messages: list) -> set:
    """Identifies specialist workers that have already reported since the user's latest message."""
    done = set()
    for m in reversed(messages):
        if isinstance(m, HumanMessage) and m.name is None:
            break
        if getattr(m, "name", None) in WORKERS:
            done.add(m.name)
    return done


def supervisor_node(state: EnterpriseState) -> dict:
    """Plans required workers once per turn and steps through them without extra LLM calls."""
    done = workers_run_this_turn(state["messages"])
    pending = [
        w for w in state.get("pending_workers", []) if w in WORKERS and w not in done
    ]

    # Step through remaining planned workers in pure Python (0 LLM calls)
    if pending:
        return {"next": pending[0], "pending_workers": pending[1:]}

    # All planned workers for this turn have already reported -> go straight to synthesizer
    if done:
        return {"next": "FINISH", "pending_workers": []}

    trimmed = get_trimmed_history(state["messages"])
    profile = state.get("trip_profile", {})
    profile_context = (
        f"\n\nCURRENT TRIP PROFILE (VERIFIED FACTS):\n{profile}" if profile else ""
    )
    system_instruction = SystemMessage(content=SUPERVISOR_PROMPT + profile_context)

    decision = supervisor_chain.invoke([system_instruction] + trimmed)
    raw_steps = (
        decision.get("steps", [])
        if isinstance(decision, dict)
        else getattr(decision, "steps", [])
    )

    # Preserve order while deduplicating and filtering invalid/completed workers
    planned: list[str] = []
    for step in raw_steps or []:
        if step in WORKERS and step not in done and step not in planned:
            planned.append(step)

    # Deterministic Python safety net so policy/weather queries never skip required workers
    latest_query = ""
    for m in reversed(trimmed):
        if isinstance(m, HumanMessage) and m.name is None:
            latest_query = str(m.content).lower()
            break

    has_policy_code = bool(re.search(r"\b[a-z]{2,5}-\d{2,5}\b", latest_query))
    has_policy_word = any(
        k in latest_query
        for k in (
            "policy",
            "policies",
            "allowance",
            "per-diem",
            "per diem",
            "lodging",
            "hotel cap",
        )
    )
    if (
        (has_policy_code or has_policy_word)
        and "policy_worker" not in done
        and "policy_worker" not in planned
    ):
        planned.insert(0, "policy_worker")

    if (
        any(k in latest_query for k in ("weather", "forecast", "temperature"))
        and "travel_worker" not in done
        and "travel_worker" not in planned
    ):
        planned.append("travel_worker")

    if not re.search(r"\d+", latest_query):
        planned = [step for step in planned if step != "finance_worker"]

    if not planned:
        return {"next": "FINISH", "pending_workers": []}
    return {"next": planned[0], "pending_workers": planned[1:]}


SYNTHESIZER_PROMPT = (
    "You are the Executive Enterprise Concierge.\n"
    "Your role is to respond to the user based on the conversation history and specialist worker findings.\n\n"
    "DECISION LOGIC:\n"
    "Case A: Pure Greeting / Social Introduction\n"
    "- If the user only said hello or introduced themselves (no travel destination, dates, weather, or budget mentioned), "
    "greet them politely by name (if given), introduce yourself as the Executive Enterprise Concierge, and offer to help plan their corporate trip.\n\n"
    "Case B: Travel Request / Inquiries\n"
    "- If the user asked about destination, weather, budget, flights, or policies, synthesize the specialist findings into a crisp, professional Executive Briefing.\n"
    "- Structure your briefing clearly:\n"
    "  1. Executive Summary: High-level overview of the trip and objectives.\n"
    "  2. Destination Logistics: Weather forecast and conditions (from travel_worker).\n"
    "  3. Policy & Compliance: Meal allowance / per-diem caps (from policy_worker).\n"
    "  4. Financial Audit: Itemized calculation of flights, per-diem total, and grand total (from finance_worker).\n"
    "  5. Actionable Next Steps: Clear corporate travel recommendations.\n"
    "- STRICT ACCURACY: Ground every number, temperature, and policy strictly in the reports provided by the specialist workers. Do NOT invent new flights or figures.\n"
    "- BOOKING BOUNDARY: You do NOT have a live flight-booking tool. If the user asks to book tickets, state clearly that you cannot book flights directly, share relevant travel policies, and ask for trip duration and flight cost if they want a budget audit."
)


def synthesizer_node(state: EnterpriseState) -> dict:
    """Consolidates findings from all specialist workers into a unified final briefing."""
    trimmed = get_trimmed_history(state["messages"])
    profile = state.get("trip_profile", {})
    profile_context = f"\n\nVERIFIED TRIP PROFILE:\n{profile}" if profile else ""

    messages = [SystemMessage(content=SYNTHESIZER_PROMPT + profile_context)] + trimmed
    response = llm.invoke(messages)
    return {
        "messages": [AIMessage(content=response.content, name="executive_briefing")]
    }


builder = StateGraph(EnterpriseState)

builder.add_node("supervisor", supervisor_node)
builder.add_node("travel_worker", travel_node)
builder.add_node("finance_worker", finance_node)
builder.add_node("policy_worker", policy_node)
builder.add_node("synthesizer", synthesizer_node)

builder.add_edge(START, "supervisor")

builder.add_conditional_edges(
    "supervisor",
    lambda state: state["next"],
    {
        "travel_worker": "travel_worker",
        "finance_worker": "finance_worker",
        "policy_worker": "policy_worker",
        "FINISH": "synthesizer",
    },
)

builder.add_edge("travel_worker", "supervisor")
builder.add_edge("finance_worker", "supervisor")
builder.add_edge("policy_worker", "supervisor")
builder.add_edge("synthesizer", END)

DB_PATH = "multi_agent_memory.db"
conn = sqlite3.connect(DB_PATH, check_same_thread=False)
checkpointer = SqliteSaver(conn)
graph = builder.compile(checkpointer=checkpointer)


def is_new_thread(config: RunnableConfig) -> bool:
    """Checks if the conversation checkpoint is empty (i.e. Turn 1 of a new thread)."""
    state = graph.get_state(config)
    return not state.values.get("messages")


def get_clean_text(content) -> str:
    """Helper to safely extract pure string text from Gemini message payloads."""
    if isinstance(content, list):
        return "".join(
            part.get("text", "") for part in content if isinstance(part, dict)
        )
    return str(content)


if __name__ == "__main__":
    print("=" * 70)
    print("ENTERPRISE MULTI-AGENT COLLABORATION: MULTI-TURN PERSISTENCE")
    print("=" * 70)

    session_config: RunnableConfig = {
        "configurable": {"thread_id": "exec-trip-tokyo-101"},
        "callbacks": get_langfuse_callback(),
    }

    def stream_turn(prompt: str):
        """Helper to run conversation turn and stream active node handoffs."""
        print(f"\nUSER REQUEST:\n{prompt}\n")
        print("-" * 70)

        turn_state: EnterpriseState = {
            "messages": [HumanMessage(content=prompt)],
            "next": "",
            "trip_profile": {},
        }

        for step_chunk in graph.stream(
            turn_state, config=session_config, stream_mode="updates"
        ):
            for node_name, state_update in step_chunk.items():
                print(f"\n[ACTIVE NODE: {node_name.upper()}]")
                if node_name == "supervisor":
                    print(
                        f"Supervisor Decision: Next worker -> {state_update.get('next')}"
                    )
                elif node_name == "synthesizer":
                    last_msg = state_update["messages"][-1]
                    clean_text = get_clean_text(last_msg.content)
                    print(f"\nFINAL EXECUTIVE BRIEFING:\n{clean_text}\n")
                else:
                    last_msg = state_update["messages"][-1]
                    clean_text = get_clean_text(last_msg.content)
                    print(f"Worker Output ({last_msg.name}):\n{clean_text}")

    print("\n>>> EXECUTING TURN 1 (Initial Planning) <<<")
    turn_1_query = (
        "I need to plan a 4-day corporate business trip to Tokyo. "
        "Check the weather in Tokyo, look up our corporate meal allowance policy for Tokyo, "
        "and calculate my total projected budget assuming flights cost 1200 USD and using whatever "
        "daily per-diem rate our company policy allows."
    )

    stream_turn(turn_1_query)

    print("\n" + "=" * 70)
    print(" >>> EXECUTING TURN 2 (Delta Modification via Checkpoint Memory) <<<")
    print("=" * 70)
    turn_2_query = (
        "Good news! The conference got extended. I will be in Tokyo for 7 days instead of 4 days. "
        "Please recalculate my total budget."
    )
    stream_turn(turn_2_query)

    print("\n" + "=" * 70)
    print(" MULTI-TURN PERSISTENT COLLABORATION COMPLETED SUCCESSFULLY!")
    print("=" * 70)
