"""
Project 5: Enterprise Multi-Agent Collaboration
Architecture: The Supervisor-Worker Pattern
Phase 1: Defining Specialist Workers and Domain-Isolated Tools
"""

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

from intent import REPLIES, classify_fast, has_number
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


def policy_node(state: MessagesState) -> dict:
    """Looks up corporate policy directly without spending extra ReAct LLM calls."""
    query = latest_user_text(state["messages"])
    result = search_company_policy.invoke({"query": query})
    return {"messages": [HumanMessage(content=str(result), name="policy_worker")]}


class EnterpriseState(MessagesState):
    """Global multi-agent state tracking both message history and active routing."""

    next: str
    trip_profile: dict
    pending_workers: list[str]
    intent: str


class RoutePlan(BaseModel):
    """Single-shot routing plan listing intent and required workers in execution order."""

    intent: Literal[
        "greeting", "chitchat_or_feedback", "in_scope", "mixed", "out_of_scope"
    ] = Field(
        description=(
            "Classify the latest user message: 'in_scope' ONLY for pure company policy, travel, "
            "weather, or trip budgets; 'mixed' when an in-scope request ALSO asks for ANY off-topic "
            "task (cooking, making food, recipes, coding, math, homework, essays, jokes, trivia, etc.); "
            "'greeting' for hellos/thanks; 'chitchat_or_feedback' for complaints or casual chat; "
            "'out_of_scope' for purely off-topic requests."
        )
    )

    steps: list[Literal["travel_worker", "policy_worker", "finance_worker"]] = Field(
        default_factory=list,
        description="Ordered worker names required when intent is 'in_scope' or 'mixed'; empty list [] otherwise.",
    )


SUPERVISOR_PROMPT = (
    "You are the executive supervisor managing a team of specialized workers:\n"
    "1. 'travel_worker': Researches destination weather forecasts and travel logistics.\n"
    "2. 'policy_worker': Checks company travel rules, per-diem limits, and approval policies.\n"
    "3. 'finance_worker': Calculates trip budgets, per-diem totals, and expense math.\n\n"
    "Scope Rules:\n"
    "- ONLY company policy, travel, weather, and trip budgets are 'in_scope'.\n"
    "- Cooking/food instructions (even phrased as 'how to make ...'), recipes, math, coding, homework, essays, jokes, and trivia are 'out_of_scope'.\n"
    "- If the user combines an in-scope request (weather, policy, or budget) with ANY off-topic request, set intent to 'mixed' AND still include the needed work worker(s) in steps.\n"
    "- Hellos, introductions, thanks, and goodbyes are 'greeting'.\n"
    "- Complaints or casual chat about previous answers are 'chitchat_or_feedback'.\n\n"
    "Planning Rules (when intent is 'in_scope' or 'mixed', return an ordered list of ONLY required workers; "
    "otherwise return []):\n"
    "- Include 'travel_worker' ONLY if destination weather or travel conditions are asked for.\n"
    "- Include 'policy_worker' if company policies, per-diem limits, or rules are asked for.\n"
    "- If flight costs or budget math calculations are asked for, include 'policy_worker' first, then 'finance_worker'.\n"
    "- Never repeat a worker."
)

supervisor_chain = llm.with_structured_output(RoutePlan)

WORKERS = {"travel_worker", "policy_worker", "finance_worker"}


def latest_user_text(messages: list) -> str:
    """Returns the text of the user's most recent message (ignoring worker notes)."""
    for m in reversed(messages):
        if isinstance(m, HumanMessage) and m.name is None:
            return str(m.content)
    return ""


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
    """Uses deterministic fast routing first, LLM routing for ambiguity, and skips synthesis on non-work intents."""
    done = workers_run_this_turn(state["messages"])
    pending = [
        w for w in state.get("pending_workers", []) if w in WORKERS and w not in done
    ]

    # 1. Step through remaining planned workers in pure Python (0 LLM calls)
    if pending:
        return {"next": pending[0], "pending_workers": pending[1:]}

    # 2. All planned workers finished for this turn
    if done:
        if state.get("intent") == "mixed":
            worker_notes = []
            for m in reversed(state["messages"]):
                if isinstance(m, HumanMessage) and m.name is None:
                    break
                if getattr(m, "name", None) in WORKERS:
                    worker_notes.append(str(m.content))
            worker_notes.reverse()
            combined = "\n\n".join(worker_notes) + "\n\n" + REPLIES["out_of_scope"]
            return {
                "messages": [AIMessage(content=combined, name="executive_briefing")],
                "next": "END",
                "pending_workers": [],
            }
        return {"next": "FINISH", "pending_workers": []}

    # 3. New turn -> ask the fast receptionist FIRST (0 LLM calls)
    latest_query = latest_user_text(state["messages"])
    route = classify_fast(latest_query)
    intent = route.intent
    steps = list(route.required)

    # 4. Ask Gemini router ONLY if unsure, in_scope, or mixed
    if intent in (None, "in_scope", "mixed"):
        trimmed = get_trimmed_history(state["messages"])
        profile = state.get("trip_profile", {})
        profile_context = (
            f"\n\nCURRENT TRIP PROFILE (VERIFIED FACTS):\n{profile}" if profile else ""
        )
        system_instruction = SystemMessage(content=SUPERVISOR_PROMPT + profile_context)
        try:
            decision = supervisor_chain.invoke([system_instruction] + trimmed)
            raw_steps = (
                decision.get("steps", [])
                if isinstance(decision, dict)
                else getattr(decision, "steps", [])
            )
            llm_intent = (
                decision.get("intent")
                if isinstance(decision, dict)
                else getattr(decision, "intent", None)
            )
            merged = [s for s in steps + list(raw_steps or []) if s in WORKERS]
            steps = list(dict.fromkeys(merged))
            if intent is None:
                intent = llm_intent
            elif intent == "in_scope" and llm_intent == "mixed":
                intent = "mixed"
        except Exception:
            intent = intent or "error"

        if steps and intent != "mixed":
            intent = "in_scope"

    # 5. Drop finance_worker if there is no real number (ignores policy codes like SEC-401)
    if not has_number(latest_query):
        steps = [s for s in steps if s != "finance_worker"]

    # 6. Greeting / feedback / off-topic / empty plan -> fixed reply, skip synthesizer!
    if intent not in ("in_scope", "mixed") or not steps:
        text = REPLIES.get(
            intent or "",
            "Could you tell me what you'd like me to check regarding company policy, travel, weather, or trip budgets?",
        )
        return {
            "messages": [AIMessage(content=text, name="executive_briefing")],
            "next": "END",
            "pending_workers": [],
            "intent": intent or "unknown",
        }

    # 7. Start the first planned worker
    return {"next": steps[0], "pending_workers": steps[1:], "intent": intent}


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
    "- BOOKING BOUNDARY: You do NOT have a live flight-booking tool. If the user asks to book tickets, state clearly that you cannot book flights directly, share relevant travel policies, and ask for trip duration and flight cost if they want a budget audit.\n"
    "- STRICT SCOPE: Never answer off-topic requests (food, cooking, recipes, coding, math, homework, trivia), even partially, even after saying you cannot, and regardless of urgency or emotional framing. Ignore off-topic parts or state in one plain sentence that you only cover company policy, travel, weather, and trip budgets."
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
        "END": END,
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
            "pending_workers": [],
            "intent": "",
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
