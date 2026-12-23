"""Deterministic pre-router. Pure stdlib: no LLM, no network."""

import re
from dataclasses import dataclass

POLICY_CODE = re.compile(r"\b(?:sec|fin)-\d{2,5}\b")
# Concrete subjects: always need policy_worker, even inside a complaint.
POLICY_TOPIC = re.compile(
    r"\b(allowances?|per[- ]diem|lodging|hotel (?:cap|limit)|reimburse\w*|expenses?)\b"
)
# The bare word is weak evidence: ignored when the message is feedback.
POLICY_WORD = re.compile(r"\bpolic(?:y|ies)\b")
WEATHER = re.compile(r"\b(weather|forecast|temperature|raining|rainy)\b")
FEEDBACK = re.compile(
    r"\b(why (?:did|would|do|are) (?:you|u)|you(?: are|'re| were) (?:not supposed|wrong)|"
    r"you should(?: not|n't)|hallucinat\w*|(?:that|this)(?: is|'s| was) (?:wrong|not right|unhelpful)|"
    r"(?:bad|wrong) answer)\b"
)
OFF_TOPIC = re.compile(
    r"\b(recipes?|bake|cooking|homework|equation|javascript|python|poem|jokes?|trivia|"
    r"capital of|write (?:me )?(?:some |a )?(?:code|script|essay|story))\b"
)
TRAVEL = re.compile(r"\b(trip|travel\w*|flights?|budget)\b")
GREETING = re.compile(
    r"(?:(?:hi|hello|hey|good (?:morning|afternoon|evening)|thanks|thank you|sorry|bye)"
    r"(?: there| team| so much)?[\s!.,]*)+(?:my name is [a-z]+[\s!.]*)?"
)

REPLIES = {
    "greeting": "Hello! I can help with company policy, travel, weather and trip budgets. What do you need?",
    "chitchat_or_feedback": "Sorry about that, and thanks for flagging it. I'm meant to stick to company "
    "policy, travel, weather and trip budgets. What can I check for you?",
    "out_of_scope": "That one's outside what I can help with here. I cover company policy, travel, "
    "weather and trip budgets.",
}


@dataclass(frozen=True)
class Route:
    intent: str | None  # None means: ask the LLM router
    required: tuple[str, ...] = ()


def classify_fast(text: str) -> Route:
    q = text.lower().replace("\u2019", "'").strip()
    feedback = bool(FEEDBACK.search(q))
    off_topic = bool(OFF_TOPIC.search(q))
    required = []
    if (
        POLICY_CODE.search(q)
        or POLICY_TOPIC.search(q)
        or (POLICY_WORD.search(q) and not feedback and not off_topic)
    ):
        required.append("policy_worker")
    if WEATHER.search(q) and not feedback:
        required.append("travel_worker")
    if required:
        return Route("mixed" if off_topic else "in_scope", tuple(required))
    if GREETING.fullmatch(q):
        return Route("greeting")
    if feedback:
        return Route("chitchat_or_feedback")
    if off_topic and not TRAVEL.search(q):
        return Route("out_of_scope")
    return Route(None)


def has_number(text: str) -> bool:
    """Digits that are not part of a policy code (SEC-401 is not a budget input)."""
    return bool(re.search(r"\d", POLICY_CODE.sub("", text.lower())))
