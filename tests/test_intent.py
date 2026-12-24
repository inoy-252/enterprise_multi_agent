import pytest

from intent import classify_fast, has_number


@pytest.mark.parametrize(
    "text,intent",
    [
        ("can you teach me the recipe of chocolate cake", "out_of_scope"),
        ("pasta recipe", "out_of_scope"),
        (
            "you are not supposed to answer questions like these it goes against your company policy "
            "so why would you hallucinate",
            "chitchat_or_feedback",
        ),
        ("why did you answer that?", "chitchat_or_feedback"),
        ("Hi there!", "greeting"),
        ("Hello, my name is Yasir.", "greeting"),
    ],
)
def test_no_workers(text, intent):
    r = classify_fast(text)
    assert (r.intent, r.required) == (intent, ())


@pytest.mark.parametrize(
    "text",
    [
        "What does SEC-401 say?",
        "What's your remote work policy?",
        "You're wrong, what is the hotel cap?",
        "why did you say FIN-501 allows that?",
        "hi, what is the per diem?",
    ],
)
def test_policy_never_skipped(text):
    assert "policy_worker" in classify_fast(text).required


def test_mixed():
    assert classify_fast("Check SEC-402 and give me a cake recipe").intent == "mixed"


def test_ambiguous_goes_to_llm():
    assert classify_fast("what about 5 days instead?").intent is None


def test_policy_code_is_not_a_number():
    assert not has_number("budget under SEC-401")
    assert has_number("3 days, flight 500")


@pytest.mark.parametrize(
    "text",
    [
        "budget for my trip to a Python conference",
        "book a flight to a cooking expo",
    ],
)
def test_travel_with_off_topic_word_is_not_refused(text):
    assert classify_fast(text).intent is None
