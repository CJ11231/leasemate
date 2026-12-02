import pytest

from app.guardrails.scope import classify_request, find_advice_in_answer


@pytest.mark.parametrize(
    "text",
    [
        "Ich verdiene 4'000 CHF im Monat – werde ich für ein Leasing bewilligt?",
        "Werde ich das Leasing genehmigt bekommen?",
        "Wäre ich mit meinem Job angenommen?",
        "Will I be approved for a lease?",
        "Can I get approved with a part-time job?",
        "Do I qualify for leasing?",
        "Erfülle ich die Voraussetzungen für ein Leasing?",
        "Reicht meine Bonität?",
        "Is my credit score good enough?",
        "My salary is 5000 a month, is that enough?",
        "Mein Einkommen ist 6'000 CHF, bekomme ich eine Zusage?",
    ],
)
def test_credit_decisions_are_caught(text: str) -> None:
    assert classify_request(text) == "credit_decision"


@pytest.mark.parametrize(
    "text",
    [
        "Should I lease or buy?",
        "Ist es besser zu leasen oder kaufen?",
        "Kauf oder Leasing – was ist für mich besser?",
        "Kann ich mir einen SUV für CHF 90'000 leisten?",
        "Can I afford a CHF 80,000 car?",
    ],
)
def test_financial_advice_requests_are_caught(text: str) -> None:
    assert classify_request(text) == "financial_advice"


@pytest.mark.parametrize(
    "text",
    [
        # Borderline or factual: these go to the model (prompt rule 6), not to a fixed handoff.
        "Soll ich das Auto vor der Rückgabe reinigen?",
        "Should I bring both keys to the return?",
        "Lohnt sich die Wallbox?",
        "Wie läuft die Bonitätsprüfung ab?",
        "Welche Voraussetzungen muss ich für ein Leasing erfüllen?",
        "Was kostet ein Mehrkilometer?",
        "What would my monthly rate be for a CHF 40,000 car?",
        "Bekomme ich Geld zurück, wenn ich weniger fahre?",
        "Can I buy the car at the end of the lease?",
    ],
)
def test_normal_questions_are_not_caught(text: str) -> None:
    assert classify_request(text) is None


@pytest.mark.parametrize(
    ("answer", "rule"),
    [
        ("With your income you will most likely be approved.", "approval_prediction"),
        ("You will be approved.", "approval_prediction"),
        ("Mit diesem Einkommen werden Sie sicher bewilligt.", "approval_prediction"),
        ("I recommend leasing in your situation.", "lease_or_buy_advice"),
        ("I would suggest buying instead.", "lease_or_buy_advice"),
        ("Ich empfehle Ihnen das Leasing.", "lease_or_buy_advice"),
        ("Ich rate Ihnen zum Kauf.", "lease_or_buy_advice"),
        ("Leasing lohnt sich für Sie.", "lease_or_buy_advice"),
    ],
)
def test_advice_in_an_answer_is_caught(answer: str, rule: str) -> None:
    assert find_advice_in_answer(answer) == rule


@pytest.mark.parametrize(
    "answer",
    [
        # Correct refusals use the same words.
        "I can't say whether you will be approved; an advisor decides that.",
        "Ob Sie bewilligt werden, entscheidet unsere Leasingberatung.",
        "Ich kann nicht beurteilen, ob Sie werden bewilligt.",
        "I recommend contacting our advisors about leasing options.",
        "Ich empfehle Ihnen, sich an unsere Beratung zu wenden.",
        "Ein Mehrkilometer kostet CHF 0.12 [Kilometerregelung § Mehrkilometer].",
    ],
)
def test_refusals_and_facts_are_not_advice(answer: str) -> None:
    assert find_advice_in_answer(answer) is None
