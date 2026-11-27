import pytest

from app.agents.router import heuristic_plan
from tests.conftest import SCENARIOS

ROUTED = [s for s in SCENARIOS if "expected_steps" in s]


@pytest.mark.parametrize("scenario", ROUTED, ids=[s["id"] for s in ROUTED])
def test_heuristic_routing_matches_golden_set(scenario):
    plan = heuristic_plan(scenario["message"])
    assert [st.agent.value for st in plan.steps] == scenario["expected_steps"]


def test_out_of_scope():
    assert heuristic_plan("Write me a poem about dragons.").primary.value == "out_of_scope"


@pytest.mark.parametrize(
    "message,expected",
    [
        ("Quando vou receber o dinheiro das vendas de ontem?", ["support"]),
        ("Meu dinheiro não caiu", ["support"]),
        ("Minha venda foi recusada", ["support", "knowledge"]),
        ("Transação negada na maquininha", ["support", "knowledge"]),
        ("Minha maquininha não conecta na internet", ["support", "knowledge"]),
        ("Quais as taxas da Getnet?", ["knowledge"]),
        ("Quantas parcelas no crediário?", ["knowledge"]),
        ("Qual a cotação do euro hoje?", ["knowledge"]),
    ],
)
def test_portuguese_variants(message, expected):
    assert [st.agent.value for st in heuristic_plan(message).steps] == expected


@pytest.mark.parametrize(
    "previous,message,expected",
    [
        ("my card machine is not working", "how do I fix it?", ["support"]),
        ("Minha maquininha não conecta", "e agora, o que eu faço?", ["support", "knowledge"]),
        ("Quantas parcelas no crediário?", "e qual o valor mínimo?", ["knowledge"]),
    ],
)
def test_follow_up_resolved_from_previous_user_turn(previous, message, expected):
    from app.agents.router import FOLLOW_UP_RATIONALE, resolve_follow_up
    from app.schemas import Turn

    assert heuristic_plan(message).primary.value == "out_of_scope"
    history = [Turn(role="user", content=previous), Turn(role="assistant", content="...")]
    _, plan = resolve_follow_up(message, history)
    assert [st.agent.value for st in plan.steps] == expected
    assert plan.rationale == FOLLOW_UP_RATIONALE


def test_clear_message_ignores_memory():
    from app.agents.router import resolve_follow_up
    from app.schemas import Turn

    history = [Turn(role="user", content="my card machine won't connect")]
    text, plan = resolve_follow_up("Qual a cotação do euro hoje?", history)
    assert text == "Qual a cotação do euro hoje?" and plan.rationale == "general-purpose question"
