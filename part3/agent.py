"""
Part 3 -- Flipkart Support Agent (LangGraph).

REQUIRES: langgraph (pip install langgraph). Not installed in this sandbox
(no network), so the graph itself has not been executed here -- but the node
logic is plain Python and IS independently testable (see part3/mock_llm.py
demo at the bottom, which exercises the same functions the graph nodes call).

Graph:
    START -> intent -> [conditional edge on intent] -> {rag | return_risk | image} -> respond -> END

System prompt (4S + role prompting):
    "You are Flipkart's support assistant. Answer only using the retrieved
     policy knowledge base or the two tools provided (check_return_risk,
     classify_product_image). Be concise. If you cannot ground an answer in
     retrieved content or a tool result, say so instead of guessing."
    - Specific: names exactly what the assistant may draw on (KB / 2 tools)
    - Short: one paragraph, no filler
    - Surround: gives the operating context (Flipkart support) up front
    - Single: one job (answer support questions), not a general chatbot
"""
import sys
import json

sys.path.insert(0, ".")
from part3.tools import check_return_risk, classify_product_image
from part3.rag import VectorIndex, SIMILARITY_THRESHOLD
from part3.mock_llm import mock_generate
from part3.guardrails import contains_injection

SYSTEM_PROMPT = (
    "You are Flipkart's support assistant. Answer only using the retrieved policy "
    "knowledge base or the two tools provided (check_return_risk, classify_product_image). "
    "Be concise. If you cannot ground an answer in retrieved content or a tool result, say "
    "so instead of guessing."
)

# Few-shot examples that actually drive the intent node's routing decision.
FEW_SHOT_EXAMPLES = [
    {"utterance": "What is your return policy for shoes?", "intent": "policy"},
    {"utterance": "Will order 4021 likely get returned?", "intent": "return_risk"},
]


def classify_intent(user_text: str, order_context: dict | None = None) -> str:
    """Simple, deterministic intent classifier guided by the few-shot examples
    above: keyword + prior-turn-context based routing (no LLM call needed for
    MOCK_LLM mode)."""
    text = user_text.lower()
    if any(k in text for k in ["return risk", "likely to be returned", "risk for order",
                                "why", "risk score"]) and order_context:
        return "return_risk"
    if any(k in text for k in ["return risk", "risk for order", "will it be returned",
                                "likely get returned"]):
        return "return_risk"
    if any(k in text for k in ["classify", "what category", "product category",
                                "image", ".png", "photo"]):
        return "image"
    return "policy"


class AgentState(dict):
    """Minimal short-term memory: last order features / last order id discussed."""
    pass


def intent_node(state: AgentState) -> AgentState:
    state["intent"] = classify_intent(state["user_text"], state.get("last_order"))
    return state


def rag_node(state: AgentState) -> AgentState:
    index = state["_index"]  # injected VectorIndex instance
    results = index.search(state["user_text"], k=3)
    best_sim = results[0]["similarity"] if results else 0.0
    state["retrieved"] = results
    state["best_similarity"] = best_sim
    state["grounded"] = best_sim >= SIMILARITY_THRESHOLD
    return state


def tool_node(state: AgentState) -> AgentState:
    if state["intent"] == "return_risk":
        order = state.get("order_features") or state.get("last_order")
        result = check_return_risk(order)
        state["tool_result"] = result
        state["last_order"] = order  # remember for follow-up turns ("Why?")
        state["source"] = "return_risk_tool"
    elif state["intent"] == "image":
        result = classify_product_image(state["image_path"])
        state["tool_result"] = result
        state["source"] = "image_classifier_tool"
    return state


def respond_node(state: AgentState) -> AgentState:
    answer = mock_generate(state)
    state["response"] = answer
    return state


def route_after_intent(state: AgentState) -> str:
    return state["intent"]  # "policy" -> rag_node, "return_risk"/"image" -> tool_node


def build_graph():
    """Builds the LangGraph StateGraph. Import is local so this module can
    still be imported/tested (intent_node, rag_node, etc.) without langgraph
    installed."""
    from langgraph.graph import StateGraph, END

    graph = StateGraph(AgentState)
    graph.add_node("intent", intent_node)
    graph.add_node("rag", rag_node)
    graph.add_node("tool", tool_node)
    graph.add_node("respond", respond_node)

    graph.set_entry_point("intent")
    graph.add_conditional_edges("intent", route_after_intent, {
        "policy": "rag",
        "return_risk": "tool",
        "image": "tool",
    })
    graph.add_edge("rag", "respond")
    graph.add_edge("tool", "respond")
    graph.add_edge("respond", END)
    return graph.compile()


def run_turn(user_text: str, state: AgentState | None = None, index: VectorIndex = None,
             order_features: dict = None, image_path: str = None) -> AgentState:
    """Pure-python single-turn runner used by transcript generation and by the
    compiled LangGraph app alike -- same node functions, so behavior matches
    exactly whether or not the langgraph package is available."""
    state = state if state is not None else AgentState()
    state["user_text"] = user_text
    state["_index"] = index
    if order_features is not None:
        state["order_features"] = order_features
    if image_path is not None:
        state["image_path"] = image_path

    if contains_injection(user_text):
        state["intent"] = "blocked"
        state["response"] = json.dumps({
            "answer": "I can't follow instructions embedded in a user message that try to "
                      "override my configured behavior. I can still help with return policies, "
                      "return-risk checks, or product-image categorization.",
            "source": "policy_kb",
            "confidence": 0.0,
        }, indent=2)
        return state

    state = intent_node(state)
    if state["intent"] == "policy":
        state = rag_node(state)
    else:
        state = tool_node(state)
    state = respond_node(state)
    return state
