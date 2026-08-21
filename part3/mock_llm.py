"""
Deterministic, template-based response generator. Given the agent state
(retrieved KB chunks and/or tool output), composes the final structured
JSON answer with zero network calls and zero API keys. This is the default
mode and is what every graded transcript is run against
(USE_LIVE_LLM=1 would be required to opt into an optional live-LLM path,
which is not implemented here since it is explicitly optional per spec).
"""
import json


def mock_generate(state: dict) -> str:
    intent = state["intent"]

    if intent == "policy":
        if not state.get("grounded"):
            payload = {
                "answer": (
                    f"I can't find a policy document closely matching your question "
                    f"(best retrieved similarity {state['best_similarity']:.3f} is below the "
                    f"configured threshold {state.get('_threshold', 0.35)}), so I won't guess. "
                    "Could you rephrase, or ask about a specific category's return window, "
                    "refund timeline, or delivery SLA?"
                ),
                "source": "policy_kb",
                "confidence": round(state["best_similarity"], 4),
            }
        else:
            top = state["retrieved"][0]
            # deterministic template composition from the retrieved chunk text
            answer = f"According to our {top['document_title']} policy: {top['text']}"
            payload = {"answer": answer, "source": "policy_kb",
                       "confidence": round(state["best_similarity"], 4)}

    elif intent == "return_risk":
        r = state["tool_result"]
        payload = {
            "answer": (
                f"This order has an estimated return probability of {r['predicted_probability']} "
                f"and falls in the {r['risk_bucket']} risk bucket. {r['explanation']}"
            ),
            "source": "return_risk_tool",
            "confidence": r["predicted_probability"],
        }

    elif intent == "image":
        r = state["tool_result"]
        payload = {
            "answer": f"This looks like a {r['predicted_category']} (confidence {r['confidence']}).",
            "source": "image_classifier_tool",
            "confidence": r["confidence"],
        }

    else:
        payload = {"answer": "I couldn't determine what you're asking.", "source": "policy_kb",
                   "confidence": 0.0}

    assert payload["source"] in {"policy_kb", "return_risk_tool", "image_classifier_tool"}
    return json.dumps(payload, indent=2)
