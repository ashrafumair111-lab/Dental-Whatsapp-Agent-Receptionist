"""Deterministic tests: LLM provider selection and history trimming (no network)."""

from __future__ import annotations

import agent
from livekit.agents import llm


def _ctx(turns: int) -> llm.ChatContext:
    c = llm.ChatContext()
    c.add_message(role="system", content="INSTRUCTIONS")
    for i in range(turns):
        c.add_message(role="user", content=f"user {i}")
        if i == 0:
            c.items.append(llm.FunctionCall(call_id="c0", name="check_availability", arguments="{}"))
            c.items.append(llm.FunctionCallOutput(call_id="c0", name="check_availability", output="AVAILABLE",
                                                  is_error=False))
        c.add_message(role="assistant", content=f"mike {i}")
    return c


def test_short_history_untouched():
    c = _ctx(4)
    assert agent.trim_history(c, 6, "facts") is c


def test_trim_keeps_last_turns_instructions_and_older_caller_lines():
    c = _ctx(10)
    out = agent.trim_history(c, 6, "BOOKED: x.")
    users = [it.text_content for it in out.items if it.type == "message" and it.role == "user"]
    assert users == [f"user {i}" for i in range(4, 10)]
    assert out.items[0].text_content == "INSTRUCTIONS"
    note = out.items[1].text_content
    assert note.startswith("CALL NOTES") and "user 0 | user 1 | user 2 | user 3" in note and "BOOKED: x." in note
    # the dropped tool call and its output go together; no orphaned output remains
    kinds = [it.type for it in out.items]
    assert "function_call" not in kinds and "function_call_output" not in kinds
    assert len(c.items) == 1 + 10 * 2 + 2  # stored history is not mutated


def test_trim_never_orphans_tool_output_inside_kept_turns():
    c = _ctx(7)  # turn 0 has the tool call; keep 7 -> nothing dropped
    assert agent.trim_history(c, 7) is c
    out = agent.trim_history(_ctx(7), 6)
    ids_call = {it.call_id for it in out.items if it.type == "function_call"}
    ids_out = {it.call_id for it in out.items if it.type == "function_call_output"}
    assert ids_call == ids_out


def _env(monkeypatch, **kv):
    monkeypatch.setenv("LIVEKIT_API_KEY", "lk-test")       # inference.LLM needs creds to construct; no call is made
    monkeypatch.setenv("LIVEKIT_API_SECRET", "lk-secret")
    for k in ("CUSTOM_LLM_BASE_URL", "LLM_ORDER", "INFERENCE_LLM_MODEL", "GROQ_API_KEY"):
        monkeypatch.delenv(k, raising=False)
    for k, v in kv.items():
        monkeypatch.setenv(k, v)


def _models(built):
    return [m.model for m in built._llm_instances] if isinstance(built, llm.FallbackAdapter) else [built.model]


def test_default_chain_groq_first_then_livekit(monkeypatch):
    _env(monkeypatch, GROQ_API_KEY="x", LLM_MODEL="openai/gpt-oss-120b")
    assert _models(agent._build_llm()) == ["openai/gpt-oss-120b", "google/gemma-4-31b-it"]


def test_livekit_first_when_asked(monkeypatch):
    _env(monkeypatch, GROQ_API_KEY="x", LLM_MODEL="openai/gpt-oss-120b", LLM_ORDER="inference")
    assert _models(agent._build_llm()) == ["google/gemma-4-31b-it", "openai/gpt-oss-120b"]


def test_custom_llm_first(monkeypatch):
    _env(monkeypatch, CUSTOM_LLM_BASE_URL="https://example.invalid/v1", CUSTOM_LLM_MODEL="llama3.2:3b",
         GROQ_API_KEY="x", LLM_MODEL="openai/gpt-oss-120b")
    assert _models(agent._build_llm()) == ["llama3.2:3b", "openai/gpt-oss-120b", "google/gemma-4-31b-it"]


def test_inference_disabled_groq_alone(monkeypatch):
    _env(monkeypatch, GROQ_API_KEY="x", LLM_MODEL="openai/gpt-oss-120b", INFERENCE_LLM_MODEL="none")
    assert _models(agent._build_llm()) == ["openai/gpt-oss-120b"]


def test_one_question_filter_handles_urdu_question_mark():
    text, done = agent._cut_after_question("کیا یہ درست ہے؟ اور", 0)
    assert done and text.endswith("؟")


def test_reply_language_detection():
    assert agent.reply_language("جی ہاں") == "ur"
    assert agent.reply_language("Sure, tomorrow at four works.") == "en"
    assert agent.reply_language("OK") is None
