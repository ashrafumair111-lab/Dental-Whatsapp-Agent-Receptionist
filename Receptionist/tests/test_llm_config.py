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


def test_custom_llm_selected_with_groq_fallback(monkeypatch):
    monkeypatch.setenv("CUSTOM_LLM_BASE_URL", "https://example.invalid/v1")
    monkeypatch.setenv("CUSTOM_LLM_MODEL", "llama3.2:3b")
    monkeypatch.setenv("CUSTOM_LLM_API_KEY", "ollama")
    monkeypatch.setenv("GROQ_API_KEY", "x")
    monkeypatch.delenv("LLM_FALLBACK_MODEL", raising=False)
    built = agent._build_llm()
    assert isinstance(built, llm.FallbackAdapter)
    models = [m.model for m in built._llm_instances]
    assert models[0] == "llama3.2:3b" and len(models) == 2


def test_custom_llm_alone_when_fallback_disabled(monkeypatch):
    monkeypatch.setenv("CUSTOM_LLM_BASE_URL", "https://example.invalid/v1")
    monkeypatch.setenv("CUSTOM_LLM_MODEL", "llama3.2:3b")
    monkeypatch.setenv("LLM_FALLBACK_MODEL", "none")
    built = agent._build_llm()
    assert not isinstance(built, llm.FallbackAdapter) and built.model == "llama3.2:3b"


def test_groq_when_no_custom_url(monkeypatch):
    monkeypatch.setenv("CUSTOM_LLM_BASE_URL", "")
    monkeypatch.setenv("GROQ_API_KEY", "x")
    monkeypatch.setenv("LLM_MODEL", "openai/gpt-oss-120b")
    monkeypatch.setenv("LLM_FALLBACK_MODEL", "openai/gpt-oss-20b")
    built = agent._build_llm()
    assert [m.model for m in built._llm_instances] == ["openai/gpt-oss-120b", "openai/gpt-oss-20b"]
