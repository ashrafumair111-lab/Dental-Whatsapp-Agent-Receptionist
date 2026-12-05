"""Component latency probe for the voice agent (read-only; never books).

Measures, with the keys in .env.local:
  - LLM time-to-first-token (Groq, the agent's own prompt + tools) for a typical turn
  - Cal.com /slots lookup duration (GET only)
  - Deepgram Aura TTS time-to-first-audio

End-of-turn silence and STT finalization need real audio; they are not measured here.

Run:  .venv\\Scripts\\python.exe tools/latency_probe.py [samples]
"""

from __future__ import annotations

import asyncio
import os
import statistics
import sys
import time
from datetime import timedelta

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from dotenv import load_dotenv  # noqa: E402

load_dotenv(".env.local")
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import agent  # noqa: E402
from cal_tools import Cal, now  # noqa: E402
from livekit.agents import utils  # noqa: E402
from livekit.agents.llm import ChatContext  # noqa: E402
from livekit.plugins import deepgram  # noqa: E402


def summary(name: str, xs: list[float]) -> None:
    if not xs:
        print(f"{name:28} no successful samples")
        return
    print(f"{name:28} n={len(xs)} median={statistics.median(xs):.3f}s min={min(xs):.3f}s max={max(xs):.3f}s")


async def llm_ttft(samples: int) -> list[float]:
    assistant = agent.Assistant()
    llm = agent._build_llm()
    out = []
    for _ in range(samples):
        ctx = ChatContext()
        ctx.add_message(role="system", content=assistant.instructions)
        ctx.add_message(role="assistant", content="Hi, this is Mike from the clinic. How may I help you today?")
        ctx.add_message(role="user", content="I'd like a cleaning tomorrow afternoon.")
        t0 = time.perf_counter()
        first = None
        async for chunk in llm.chat(chat_ctx=ctx, tools=list(assistant.tools)):
            d = getattr(chunk, "delta", None)
            if first is None and d is not None and (d.content or d.tool_calls):
                first = time.perf_counter() - t0
        if first is not None:
            out.append(first)
    await llm.aclose()
    await assistant.cal.aclose()
    return out


async def cal_slots(samples: int) -> list[float]:
    cal = Cal()
    out = []
    day = (now() + timedelta(days=1)).date()
    for _ in range(samples):
        t0 = time.perf_counter()
        try:
            await cal.free_slots(day)
            out.append(time.perf_counter() - t0)
        except Exception as err:  # noqa: BLE001
            print("  slots error:", type(err).__name__, str(err)[:80])
    await cal.aclose()
    return out


async def tts_ttfb(samples: int) -> list[float]:
    tts = deepgram.TTS(model=os.environ.get("TTS_EN_MODEL", "aura-2-arcas-en"))
    out = []
    for _ in range(samples):
        t0 = time.perf_counter()
        async for _frame in tts.synthesize("Four PM tomorrow is available. What is your full name?"):
            out.append(time.perf_counter() - t0)
            break
    await tts.aclose()
    return out


async def main() -> None:
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 5
    async with utils.http_context.open():
        summary("LLM TTFT (Groq)", await llm_ttft(n))
        summary("Cal.com /slots", await cal_slots(n))
        summary("Deepgram TTS first audio", await tts_ttfb(n))
    print(f"prompt chars: {len(agent.instructions())}")


if __name__ == "__main__":
    asyncio.run(main())
