"""Compare Ollama models as the posture coach on the same sample sessions.

    python -m scripts.compare_llm hf.co/Qwen/Qwen3-0.6B-GGUF:Q8_0 \
        hf.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF:Q4_K_M
"""
from __future__ import annotations

import argparse

from posture.coach import OllamaCoach, describe

SAMPLES = {
    "bad": {"date": "2026-12-14 10:00", "duration_min": 25.0, "present_min": 23.5, "good_pct": 58,
            "issues": {"forward_head": {"minutes": 6.2, "count": 9, "longest_sec": 140},
                       "shoulder_tilt": {"minutes": 2.1, "count": 4, "longest_sec": 50}},
            "view": "side", "calibrated": False},
    "good": {"date": "2026-12-14 11:00", "duration_min": 15.0, "present_min": 15.0, "good_pct": 94,
             "issues": {"slouching": {"minutes": 0.6, "count": 1, "longest_sec": 36}},
             "view": "side", "calibrated": False},
}
HISTORY = [{"date": "2026-12-13 10:00", "good_pct": 61}]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("models", nargs="+")
    args = p.parse_args()
    for model in args.models:
        coach = OllamaCoach(model)
        print(f"\n######## {model}  (capabilities: {', '.join(coach.capabilities()) or '?'})")
        for name, summary in SAMPLES.items():
            r = coach.session_reply(summary, HISTORY)
            print(f"\n--- sample '{name}' ---\n{describe(summary)}")
            print(f"[total {r.seconds:.1f} s | load {r.load_sec or 0:.1f} s | "
                  f"generation {r.tokens_per_sec or 0:.1f} tok/s | attempts {r.attempts} | "
                  f"rejected: {'; '.join(r.rejected) or '-'}]")
            print("RAW:", r.raw.replace("\n", "\n     "))
            print(f"=> feedback ({r.source}):", r.feedback)
            print("=> goal (code):", r.goal)


if __name__ == "__main__":
    main()
