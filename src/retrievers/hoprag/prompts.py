"""HopRAG prompts (LIU-Hao-2002/HopRAG, config.py) — adapted to our LLM client.

Three index/online prompts, paraphrased from the reference templates (Fig 4/5/8 of the
paper, arXiv:2502.12442):
  - incoming ("fixed"/answerable) question generation: answers lie INSIDE the passage
  - outgoing ("pending") question generation: answers lie OUTSIDE the passage (point to others)
  - judge (reasoning-augmented traversal): classify a passage's relevance to the query into
    one of three tiers.
All return strict JSON so LLMClient.chat_json can parse them.
"""
from __future__ import annotations

_INCOMING_SYS = (
    "You are an investigative journalist. Given a passage, write self-contained questions "
    "whose answers are found EXCLUSIVELY and completely within the passage itself. "
    "Each question must be answerable using only the passage. Avoid yes/no questions."
)
_OUTGOING_SYS = (
    "You are an investigative journalist. Given a passage, write follow-up questions that the "
    "passage naturally RAISES but does NOT answer — their answers require other, related "
    "passages. Favor causal, temporal, comparative or sequential follow-ups about entities the "
    "passage mentions. Do NOT ask things answerable from the passage itself."
)
_JUDGE_SYS = (
    "You are a question-answering assistant deciding whether a passage helps answer a question. "
    "Classify the passage into exactly one of: "
    "'Relevant and Necessary' (directly helps answer the main question), "
    "'Indirectly Relevant' (about a related entity/step, may lead toward the answer), "
    "'Completely Irrelevant' (does not help)."
)


def incoming_question_messages(passage: str, n: int = 2) -> list[dict]:
    user = (f"Passage:\n{passage}\n\n"
            f"Write at least {n} questions answerable ONLY from this passage. "
            'Respond strictly as JSON: {"questions": ["...", "..."]}')
    return [{"role": "system", "content": _INCOMING_SYS}, {"role": "user", "content": user}]


def outgoing_question_messages(passage: str, m: int = 4) -> list[dict]:
    user = (f"Passage:\n{passage}\n\n"
            f"Write at least {m} follow-up questions this passage RAISES but does NOT answer "
            "(answers must require other passages). "
            'Respond strictly as JSON: {"questions": ["...", "..."]}')
    return [{"role": "system", "content": _OUTGOING_SYS}, {"role": "user", "content": user}]


def judge_messages(main_question: str, passage: str) -> list[dict]:
    user = (f"Main question: {main_question}\n\nPassage:\n{passage}\n\n"
            'Classify the passage. Respond strictly as JSON: {"decision": "<one of the three labels>"}')
    return [{"role": "system", "content": _JUDGE_SYS}, {"role": "user", "content": user}]
