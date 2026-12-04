"""NER + OpenIE (triple) extraction prompts, transcribed from the reference
HippoRAG v1 legacy implementation (OSU-NLP-Group/HippoRAG @legacy,
src/openie_extraction_instructions.py). Two-stage per passage:
  1. NER  -> {"named_entities": [...]}
  2. OpenIE (conditioned on the NER list) -> {"triples": [[s, r, o], ...]}
The query-time NER reuses the same NER prompt. One-shot Radio City example, verbatim.
"""

_RADIO_CITY = (
    "Radio City\n"
    "Radio City is India's first private FM radio station and was started on 3 July 2001.\n"
    "It plays Hindi, English and regional songs.\n"
    "Radio City recently forayed into New Media in May 2008 with the launch of a music "
    "portal - PlanetRadiocity.com that offers music related news, videos, songs, and "
    "other music-related features."
)
_RADIO_CITY_NES = (
    '{"named_entities": ["Radio City", "India", "3 July 2001", "Hindi", "English", '
    '"May 2008", "PlanetRadiocity.com"]}'
)

# ---------- NER (passage and query) ----------
NER_SYSTEM = ("Your task is to extract named entities from the given paragraph. "
              "Respond with a JSON list of entities.")


def ner_messages(passage: str) -> list[dict]:
    return [
        {"role": "system", "content": NER_SYSTEM},
        {"role": "user", "content": f"Paragraph:\n```\n{_RADIO_CITY}\n```"},
        {"role": "assistant", "content": _RADIO_CITY_NES},
        {"role": "user", "content": f"Paragraph:\n```\n{passage}\n```"},
    ]


# ---------- Query NER (retrieval) — DIFFERENT prompt from passage NER (paper Fig.8 / ner_query.py) ----------
QUERY_NER_SYSTEM = "You're a very effective entity extraction system."
_QUERY_NER_DEMO_USER = (
    "Please extract all named entities that are important for solving the questions below.\n"
    "Place the named entities in json format.\n\n"
    "Question: Which magazine was started first Arthur's Magazine or First for Women?"
)
_QUERY_NER_DEMO_OUT = '{"named_entities": ["First for Women", "Arthur\'s Magazine"]}'


def query_ner_messages(question: str) -> list[dict]:
    return [
        {"role": "system", "content": QUERY_NER_SYSTEM},
        {"role": "user", "content": _QUERY_NER_DEMO_USER},
        {"role": "assistant", "content": _QUERY_NER_DEMO_OUT},
        {"role": "user", "content": f"Question: {question}"},
    ]


# ---------- OpenIE triple extraction (post-NER) ----------
OPENIE_SYSTEM = (
    "Your task is to construct an RDF (Resource Description Framework) graph from the "
    "given passages and named entity lists. \n"
    "Respond with a JSON list of triples, with each triple representing a relationship "
    "in the RDF graph. \n\n"
    "Pay attention to the following requirements:\n"
    "- Each triple should contain at least one, but preferably two, of the named entities "
    "in the list for each passage.\n"
    "- Clearly resolve pronouns to their specific names to maintain clarity."
)

_OPENIE_DEMO_TRIPLES = (
    '{"triples": ['
    '["Radio City", "located in", "India"], '
    '["Radio City", "is", "private FM radio station"], '
    '["Radio City", "started on", "3 July 2001"], '
    '["Radio City", "plays songs in", "Hindi"], '
    '["Radio City", "plays songs in", "English"], '
    '["Radio City", "forayed into", "New Media"], '
    '["Radio City", "launched", "PlanetRadiocity.com"], '
    '["PlanetRadiocity.com", "launched in", "May 2008"], '
    '["PlanetRadiocity.com", "is", "music portal"], '
    '["PlanetRadiocity.com", "offers", "news"], '
    '["PlanetRadiocity.com", "offers", "videos"], '
    '["PlanetRadiocity.com", "offers", "songs"]'
    ']}'
)

_OPENIE_FRAME = ("Convert the paragraph into a JSON dict, it has a named entity list and a "
                 "triple list.\nParagraph:\n```\n{passage}\n```\n\n{ner_json}")


def openie_messages(passage: str, named_entities: list[str]) -> list[dict]:
    import json
    demo_user = _OPENIE_FRAME.format(passage=_RADIO_CITY, ner_json=_RADIO_CITY_NES)
    user = _OPENIE_FRAME.format(passage=passage,
                                ner_json=json.dumps({"named_entities": named_entities}, ensure_ascii=False))
    return [
        {"role": "system", "content": OPENIE_SYSTEM},
        {"role": "user", "content": demo_user},
        {"role": "assistant", "content": _OPENIE_DEMO_TRIPLES},
        {"role": "user", "content": user},
    ]
