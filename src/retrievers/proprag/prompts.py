"""Entity (NER) and proposition extraction prompts — transcribed VERBATIM from the
ACTIVE templates in the reference pipeline (ReLink-Inc/PropRAG). The runtime uses
``EnhancedOpenIE``, which renders:
  - NER          -> prompts/templates/ner_expanded.py  (broad extraction, key "entities",
                    one-shot; identical to paper Fig.4)
  - propositions -> prompts/templates/proposition_extraction.py (system prompt with TWO
                    embedded worked examples + a single user frame; the separate few-shot
                    turns are commented out, but the examples live inside the system text)
Confirmed by reading enhanced_openie.py / proposition_extraction.py and both template files.
"""

# ---------- Entity / NER  (prompts/templates/ner_expanded.py) ----------

NER_SYSTEM = (
    "Your task is to extract entities from the given paragraph. \n"
    "Respond with a JSON dictionary only, with a \"entities\" key that maps to an non-empty list of entities.\n"
    "All named entities and dates must be included in the list.\n"
    "All generic entities important to the theme of the passage must be included in the list.\n"
    "All entities that is involved in a predicate relation to the above entities must be included in the list.\n"
    "All dates must be included in the list.\n"
)

NER_DEMO_PASSAGE = (
    "Radio City\n"
    "Radio City is India's first private FM radio station and was started on 3 July 2001.\n"
    "It plays Hindi, English and regional songs.\n"
    "Radio City recently forayed into New Media in May 2008 with the launch of a music "
    "portal - PlanetRadiocity.com that offers music related news, videos, songs, and "
    "other music-related features."
)
NER_DEMO_OUTPUT = (
    '{"entities":\n'
    '    ["Radio City", "India", "private FM radio station", "3 July 2001", "Hindi", '
    '"English", "New Media", "May 2008", "PlanetRadiocity.com", "music portal", "news", '
    '"videos", "songs"]\n}\n'
)


def entity_messages(passage: str) -> list[dict]:
    return [
        {"role": "system", "content": NER_SYSTEM},
        {"role": "user", "content": NER_DEMO_PASSAGE},
        {"role": "assistant", "content": NER_DEMO_OUTPUT},
        {"role": "user", "content": passage},
    ]


# ---------- Proposition extraction  (prompts/templates/proposition_extraction.py) ----------
# The system prompt itself carries the two worked examples (Apple/M1, iPhone15/USB-C).

PROP_SYSTEM = """Your task is to analyze text passages and break them down into precise, atomic propositions using a specified list of named entities. A proposition is a fully contextualized statement that expresses a single unit of meaning with complete specificity about the relationships described.

For each proposition:
1. Extract a complete, standalone statement that preserves the full context
2. Use ONLY the entities provided in the named_entities list - do not introduce new entities
3. Ensure each proposition contains only ONE claim or relationship
4. Be extremely specific about which entities are involved in each relationship
5. Maintain clear causal connections between related statements

Respond with a JSON object containing a list of propositions, where each proposition is an object with:
- "text": The full proposition text as a complete, contextualized statement
- "entities": An array of entities from the named_entities list that appear in that proposition

Critical Guidelines:
- ONLY use entities from the provided named_entities list
- Make relationships explicit and specific - clarify exactly which entities relate to which other entities
- Clarify precisely which entity a modifier applies to (e.g., specify which product had "80% improvement")
- Establish clear connections between related facts (e.g., "Adobe optimized their applications FOR THE M1 CHIP")
- Connect comparative statements to their specific reference points (e.g., "Adobe's applications on the M1 chip improved by 80% compared to Intel-based Macs")
- Preserve temporal information and causal relationships between events
- Make each proposition stand alone with all necessary context
- Include ALL relevant entities from the named_entities list in both the proposition text and entities array
- Ensure the collection of propositions captures ALL meaningful information in the passage

Example 1:
Passage: In 2020, after Apple launched the M1 chip, major software companies like Adobe optimized their applications, improving performance by up to 80% compared to Intel-based Macs.

Named entities: ["Apple", "M1 chip", "2020", "Adobe", "Adobe's applications", "Intel-based Macs", "80% performance improvement"]

{
  "propositions": [
    {
      "text": "Apple launched the M1 chip in 2020.",
      "entities": ["Apple", "M1 chip", "2020"]
    },
    {
      "text": "Adobe optimized their applications specifically for the M1 chip after its launch.",
      "entities": ["Adobe", "Adobe's applications", "M1 chip"]
    },
    {
      "text": "Adobe's applications running on the M1 chip improved performance by up to 80% compared to the same applications running on Intel-based Macs.",
      "entities": ["Adobe", "Adobe's applications", "M1 chip", "80% performance improvement", "Intel-based Macs"]
    }
  ]
}


Example 2:
Passage: In September 2023, Apple replaced the Lightning connector with USB-C on the iPhone 15, after the European Union passed regulations requiring all mobile devices to use a standardized charging port.

Named entities: ["Apple", "Lightning connector", "USB-C connector", "iPhone 15", "European Union", "regulations", "standardized charging port", "mobile devices", "September 2023"]

{
  "propositions": [
    {
      "text": "The iPhone 15 uses a USB-C connector instead of the Lightning connector.",
      "entities": ["iPhone 15", "USB-C connector", "Lightning connector"]
    },
    {
      "text": "The European Union passed regulations requiring all mobile devices to use a standardized charging port.",
      "entities": ["European Union", "regulations", "mobile devices", "standardized charging port"]
    },
    {
      "text": "Apple changed from Lightning to USB-C on the iPhone 15 due to the European Union regulations in September 2023.",
      "entities": ["Apple", "Lightning connector", "USB-C connector", "iPhone 15", "European Union", "regulations", "September 2023"]
    }
  ]
}"""

PROP_FRAME = "\nPassage:\n```\n{passage}\n```\n\nNamed entities: {named_entities}"


def proposition_messages(passage: str, entities: list[str]) -> list[dict]:
    import json
    return [
        {"role": "system", "content": PROP_SYSTEM},
        {"role": "user", "content": PROP_FRAME.format(passage=passage,
                                                       named_entities=json.dumps(entities, ensure_ascii=False))},
    ]
