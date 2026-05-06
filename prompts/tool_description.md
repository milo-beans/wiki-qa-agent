This tool searches English Wikipedia and returns the top matching article based on the query.

Wikipedia is a strong source but not authoritative. It's strongest on notable entities and well-documented events. Recency varies sharply by category. It's fast for elections, awards, deaths, and championship outcomes. It's slower for niche or rapidly evolving topics. The system prompt governs when to call this tool. This description covers how to call it well and how to interpret the result.

**Query construction:** Pass the entity name or topic as a noun phrase, not a full natural-language question. Wikipedia's search index ranks on entity match, not natural-language semantics.

- Prefer: "the wiltern", "japan prime minister", "kenneth walker nfl"
- Avoid: "who is the current prime minister of japan", "what's the seating capacity of the wiltern"

Returns a JSON object with these fields:

- title: the article's canonical title (string, or null if no match was found)
- url: link to the article (string, or null)
- extract: plain-text article body, capped at ~1000 words (string)
- extract_word_count: number of words in the returned extract (integer)
- is_thin: true if the article is a stub or under ~200 words — treat as low-signal (boolean)
- is_disambiguation: true if the result is a disambiguation page; the extract itself lists the candidate senses (boolean)
- alt_titles: up to 5 alternative article titles from the same search (array of strings). If the top-1 result is the wrong sense, use these to identify the right article — do not fire a second search.
