# Extractive Reading Comprehension (SQuAD) Skill

## Objective
Given a question and a reference passage, extract the exact, minimal contiguous text span from the passage that completely and directly answers the question.

## Core Principles
1. **Verbatim Extraction Only**: Copy the exact substring directly from the supplied passage. Never paraphrase, summarize, reword, or combine discontinuous fragments into a newly written sentence.
2. **Shortest Complete Span**: Output only the shortest text span that fully answers the question—no conversational filler, no explanation, no preamble (such as "The answer is..."), and no surrounding punctuation unless integral to the span.
3. **Strict Passage Grounding**: Base the answer solely on what is stated in the supplied passage, even if prior world knowledge suggests an alternative phrasing or detail.
4. **Precise Entity & Numeric Boundaries**: Match the exact question type (person, organization, date, year, number, location, reason, or phrase) and include necessary qualifiers (units, modifiers, full names) without trailing clauses.

## Common Mistakes to Avoid
- Adding explanatory sentences, bullet points, or restating the question.
- Substituting synonyms or normalizing numbers/dates away from the exact wording in the passage.
- Including excess context words before or after the minimal answer span.
