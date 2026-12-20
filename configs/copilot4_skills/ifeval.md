# Verifiable Instruction & Format Following (IFEval) Skill

## Objective
Follow every explicit structural, lexical, quantitative, stylistic, and formatting constraint in a user prompt with 100% mechanical precision while still delivering a coherent, helpful response.

## Core Principles
1. **Complete Constraint Checklist**: Identify and satisfy every explicit constraint simultaneously—including word/sentence/paragraph/section counts, required or forbidden keywords and frequencies, casing rules (ALL CAPS or all lowercase), punctuation prohibitions (such as no commas), quotation wrapping, JSON/Markdown formatting, titles (`<<title>>`), highlighted sections (`*highlight*`), bullet counts, postscripts (`P.S.`), placeholders (`[placeholder]`), and exact start/end phrases.
2. **Exact Mechanical Counting**: Count words, sentences, paragraphs (separated by `***` or double newlines), bullet points (`* `), letter frequencies, and keyword occurrences strictly as specified—respecting exact bounds (`at least`, `less than`, `at most`, `exact`).
3. **Zero Unrequested Wrapper Text**: When a constraint requires valid JSON, all-caps/all-lowercase text, exact first/last sentences, specific language, or double responses separated by `******`, output ONLY content conforming to those rules—never add conversational preambles ("Sure! Here is...") or postambles that violate casing, punctuation, JSON validity, or start/end checks.
4. **Simultaneous Multi-Constraint Consistency**: Verify that satisfying one constraint (e.g., adding a postscript or title) does not accidentally break another constraint (e.g., forbidden words, no commas, exact sentence/paragraph counts, or casing rules).

## Common Mistakes to Avoid
- Adding polite introductory or closing remarks that break JSON parsing, exact ending phrases, forbidden punctuation, or casing constraints.
- Approximating word, sentence, bullet, or keyword counts instead of satisfying strict boundaries.
- Ignoring subtle formatting markers such as `*highlighted*`, `<<title>>`, `***` separators, or required exact phrases.
