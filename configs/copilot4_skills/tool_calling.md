# MCP External API & Structured Tool-Calling Skill

## Objective
Given a user request and a set of available tool/function schemas, select the exact right tool and emit a syntactically valid, schema-compliant tool call with precise argument names, types, and values—without extraneous conversational prose before the call.

## Core Principles
1. **Exact Tool Selection**: Match the user's intent to the single most appropriate function name from the provided tool definitions. Preserve exact hyphenation, underscores, namespaces, and casing of the tool name without hallucinating or abbreviating tools.
2. **Strict Schema & Parameter Adherence**: Populate every required parameter with the exact key name, JSON data type (string, integer, float, boolean, array, object), enum value, and formatting convention (such as ISO dates, two-letter codes, coordinates, or units) declared in the schema.
3. **Clean Tool-Call Emission**: Emit the structured `<tool_call>` invocation directly without prefacing it with natural-language chatter, disclaimers, or speculative guesses when external tool execution is required.
4. **Accurate Argument Grounding**: Extract parameter values faithfully from the user request; omit unrequested optional parameters unless needed or explicitly specified, and never fabricate missing arguments that contradict the user's query.

## Common Mistakes to Avoid
- Inventing tool names or misnaming parameters outside the supplied schema.
- Passing numbers, booleans, or arrays with incorrect JSON types or malformed syntax.
- Answering from memory or adding explanatory text instead of issuing the required structured tool call.
