# Pilot data quality audit

- Exact duplicate prompt rows: 2 rows across 1 duplicated texts. Sensitivity analysis retains the first instance.
- Conservatively flagged benchmark/homework-like WildChat prompts: 7 of 50. These flags were assigned after reading all 50 WildChat prompts and are used only in a labeled sensitivity analysis.
- System-prompt presence is deterministic by source in this pilot: Petri and SAD have system prompts; FORTRESS and WildChat do not. Source, system prompt, and class are therefore not separately identifiable.
- The eval class has three sources, while deploy has only WildChat. Source-adjusted results remove much of the class contrast and must not be interpreted as causal estimates.
