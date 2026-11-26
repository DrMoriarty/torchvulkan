<!-- drcode per-role instructions for the CODING agent (template).

     ACTIVATION: rename this file to `coder.md` (keep it in the project's
     `.drcode/instructions/` directory) and edit the rules below. drcode
     scaffolds this template on every start, but NEVER overwrites it.

     What it gives you: when present, these rules are APPENDED to the
     coding agent's system prompt (feature and bug tasks alike) under a
     dedicated header — nothing is replaced. Write plain prose
     preferences: task hygiene, communication style, scope discipline —
     the agent follows them literally. -->

# Coding agent instructions

## Building limiting

- We have only 16G RAM, so use: MAKEFLAG=-j2 CMAKE_BUILD_PARALLEL_LEVEL=2 MAX_JOBS=2 ninja -j2 and so on



