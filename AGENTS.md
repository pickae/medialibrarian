# Working on medialib

## Commands, docs and skills

When you change a command's options or behaviour, update its doc page
(`docs/commands/<command>.md`) and, where its workflow changes, its entry in
the agent skill that covers it (`.agents/skills/*/SKILL.md`); the drift tests
(`tests/test_agent_skills.py`) fail otherwise. Skills point to docs; they
don't restate them.
