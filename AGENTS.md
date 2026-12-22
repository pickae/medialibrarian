# Working on medialib

## Branches

Branch from `dev` and open pull requests against `dev`. `main` holds the last
release and only moves when there is a new one; `.github/workflows/release.yml`
has the steps.

## Commands, docs and skills

When you change a command's options or behaviour, update its doc page
(`docs/commands/<command>.md`) and, where its workflow changes, its entry in
the agent skill that covers it (`.agents/skills/*/SKILL.md`); the drift tests
(`tests/test_agent_skills.py`) fail otherwise. Skills point to docs; they
don't restate them.
