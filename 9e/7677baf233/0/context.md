# Session Context

## User Prompts

### Prompt 1

write a prd for "create a bot to help me grind to max level as fast as possible on blox fruits"

### Prompt 2

Base directory for this skill: /Users/ivantang/.claude/plugins/cache/ralph-marketplace/ralph-skills/1.0.0/skills/prd

# PRD Generator

Create detailed Product Requirements Documents that are clear, actionable, and suitable for implementation.

---

## The Job

1. Receive a feature description from the user
2. Ask 3-5 essential clarifying questions (with lettered options)
3. Generate a structured PRD based on answers
4. Save to `tasks/prd-[feature-name].md`

**Important:** Do NOT start implementi...

### Prompt 3

1B, 2D, 3D and allocate stats to mainly defense, attack, and blox fruits, 4C, 5A

### Prompt 4

btw, i'm also signed in into roblox. You can access the app for testing during development

### Prompt 5

now convert this to prd.json

### Prompt 6

Base directory for this skill: /Users/ivantang/.claude/plugins/cache/ralph-marketplace/ralph-skills/1.0.0/skills/ralph

# Ralph PRD Converter

Converts existing PRDs to the prd.json format that Ralph uses for autonomous execution.

---

## The Job

Take a PRD (markdown file or text) and convert it to `prd.json` in your ralph directory.

---

## Output Format

```json
{
  "project": "[Project Name]",
  "branchName": "ralph/[feature-name-kebab-case]",
  "description": "[Feature description from PR...

