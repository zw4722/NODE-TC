# Agent Skill for NODE-TC

```{raw} html
<p><a href="_static/node-tc-skill.zip" download>Download node-tc-skill.zip</a> · Includes a synthetic CSV and a local Python script.</p>
```

Install the [Python package](quickstart.md) first. Extract the whole node-tc directory into one project location:

- Codex: `.agents/skills/node-tc/`
- Claude Code: `.claude/skills/node-tc/`

Confirm that SKILL.md, assets/followup.csv and scripts/analyze.py are inside that directory. Start a new session in the project. Try this prompt:

> Use the node-tc skill with its synthetic follow-up CSV. Check the four columns and IDs locally. Generate a Python script to fit three groups and export one row per original ID with three weights. Verify the ID set, row sums and labels after shuffling the input.

To check the script without an agent, change to the extracted node-tc directory and run:

```bash
python scripts/analyze.py assets/followup.csv skill-output
```

Use a new output folder for each run. Expect 18 unique IDs, three weights per subject and a maximum weight sum error below 0.00001. Compare with the [tutorial](tutorial.md). Two epochs only demonstrate the workflow.

For real data, run the reviewed script locally outside any agent workspace. Never attach records or ID maps to prompts. Keep exported files private.

The synthetic tutorial uses seed 4 to illustrate three nonempty groups. Different seeds can yield empty groups after two epochs. Do not select seeds to force a preferred result in real analyses.
