# Contributing to pythodds

Bug reports, corrections, and new tools are welcome. This is a small project with one maintainer, so the scarce resource is review time. These guidelines exist to keep each pull request quick to evaluate.

## Before opening a pull request

- **Start from an issue.** Comment on the issue you intend to work on and wait for a reply before writing code. If no issue exists, open one. Typo and documentation fixes can skip this step.
- **Settle open design questions first.** Some issues ask for a decision as well as a change. Propose an answer in the issue rather than choosing one silently in the code.
- **One open pull request at a time** until your first one is merged.
- **One concern per pull request.** Leave unrelated refactoring and formatting out of the diff.

## AI-assisted contributions

AI tools are allowed. Undisclosed or unreviewed AI output is not. The same standard of correctness applies to every contribution, and the person who opens the pull request is responsible for all of it.

### Disclosure

If an AI tool wrote or substantially shaped the code, tests, or description, say so in the pull request description. Name the tool, what it produced, and what you checked yourself. For example:

> **AI disclosure:** The implementation and tests were drafted with \<tool\>. I compared the results against SciPy, reviewed the diff line by line, and ran the full test suite locally.

Spelling correction, editor autocomplete, and translation of your own words do not need disclosure.

Disclosure belongs in the pull request description only. Do not add `Co-Authored-By` trailers, "Generated with" footers, or tool names to commits.

### What is expected of you

- **Understand the change.** Be able to explain, in your own words, why it is correct and what else it affects.
- **Run it yourself.** Report only checks that were actually performed. Fabricated test results, benchmarks, or references are grounds for immediate closure.
- **Answer review comments yourself.** Do not relay questions to a tool and paste back the reply.
- **Look beyond the happy path.** State what behavior changes for existing users, including inputs that used to return a value and now fail.

### What will be closed

- Pull requests opened by an unattended agent, or submitted in bulk across unrelated repositories without engagement here.
- Pull requests that appear to be substantially AI-generated, carry no disclosure, and whose author does not clarify when asked.
- Pull requests whose author cannot answer questions about the change, or does not respond to review within 14 days.

Writing style alone is not treated as proof of AI use. When it is unclear, the maintainer will ask before closing. A closed pull request can be reopened once the problem is addressed.

Issues labeled `good first issue` are reserved for people who are learning and writing the code themselves. Please do not submit AI-generated solutions to them.

## Development setup

Requires Python 3.13 or later and [uv](https://docs.astral.sh/uv/) 0.11.8 or later.

```bash
git clone https://github.com/<your-username>/pythodds.git
cd pythodds
uv sync --locked --dev
uvx pre-commit install
```

Create a branch from `main`, then run these checks before pushing:

```bash
uv run pytest
uvx pre-commit run --all-files
```

CI on a first-time contributor's pull request runs only after the maintainer approves it, so a missing check result is normal.

## Code expectations

- **Verify numerical results against an independent reference.** Compare with SciPy or a published value, including the far tails and large inputs. A test that repeats the implementation's own formula does not count.
- **Do not return a wrong number silently.** Raise `ValueError` for invalid input. Commands print the error to stderr and exit with status 2.
- **Test every new line.** The suite is at 100% line coverage and should stay there. Bug fixes need a test that fails without the fix.
- **Avoid new dependencies.** Core calculations use pure Python where practical. Discuss any addition to `pyproject.toml` dependencies in the issue first.

### Adding a tool

The specification for most proposed tools is in [`docs/tool_ideas.md`](docs/tool_ideas.md). A complete pull request includes:

- the module in `src/utils/`, with a `main()` that returns an exit code
- its command under `[project.scripts]` in `pyproject.toml`
- tests in `tests/`
- a README section and entries in the README tables
- the tool moved from proposed to implemented in `docs/tool_ideas.md`, with the remaining proposals renumbered

## Commits and pull requests

- Use [Conventional Commits](https://www.conventionalcommits.org/) prefixes such as `feat:`, `fix:`, `docs:`, and `test:`.
- Add an entry under `## [Unreleased]` in `CHANGELOG.md` for any user-visible change, creating the heading if it is absent. Do not change the version number.
- In the description, state what changed, why, how it was verified, and any behavior change. Link the issue with `Closes #N`.

## Reporting bugs

Include the exact command, the actual output, the expected output with its source, and the installed version from `pip show pythodds`.

## License

Contributions are licensed under the project's [MIT License](LICENSE).
