# Contributing to Librarian

Bug reports, fixes, documentation and new ideas are all welcome.

## Report a bug or suggest an idea

Open an issue. For a bug, include what you did, what you expected, what happened, and your operating system.
For a larger change, open an issue before writing code so we can agree on the approach.

Never post API keys or your `.env` file in an issue or pull request.

## Make a change

1. Fork the repository and create a branch: `git checkout -b fix-short-description`
2. Keep the change focused on one thing, and add or update tests when behaviour changes.
3. Run the checks from the `librarian` folder. They need no API keys and no network:

   ```bash
   uv sync --dev
   uv run pytest -q
   uv run ruff check .
   uv run mypy
   ```

4. Open a pull request that explains what changed, why, and how you tested it.

A change to chunking, retrieval or prompts should come with [evaluation](librarian/evals) results
from before and after. Use only public documents in tests and examples.

## License

By contributing, you agree that your work is released under the [MIT License](LICENSE).
