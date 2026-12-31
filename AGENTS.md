# Agent instructions

Follow the shared rules for every foss-earth repository in
[foss-earth/.github/AGENTS.md](https://github.com/foss-earth/.github/blob/main/AGENTS.md)
(in a local checkout of the organization: `../.github/AGENTS.md`).

Key repository invariants:
- Never import from the `@babylonjs/core` barrel; always import specific `@babylonjs/core/...` submodules.
- Keep the root entry (`src/index.ts`) and settings entry (`src/settings.ts`) free of DOM, Node, and Babylon imports.
- Keep architecture and pipeline documentation in self-contained `.html` files under `docs/`.
- Never push, create remote repos, or publish GitHub Pages unless explicitly instructed.
