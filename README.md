# Knowledge Gram

A personal library for ML engineering, readable as a website or as an Obsidian vault:

| Section | Source folder | Site config | Web path |
| --- | --- | --- | --- |
| PyTorch Optimization (book) | `pytorch_optimization_book/` | `mkdocs.yml` | `/pytorch-optimization/` |
| Interviews Guide (book) | `interviews_guide/` | `mkdocs-interviews.yml` | `/interviews/` |
| Language Modeling from Scratch (book) | `language_modeling_book/` | `mkdocs-language-modeling.yml` | `/language-modeling/` |
| Paper Notes | `Papers/` | `mkdocs-papers.yml` | `/papers/` |
| Library home page | `landing/index.html` | — | `/` |

`Core ML/` holds further notes that are not published on the website.

## Quick start: build and view the website locally

One-time setup, from the repository root:

```bash
python3 -m venv .venv-docs
source .venv-docs/bin/activate
python -m pip install -r requirements-docs.txt
```

Build everything and serve it:

```bash
scripts/build_library.sh --serve
```

Then open <http://127.0.0.1:8000/knowledge-gram/>.

## Redeploy after any change

Run the same command again:

```bash
scripts/build_library.sh --serve
```

- If a server is already running on port 8000, the script just refreshes the files it serves; it does not start a second server.
- Hard-refresh the browser afterwards (**Cmd+Shift+R** on macOS, **Ctrl+Shift+R** elsewhere). The local server does not tell the browser to stop caching, so a normal refresh can show the old page.
- To stop the server, press `Ctrl+C` in the terminal that started it, or find and stop it with `lsof -i :8000` and `kill <PID>`.

The script runs every build with `--strict`, so a broken link or a bad page fails the build with a message pointing to the file.

To build without serving (this is what GitHub Actions runs; output goes to `site/`):

```bash
scripts/build_library.sh
```

## Add or edit a paper note

1. Save the note as a Markdown file anywhere under `Papers/`. The folder it is in becomes its topic; a new folder becomes a new topic automatically.
2. Run `scripts/build_library.sh --serve` and hard-refresh the browser.

That is all. The home page counts of papers and topics update automatically.

Tips:

- **Page title.** Taken from the note's front-matter `title:`, otherwise its first `# Heading`, otherwise the file name.
- **Order within a topic.** File names starting with a number (`1. …`, `2. …`) come first, in numeric order; the rest follow alphabetically.
- **Obsidian syntax works.** `scripts/build_papers.py` converts callouts (`> [!abstract]`), wiki-links (`[[Other paper]]`, `[[#Heading]]`), front matter, `\[ … \]` math and list or table spacing into standard Markdown at build time. The notes in `Papers/` are never modified.
- **Links to notes outside `Papers/`** (for example concept notes in `Core ML/`) render as italic text, because those notes are not on the website.
- **Images.** Obsidian image embeds (`![[image.png]]`) are not converted yet.

## Edit the books

- **PyTorch Optimization:** edit files in `pytorch_optimization_book/`. Navigation is defined in `mkdocs.yml`.
- **Interviews Guide:** edit files in `interviews_guide/`. Navigation is defined in `mkdocs-interviews.yml`; a new chapter must be added there and linked from `interviews_guide/README.md`. The question-card interface depends on the question format described in `interviews_guide/chapters/00_how_to_use_this_guide.md` (`#### QNN.k — Title`, then a `` `Level: …` `` line, `**Ask:**`, `**Listen for:**`, a collapsed model answer, follow-ups and red flags).
- **Language Modeling from Scratch:** edit files in `language_modeling_book/`. Its homepage maps chapters to the official CS336 lectures; keep that map and `mkdocs-language-modeling.yml` in sync.

For live reloading while editing a single book, serve just that book:

```bash
python -m mkdocs serve -f mkdocs-interviews.yml --dev-addr 127.0.0.1:8001
```

In this mode, the logo's link back to the library home page has nothing to open; use `scripts/build_library.sh --serve` to see the whole library.

## Publish on GitHub Pages (optional)

The workflow `.github/workflows/pages.yml` builds the whole library and deploys it whenever a push to `main` changes any book, the paper notes, the home page, the build scripts or the site configs.

1. In the repository on GitHub, open **Settings → Pages → Build and deployment** and set **Source** to **GitHub Actions**.
2. Push to `main`, or run **Deploy books to GitHub Pages** manually from the **Actions** tab.
3. The library is published at <https://nishant-neo.github.io/knowledge-gram/>.

A Pages site can be public even when the repository is private, and Pages for private repositories requires a paid GitHub plan. Review the content before enabling it. If the repository owner or name changes, update `site_url` in all `mkdocs*.yml` files.

## Open as an Obsidian vault

Open the repository folder (or any of the book folders) with **Open folder as vault**. Use Reading view for equations, tables and collapsible answers. The interactive question cards, filters and practice mode exist only on the website.

## Repository layout

```text
.github/workflows/pages.yml   GitHub Pages build and deploy
landing/index.html            library home page
scripts/build_library.sh      builds the home page, books and paper notes
scripts/build_papers.py       converts Obsidian paper notes to MkDocs pages
mkdocs.yml                    PyTorch Optimization site config
mkdocs-interviews.yml         Interviews Guide site config
mkdocs-language-modeling.yml  Language Modeling from Scratch site config
mkdocs-papers.yml             Paper Notes site config
pytorch_optimization_book/    PyTorch Optimization sources
interviews_guide/             Interviews Guide sources
language_modeling_book/       Language Modeling from Scratch sources
Papers/                       paper notes (Obsidian)
Core ML/                      other notes (Obsidian, not published)
requirements-docs.txt         pinned MkDocs and Material versions
```

Generated folders (`site/`, `.preview/`, `.papers_docs/`, `.venv-docs/`) are ignored by Git.
