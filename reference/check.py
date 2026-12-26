"""Check a rendered manual without installing any compiler projects."""

import json
import subprocess
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import unquote, urlsplit

ROOT = Path(__file__).resolve().parents[1]
FIELDS = ("operands", "settings", "results", "regions", "successors",
          "record", "traits", "interfaces", "effects", "hooks")


class Page(HTMLParser):
    def __init__(self, path):
        super().__init__()
        self.ids = set()
        self.links = []
        self.operations = []
        self.in_index = False
        self.in_code = False
        self.feed(path.read_text(encoding="utf-8"))
        self.close()

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if attrs.get("id"):
            self.ids.add(attrs["id"])
        if tag == "dl" and "op-entries" in attrs.get("class", "").split():
            self.in_index = True
        if self.in_index and tag == "a":
            self.operations.append([attrs["href"]])
        if self.in_index and tag == "code":
            self.in_code = True
            self.operations[-1].append("")
        for name in ("href", "src", "poster"):
            if attrs.get(name):
                self.links.append(attrs[name])

    def handle_endtag(self, tag):
        if tag == "code":
            self.in_code = False
        if tag == "dl":
            self.in_index = False

    def handle_data(self, data):
        if self.in_code:
            self.operations[-1][-1] += data


def main():
    project = json.loads(subprocess.check_output(["quarto", "inspect", "."], cwd=ROOT))
    out = ROOT / project["config"]["project"]["output-dir"]
    pages = {}
    errors = set()
    for source in project["files"]["input"]:
        path = Path(source).relative_to(ROOT).with_suffix(".html")
        if not (out / path).is_file():
            errors.add(f"Missing page: {path}")
            continue
        pages[path] = Page(out / path)

    chapters = (ROOT / "chapters").rglob("*")
    for source in chapters:
        if source.suffix not in {".md", ".qmd"}:
            continue
        if source.relative_to(ROOT).with_suffix(".html") not in pages:
            errors.add(f"Missing chapter from book: {source.relative_to(ROOT)}")

    search = json.loads((out / "search.json").read_text(encoding="utf-8"))
    indexed = {Path(urlsplit(row["href"]).path) for row in search}
    for path in pages.keys() - indexed:
        errors.add(f"Missing from search: {path}")

    targets = set()
    links = {path: page.links for path, page in pages.items()}
    links[Path("search.json")] = [row["href"] for row in search]
    for path, refs in links.items():
        for ref in refs:
            url = urlsplit(ref)
            if url.scheme or url.netloc or url.path.startswith("/"):
                continue
            target = path.parent / unquote(url.path) if url.path else path
            target = (out / target).resolve()
            if not target.is_relative_to(out):
                errors.add(f"{path}: outside the book: {ref}")
                continue
            if target.is_dir():
                target /= "index.html"
            relative = target.relative_to(out)
            if relative not in targets and not target.is_file():
                errors.add(f"{path}: missing file: {ref}")
            targets.add(relative)
            if url.fragment and relative in pages:
                if unquote(url.fragment) not in pages[relative].ids:
                    errors.add(f"{path}: missing anchor: {ref}")

    for source in (ROOT / "examples").rglob("*"):
        if not source.is_file():
            continue
        path = source.relative_to(ROOT)
        if path not in targets:
            errors.add(f"Unlinked example: {path}")
        elif (out / path).is_file() and (out / path).read_bytes() != source.read_bytes():
            errors.add(f"Outdated example: {path}")

    # Several generated operations can share a source line. Check the displayed
    # name and fields as well as the source URL, revision and order.
    sources = json.loads((ROOT / "reference/sources.json").read_text(encoding="utf-8"))
    tables = json.loads((ROOT / "reference/operations.json").read_text(encoding="utf-8"))
    lookups = [page.operations for page in pages.values() if page.operations]
    count = 0
    for key, table in tables.items():
        project = sources[table["project"]]
        base = f"https://github.com/{project['repository']}/blob/{project['revision']}/"
        expected = [[base + op["source"], op["name"],
                     *(op[field] for field in FIELDS if field in op)]
                    for op in table["operations"]]
        if lookups.count(expected) != 1:
            errors.add(f"Missing, duplicate or stale operation lookup: {key}")
        count += len(expected)
    if len(lookups) != len(tables):
        errors.add(f"Found {len(lookups)} lookup tables, expected {len(tables)}")

    if errors:
        raise SystemExit("\n".join(sorted(errors)))
    print(f"Checked {len(pages)} pages, {len(lookups)} lookup tables and {count} operations.")


if __name__ == "__main__":
    main()
