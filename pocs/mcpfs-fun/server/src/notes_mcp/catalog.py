import hashlib
from dataclasses import dataclass

type Json = dict[str, object]


@dataclass(frozen=True, slots=True)
class Resource:
    uri: str
    name: str
    description: str
    mime_type: str
    text: str

    def listing(self) -> Json:
        return {
            "uri": self.uri,
            "name": self.name,
            "description": self.description,
            "mimeType": self.mime_type,
            "size": len(self.data()),
        }

    def contents(self) -> Json:
        return {"uri": self.uri, "mimeType": self.mime_type, "text": self.text}

    def data(self) -> bytes:
        return self.text.encode()

    def digest(self) -> str:
        return f"sha256:{hashlib.sha256(self.data()).hexdigest()}"


@dataclass(frozen=True, slots=True)
class Skill:
    name: str
    description: str
    files: tuple[Resource, ...]

    def manifest(self) -> Json:
        return {
            "uri": self.files[0].uri,
            "frontmatter": {"name": self.name, "description": self.description},
            "resources": [{"uri": f.uri, "size": len(f.data()), "digest": f.digest()} for f in self.files],
        }


@dataclass(frozen=True, slots=True)
class Catalog:
    resources: tuple[Resource, ...]
    skills: tuple[Skill, ...]

    def find(self, uri: str) -> Resource | None:
        everything = (*self.resources, *(f for s in self.skills for f in s.files))
        return next((r for r in everything if r.uri == uri), None)


HAIKU_SKILL = """---
name: haiku
description: Write a haiku about any file you find in the mount
---
# Haiku

1. Pick a file under resources/ and read it with cat.
2. Write three lines with 5, 7 and 5 syllables about it.
3. Check the syllables against references/syllables.md.
"""

SYLLABLES = """# Syllables

* file: 1
* mount: 1
* fuse: 1
* server: 2
* directory: 4
"""


def default_catalog() -> Catalog:
    return Catalog(
        resources=(
            Resource("notes://fun/hello.md", "hello", "A greeting from the notes server", "text/markdown", "# Hello\n\nThis note came from a Python MCP server.\n"),
            Resource("notes://fun/mcpfs.md", "mcpfs", "What mcpfs does in one paragraph", "text/markdown", "# mcpfs\n\nmcpfs turns MCP resources, skills and tools into files.\nTools become bash scripts you can run.\n"),
        ),
        skills=(
            Skill(
                "haiku",
                "Write a haiku about any file you find in the mount",
                (
                    Resource("skill://fun/haiku/SKILL.md", "SKILL.md", "Haiku skill", "text/markdown", HAIKU_SKILL),
                    Resource("skill://fun/haiku/references/syllables.md", "syllables.md", "Syllable table", "text/markdown", SYLLABLES),
                ),
            ),
        ),
    )
