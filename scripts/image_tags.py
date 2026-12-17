"""Generate Docker Hub and GHCR tags for a trusted GitHub push."""
import os
from pathlib import Path
import re
import tomllib


def image_tags(component, version, ref, sha, owner):
    if component not in {"server", "executor", "router"}:
        raise ValueError("unexpected component")
    if not re.fullmatch(r"\d+\.\d+\.\d+", version):
        raise ValueError("expected a three-part project version")
    if ref == "refs/heads/main":
        if not re.fullmatch("[0-9a-f]{40}", sha):
            raise ValueError("invalid commit")
        tags = [f"{version}-git{sha[:7]}"]
    elif ref.startswith("refs/tags/v"):
        tag = ref.removeprefix("refs/tags/v")
        if not re.fullmatch(re.escape(version) + r"(?:-[0-9A-Za-z]+(?:[.-][0-9A-Za-z]+)*)?", tag):
            raise ValueError(f"expected v{version} or a prerelease of that version")
        tags = [tag, "latest"] if tag == version else [tag]
    else:
        raise ValueError("only main and version tags publish images")

    registries = ["4pdosc", f"ghcr.io/{owner.lower()}"]
    return tags[0], [f"{repo}/phanmovie-{component}:{tag}" for repo in registries for tag in tags]


if __name__ == "__main__":
    project = tomllib.loads(Path("pyproject.toml").read_text())["project"]
    version, images = image_tags(
        os.environ["COMPONENT"], project["version"], os.environ["GITHUB_REF"],
        os.environ["GITHUB_SHA"], os.environ["GITHUB_REPOSITORY_OWNER"],
    )
    with open(os.environ["GITHUB_OUTPUT"], "a") as out:
        print(f"version={version}", file=out)
        print(f"tags={','.join(images)}", file=out)
