# Overexposed: a lab on one Mac. Python worker and nodes (uv), Tauri + React app (bun).

# App version: VERSION is the single source of truth. A build of the exact tagged commit (vX.Y.Z, clean tree)
# is just "X.Y.Z"; anything else carries the commit, e.g. "0.1.0+5c19d1f-dirty" (core/version.py, the same rule).
VERSION := $(shell cat VERSION)
GIT_REV := $(shell git rev-parse --short HEAD 2>/dev/null)
GIT_DIRTY := $(shell git status --porcelain 2>/dev/null | grep -q . && echo -dirty)
GIT_TAGGED := $(shell git tag --points-at HEAD 2>/dev/null | grep -qx 'v$(VERSION)' && echo yes)
BUILD_VERSION := $(VERSION)$(if $(and $(GIT_TAGGED),$(if $(GIT_DIRTY),,yes)),,$(if $(GIT_REV),+$(GIT_REV)$(GIT_DIRTY)))
REPO ?= $(shell gh repo view --json nameWithOwner -q .nameWithOwner 2>/dev/null)

.PHONY: setup app serve test version release notes publish

# Once, and after pulling: Python env, JS packages.
setup:
	uv sync
	cd app && bun install

# The app (it starts and stops the worker itself).
app:
	cd app && bun tauri dev

# The worker alone, for the CLI or a browser on http://127.0.0.1:1420 (cd app && bun run dev).
serve:
	.venv/bin/ovx serve

# The core's rules, the engine on a synthetic clip, the versions agree; the app typechecks.
test:
	uv run --group dev pytest -q
	cd app && bunx tsc --noEmit

# Set a new version everywhere: make version V=0.2.0 (then move CHANGELOG's Unreleased under it).
version:
	@test -n "$(V)" || { echo "Usage: make version V=x.y.z" >&2; exit 1; }
	echo "$(V)" > VERSION
	sed -i '' -E '1,/^version = /s/^version = ".*"/version = "$(V)"/' pyproject.toml
	sed -i '' -E '1,/^version = /s/^version = ".*"/version = "$(V)"/' app/src-tauri/Cargo.toml
	sed -i '' -E 's/^  "version": ".*",/  "version": "$(V)",/' app/package.json app/src-tauri/tauri.conf.json
	uv lock -q
	@echo "now $(V): add a [$(V)] section to CHANGELOG.md"

# A release is a tag: only from a clean checkout of vX.Y.Z, so the version the app shows is exactly X.Y.Z,
# and only if the tests pass. ANY=1 skips the tag check, for a trial run.
release:
	@test -n "$(ANY)" || test "$(BUILD_VERSION)" = "$(VERSION)" || { \
	  echo "This build would be $(BUILD_VERSION). Commit, then tag v$(VERSION), or use ANY=1." >&2; exit 1; }
	@grep -q '^## \[$(VERSION)\]' CHANGELOG.md || { echo "CHANGELOG.md has no [$(VERSION)] section." >&2; exit 1; }
	$(MAKE) test
	@echo "release $(BUILD_VERSION): ok"

# This version's section of CHANGELOG.md, for the GitHub release.
notes:
	@awk '/^## \[$(VERSION)\]/ {on = 1; next} /^## / {on = 0} on' CHANGELOG.md | sed '/./,$$!d' \
	  | sed -E 's#\]\((docs|packs|CORE\.md|VISION\.md)#](https://github.com/$(REPO)/blob/v$(VERSION)/\1#g'

# A GitHub release for the pushed vX.Y.Z tag, with the notes above (no download: it runs from the repo).
# Versions before 1.0 are marked as pre-releases.
publish: release
	@git ls-remote --exit-code --tags origin "refs/tags/v$(VERSION)" >/dev/null || { \
	  echo "Push the tag first: git push origin v$(VERSION)" >&2; exit 1; }
	$(MAKE) -s notes | gh release create "v$(VERSION)" --verify-tag \
	  --title "Overexposed $(VERSION)" --notes-file - $(if $(filter 0.%,$(VERSION)),--prerelease)
