#!/usr/bin/env bash
# Typecheck and test against an older pinned Pi release without touching the
# repo's node_modules. The root lockfile pins the primary Pi version; each
# compat/pi-<version>/ holds a package.json + package-lock.json that differ
# from the root only in the @earendil-works/pi-* pins.
#
# Node and Vite resolve packages from a file's real path, so the sources are
# copied (not symlinked) next to a clean `npm ci` of the compat lockfile.
#
# Usage: npm run check:compat          (every compat/pi-* directory)
#        bash scripts/check-pi-compat.sh compat/pi-1.6.1

set -euo pipefail

cd "$(dirname "$0")/.."
root="$PWD"

if [ "$#" -eq 0 ]; then
	set -- compat/pi-*/
fi

for dir in "$@"; do
	dir="${dir%/}"
	echo "compat: $dir"

	# Drift guard: the compat manifest must match the root except the pi pins.
	# shellcheck disable=SC2016 # JavaScript template literal, not shell.
	node -e '
		const [rootPath, compatPath] = process.argv.slice(1);
		const root = require(rootPath), compat = require(compatPath);
		const strip = (deps = {}) => Object.fromEntries(
			Object.entries(deps).filter(([name]) => !name.startsWith("@earendil-works/pi-")));
		const same = (a, b) => JSON.stringify(a) === JSON.stringify(b);
		if (!same(root.dependencies, compat.dependencies) ||
			!same(strip(root.devDependencies), strip(compat.devDependencies))) {
			console.error(`${compatPath}: dependencies drifted from package.json; regenerate (see docs/DEVELOPMENT.md)`);
			process.exit(1);
		}' "$root/package.json" "$root/$dir/package.json"

	work="$(mktemp -d "${TMPDIR:-/tmp}/pi-compat.XXXXXX")"
	trap 'rm -rf "$work"' EXIT
	cp "$dir/package.json" "$dir/package-lock.json" "$work/"
	(cd "$work" && npm ci --no-audit --no-fund --loglevel=error)
	cp -R extensions src tests scripts tsconfig.json vitest.config.ts vitest.setup.ts "$work/"
	node -p '"pi-coding-agent " + require(process.argv[1]).version' "$work/node_modules/@earendil-works/pi-coding-agent/package.json"
	(cd "$work" && npx tsc --noEmit && npx vitest run)
	rm -rf "$work"
	trap - EXIT
done
