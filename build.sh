#!/usr/bin/env bash
# Compile each published demo (demos.txt) into site/<demo>/, with an index
# page linking them: what the Pages workflow deploys.
#   ./build.sh            # all of them
#   ./build.sh shapes     # one (published or not), into site/shapes/
# Needs milang (MILANG, or on PATH) and emcc on PATH.
set -euo pipefail
cd "$(dirname "$0")"
MILANG=${MILANG:-milang}
out=site
mkdir -p "$out"

build() {
  echo "building $1" >&2
  mkdir -p "$out/$1"
  "$MILANG" compile --target web "$1/$1.mi" -o "$out/$1/index.html"
}

if [ $# -gt 0 ]; then
  for d in "$@"; do build "$d"; done
  exit 0
fi

items=""
while IFS=$'\t' read -r dir title desc; do
  case "$dir" in ''|'#'*) continue ;; esac
  build "$dir"
  items+="<li><a href=\"$dir/\">$title</a><p>$desc</p></li>"$'\n'
done < demos.txt

cat > "$out/index.html" <<HTML
<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>milang web demos</title>
<style>
body { font: 16px/1.5 system-ui, sans-serif; max-width: 40rem; margin: 3rem auto; padding: 0 1rem; color: #1a1d24; }
h1 { font-size: 1.5rem; } ul { list-style: none; padding: 0; } li { margin: 1.2rem 0; }
a { font-weight: 600; } p { margin: 0.2rem 0; color: #555; } .note { font-size: 0.9rem; color: #777; }
</style></head><body>
<h1>milang web demos</h1>
<p>Programs in <a href="https://github.com/klarh/milang">milang</a>, compiled for the web, using
<a href="https://github.com/klarh/milang-bits-web">milang-bits-web</a>.</p>
<ul>
$items</ul>
<p class="note">The GPU demos need a browser with WebGPU.</p>
</body></html>
HTML
