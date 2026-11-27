#!/usr/bin/env bash
# Downloads two free (SIL Open Font License) fonts for the spellbook into fonts/:
#   Cinzel            carved capitals for the spell names
#   IM Fell English   an old printed-book face for the small text
# The demo works without them (it falls back to plain fonts), they just make it prettier.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p fonts
BASE="https://github.com/google/fonts/raw/main/ofl"
curl -L --fail -o "fonts/Cinzel.ttf"                  "$BASE/cinzel/Cinzel%5Bwght%5D.ttf"
curl -L --fail -o "fonts/IMFellEnglish-Regular.ttf"   "$BASE/imfellenglish/IMFeENrm28P.ttf"
curl -L --fail -o "fonts/OFL-Cinzel.txt"              "$BASE/cinzel/OFL.txt" || true
curl -L --fail -o "fonts/OFL-IMFellEnglish.txt"       "$BASE/imfellenglish/OFL.txt" || true
echo "Fonts ready in fonts/"
