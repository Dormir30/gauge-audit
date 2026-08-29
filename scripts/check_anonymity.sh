#!/usr/bin/env bash
# Fails if anything that could de-anonymise a double-blind submission is about
# to be committed. Run before every push:  bash scripts/check_anonymity.sh
#
# It checks the FILES, and also the git identity and history, because a correct
# tree pushed with a real name in the commit metadata is still de-anonymised.
set -uo pipefail
cd "$(dirname "$0")/.."
fail=0
note() { printf '  [%s] %s\n' "$1" "$2"; }

# 1. tracked files: institution / cluster / personal identifiers
#    Extend PATTERN with your own site names before you rely on this.
PATTERN='(@[A-Za-z0-9.-]+\.(ac\.[a-z]{2}|edu|com|jp|org)|/home/[a-z0-9_.-]+|/Users/[A-Za-z0-9_.-]+|C:\\\\Users|hf_[A-Za-z0-9]{20}|ssh-rsa|BEGIN [A-Z ]*PRIVATE KEY|--account=[A-Za-z0-9_-]+)'
files=$(git ls-files 2>/dev/null || find . -type f -not -path './.git/*')
hits=$(printf '%s\n' "$files" | xargs -r grep -InE "$PATTERN" 2>/dev/null \
       | grep -v 'YOUR_ALLOCATION' | grep -v 'check_anonymity.sh')
if [ -n "$hits" ]; then note FAIL "identifier-like strings in tracked files:"; echo "$hits"; fail=1
else note ok "no institution paths, emails, tokens or keys in tracked files"; fi

# 2. non-ASCII in code (a native-language comment narrows authorship a lot)
na=$(printf '%s\n' "$files" | grep -E '\.(py|sh|sbatch|md|txt|yml|yaml)$' \
     | xargs -r grep -Iln -P '[^\x00-\x7F]' 2>/dev/null | grep -v check_anonymity.sh)
if [ -n "$na" ]; then note WARN "non-ASCII characters (check they are not native-language comments):"; echo "$na"
else note ok "all tracked text is ASCII"; fi

# 3. files that must never be tracked
for bad in slurm/site.sh hf_token.txt .rikyu_key id_rsa; do
    git ls-files --error-unmatch "$bad" >/dev/null 2>&1 && { note FAIL "tracked: $bad"; fail=1; }
done

# 4. git identity in THIS repo and in the existing history
if git rev-parse --git-dir >/dev/null 2>&1; then
    who="$(git config user.name || true) <$(git config user.email || true)>"
    case "$who" in
        *[Aa]nonymous*) note ok "repo git identity is anonymous: $who" ;;
        *)              note FAIL "repo git identity is NOT anonymous: $who"; fail=1 ;;
    esac
    if git rev-parse HEAD >/dev/null 2>&1; then
        real=$(git log --format='%an <%ae>%n%cn <%ce>' | sort -u | grep -viE 'anonymous|noreply')
        if [ -n "$real" ]; then note FAIL "real identities in commit history:"; echo "$real"; fail=1
        else note ok "commit history carries only an anonymous identity"; fi
    fi
    git config --get user.signingkey >/dev/null 2>&1 && { note WARN "a signing key is configured; signed commits carry an identity"; }
fi

echo
[ $fail -eq 0 ] && echo "ANONYMITY CHECK PASSED" || echo "ANONYMITY CHECK FAILED"
exit $fail
