#!/usr/bin/env bash
# Sets up a Halo Competition participant: a public fork of Halo, a private copy to work in, and the
# competition bot installed on both. Safe to run again.
#
#   curl -fsSL https://raw.githubusercontent.com/whitecircle/halo/main/.halo/setup.sh -o setup.sh
#   bash setup.sh [--yes] [--name <private repository>] [--dir <folder>]
set -euo pipefail

UPSTREAM=${HALO_UPSTREAM:-whitecircle/halo}
APP=${HALO_APP:-halo-competition}

package=$(cd "$(dirname "$0")" && pwd)
yes=0; name=halo-private; dir=""
while [ $# -gt 0 ]; do
  case "$1" in
    --yes) yes=1 ;;
    --name) name=$2; shift ;;
    --dir) dir=$2; shift ;;
    -h|--help) sed -n '2,6p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
    *) echo "Unknown option: $1 (try --help)" >&2; exit 2 ;;
  esac
  shift
done
dir=${dir:-$name}

if [ -t 1 ] && [ -z "${NO_COLOR:-}" ]; then
  bold=$(printf '\033[1m'); dim=$(printf '\033[2m'); plain=$(printf '\033[0m')
  green=$(printf '\033[1;32m'); pink=$(printf '\033[1;38;5;205m')
else
  bold=""; dim=""; plain=""; green=""; pink=""
fi
step() { printf '\n%s[%s/4] %s%s\n' "$bold" "$1" "$2" "$plain"; }
ok()   { printf '      %sdone:%s %s\n' "$green" "$plain" "$1"; }
skip() { printf '      %salready there: %s%s\n' "$dim" "$1" "$plain"; }
stop() { printf '\nStopped: %s\n' "$1" >&2; exit 1; }
git_gh() { git -c credential.helper= -c credential.helper='!gh auth git-credential' "$@"; }
confirm() {  # confirm "<question>": yes with --yes, otherwise asks; the default answer is no
  [ "$yes" -eq 1 ] && return 0
  printf '\n      %s [y/N] ' "$1"
  read -r answer
  case "$answer" in y|Y|yes) return 0 ;; *) return 1 ;; esac
}

# The GitHub CLI: with Homebrew if it is there, otherwise the official release for this machine, checked
# against its published checksum and put in ~/.local/bin. No sudo.
install_gh() {
  if command -v brew >/dev/null 2>&1; then
    brew install gh
    return
  fi
  local os ext arch tag base tmp sum
  case "$(uname -s)" in
    Linux) os=linux; ext=tar.gz ;;
    Darwin) os=macOS; ext=zip ;;
    *) return 1 ;;
  esac
  case "$(uname -m)" in
    x86_64|amd64) arch=amd64 ;;
    arm64|aarch64) arch=arm64 ;;
    armv6l|armv7l) arch=armv6 ;;
    i386|i686) arch=386 ;;
    *) return 1 ;;
  esac
  command -v curl >/dev/null || return 1
  tag=$(curl -fsSL https://api.github.com/repos/cli/cli/releases/latest \
    | sed -n 's/.*"tag_name": *"v\([^"]*\)".*/\1/p' | head -n 1)
  [ -n "$tag" ] || return 1
  base="gh_${tag}_${os}_${arch}"
  tmp=$(mktemp -d)
  curl -fsSL "https://github.com/cli/cli/releases/download/v$tag/$base.$ext" -o "$tmp/$base.$ext" || return 1
  curl -fsSL "https://github.com/cli/cli/releases/download/v$tag/gh_${tag}_checksums.txt" -o "$tmp/sums" || return 1
  if command -v sha256sum >/dev/null; then sum=$(sha256sum "$tmp/$base.$ext"); else sum=$(shasum -a 256 "$tmp/$base.$ext"); fi
  grep -q "^${sum%% *}  $base.$ext\$" "$tmp/sums" || { rm -rf "$tmp"; return 1; }
  if [ "$ext" = zip ]; then unzip -q "$tmp/$base.$ext" -d "$tmp"; else tar -xzf "$tmp/$base.$ext" -C "$tmp"; fi
  mkdir -p "$HOME/.local/bin"
  cp "$tmp/$base/bin/gh" "$HOME/.local/bin/gh"
  chmod 755 "$HOME/.local/bin/gh"
  rm -rf "$tmp"
  case ":$PATH:" in
    *":$HOME/.local/bin:"*) ;;
    *) export PATH="$HOME/.local/bin:$PATH"
       printf '      %sadd ~/.local/bin to your PATH to use gh outside this script%s\n' "$dim" "$plain" ;;
  esac
}

step 1 "Your GitHub account"
command -v git >/dev/null || stop "git is not installed."
if ! command -v gh >/dev/null; then
  printf '      The GitHub CLI (gh) is not installed. The script uses it to fork and create repositories.\n'
  confirm "Install it now?" || stop "nothing was changed. Install it from https://cli.github.com and run the script again."
  install_gh || stop "gh could not be installed here. Install it from https://cli.github.com and run the script again."
  command -v gh >/dev/null || stop "gh was installed but is not on your PATH. Open a new terminal and run the script again."
  ok "installed $(gh --version | head -n 1)"
fi
if ! gh auth status >/dev/null 2>&1; then
  printf '      The GitHub CLI is not signed in.\n'
  confirm "Sign in to GitHub now?" || stop "nothing was changed. Run: gh auth login, then run the script again."
  gh auth login --hostname github.com --git-protocol https --web
  gh auth status >/dev/null 2>&1 || stop "the GitHub CLI is still not signed in. Run: gh auth login, then run the script again."
fi
login=$(gh api user --jq .login)
user_id=$(gh api user --jq .id)
ok "signed in as $login"

cat <<PLAN

      This creates, on the GitHub account ${bold}$login${plain}:

        ${green}$login/halo${plain}           public fork of $UPSTREAM, where your results appear
        ${pink}$login/$name${plain}   private repository with Halo's history, where you work and submit
        ${pink}./$dir${plain}         a clone of the private repository, on a branch "work"

      ${green}green${plain} is public, ${pink}pink${plain} is private. Then it asks you to install the $APP app on the two
      repositories. Nothing existing is deleted, and it asks before changing anything.
PLAN
if [ "$yes" -ne 1 ]; then
  printf '\n      Go ahead? [y/N] '
  read -r answer
  case "$answer" in y|Y|yes) ;; *) stop "nothing was changed." ;; esac
fi

step 2 "Public fork"
# gh prints GitHub's error on standard output when the repository is missing, so only its exit status counts
if found=$(gh api "repos/$login/halo" --jq '.parent.full_name // "none"' 2>/dev/null); then parent=$found; else parent=missing; fi
case "$parent" in
  missing)
    gh api --method POST "repos/$UPSTREAM/forks" -F default_branch_only=true --silent
    for _ in $(seq 1 60); do gh api "repos/$login/halo" --silent 2>/dev/null && break; sleep 2; done
    gh api "repos/$login/halo" --silent 2>/dev/null || stop "GitHub did not finish the fork. Run the script again in a minute."
    ok "forked to ${green}https://github.com/$login/halo${plain}" ;;
  "$UPSTREAM") skip "https://github.com/$login/halo" ;;
  *) stop "$login/halo exists and is not a fork of $UPSTREAM. Rename or remove it, then run the script again." ;;
esac
[ "$(gh api "repos/$login/halo" --jq .private)" = false ] || stop "$login/halo is private. The fork has to be public."
fork_id=$(gh api "repos/$login/halo" --jq .id)

step 3 "Private repository"
if gh api "repos/$login/$name" --silent 2>/dev/null; then
  [ "$(gh api "repos/$login/$name" --jq .private)" = true ] || stop "$login/$name exists and is public. Choose another name with --name."
  skip "https://github.com/$login/$name"
else
  gh api --method POST user/repos -f name="$name" -F private=true -f description="Halo Competition: private work" --silent
  ok "created ${pink}https://github.com/$login/$name${plain}"
fi
private_id=$(gh api "repos/$login/$name" --jq .id)

if [ -d "$dir/.git" ]; then
  # only a checkout this script made, or a clone of Halo, is reused: its remotes are about to change
  origin_url=$(git -C "$dir" remote get-url origin 2>/dev/null || true)
  case "${origin_url%.git}" in
    "https://github.com/$login/$name"|"git@github.com:$login/$name"|"https://github.com/$UPSTREAM"|"git@github.com:$UPSTREAM") ;;
    *) stop "./$dir is another git repository (origin: ${origin_url:-none}). Choose another folder with --dir." ;;
  esac
  skip "./$dir"
  cd "$dir"
else
  [ ! -e "$dir" ] || stop "./$dir exists and is not a git repository. Choose another folder with --dir."
  git clone --quiet "https://github.com/$UPSTREAM.git" "$dir"
  cd "$dir"
  git branch --quiet --move main 2>/dev/null || true
  ok "cloned Halo into ${pink}./$dir${plain}"
fi
git remote set-url origin "https://github.com/$login/$name.git"
git config --unset-all remote.origin.pushurl 2>/dev/null || true  # pushes go to the private repository only
git remote get-url public >/dev/null 2>&1 || git remote add public "https://github.com/$login/halo.git"
git remote get-url halo >/dev/null 2>&1 || git remote add halo "https://github.com/$UPSTREAM.git"
if [ -z "$(git_gh ls-remote --heads origin main)" ]; then
  git_gh push --quiet origin "main:refs/heads/main"
  ok "pushed Halo's history to $login/$name"
else
  skip "branch main of $login/$name"
fi

git_gh fetch --quiet origin main
base=$(git rev-parse FETCH_HEAD)
if git rev-parse --verify --quiet work >/dev/null; then git checkout --quiet work; else git checkout --quiet -b work FETCH_HEAD; fi
if [ ! -f .halo/submission.yaml ]; then
  [ -f "$package/submission.yaml" ] || stop "this Halo has no .halo/submission.yaml. Sync your fork with $UPSTREAM and run the script again."
  mkdir -p .halo
  cp "$package/submission.yaml" .halo/submission.yaml
fi
if grep -q '^base_commit: ""' .halo/submission.yaml; then
  # The bot accepts a base only if the public fork has it. An older fork does not have the latest Halo yet.
  # gh prints GitHub's error on standard output, so a failed call counts as unknown whatever it printed
  if in_fork=$(gh api "repos/$login/halo/compare/main...$base" --jq .status 2>/dev/null); then :; else in_fork=unknown; fi
  if [ "$in_fork" != behind ] && [ "$in_fork" != identical ]; then
    printf '      Your public fork %s/halo does not have Halo %s yet.\n' "$login" "$(printf %.12s "$base")"
    confirm "Sync it with $UPSTREAM now (GitHub's Sync fork)?" \
      || stop "base_commit is not set. Sync $login/halo with $UPSTREAM on GitHub, then run the script again."
    gh api --method POST "repos/$login/halo/merge-upstream" -f branch=main --silent \
      || stop "GitHub could not sync $login/halo. Press Sync fork on https://github.com/$login/halo, then run the script again."
    ok "synced ${green}$login/halo${plain} with $UPSTREAM"
  fi
  sed "s/^base_commit: \"\"/base_commit: \"$base\"/" .halo/submission.yaml > .halo/submission.yaml.new
  mv .halo/submission.yaml.new .halo/submission.yaml
  ok "set base_commit in .halo/submission.yaml to Halo $(printf %.12s "$base")"
fi

step 4 "Install the $APP app"
install="https://github.com/apps/$APP/installations/new/permissions?suggested_target_id=$user_id&repository_ids[]=$fork_id&repository_ids[]=$private_id"
cat <<INSTALL

      GitHub needs one confirmation in the browser. Open this page, check that
      ${green}$login/halo${plain} and ${pink}$login/$name${plain} are the selected repositories, and press ${bold}Install${plain}.

        $install

      If the app is already on your account, add the two repositories there and save.
INSTALL
if command -v xdg-open >/dev/null 2>&1; then xdg-open "$install" >/dev/null 2>&1 || true
elif command -v open >/dev/null 2>&1; then open "$install" >/dev/null 2>&1 || true; fi
printf '\n      Press Enter when the app is installed. '
read -r _

cat <<DONE

${green}Ready.${plain} Your private copy is checked out on the branch "work". Go there first:

    cd $(printf %q "$PWD")

  To submit:
    1. do your work and fill .halo/submission.yaml
    2. git add -A && git commit && git push -u origin work
    3. gh pr create --base main --head work

  The bot answers on the pull request within a minute. Every later push to it is a new submission.
  While a pull request is a draft, the bot ignores it.
DONE
