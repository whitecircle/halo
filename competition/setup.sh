#!/usr/bin/env bash
# Sets up a Halo Competition participant: a private copy of Halo to work in, a public fork for the final
# submission, and the competition app on both. Safe to run again, also from inside the private copy.
#
#   curl -fsSL https://raw.githubusercontent.com/whitecircle/halo/competition/competition/setup.sh -o setup.sh
#   bash setup.sh [--yes] [--no-fork] [--name <private repository>] [--dir <folder>]
#
#   --yes       answer yes to every question, and create the public fork now
#   --no-fork   leave the public fork for later: run the script again without this flag to create it
#   --name      the private repository, halo-private by default
#   --dir       the folder of its clone: by default the private copy you run the script in, or ./<name>
set -euo pipefail

UPSTREAM=${HALO_UPSTREAM:-whitecircle/halo}
BRANCH=${HALO_BRANCH:-competition}
APP=${HALO_APP:-halo-competition}

package=$(cd "$(dirname "$0")" && pwd)
yes=0; no_fork=0; name=halo-private; dir=""
while [ $# -gt 0 ]; do
  case "$1" in
    --yes) yes=1 ;;
    --no-fork) no_fork=1 ;;
    --name) name=$2; shift ;;
    --dir) dir=$2; shift ;;
    -h|--help) sed -n '2,/^[^#]/s/^# \{0,1\}//p' "$0"; exit 0 ;;
    *) echo "Unknown option: $1 (try --help)" >&2; exit 2 ;;
  esac
  shift
done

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
repo_of() {  # repo_of <url>: the owner/name a github.com remote URL points at, nothing for any other URL
  local url=${1%/}
  url=${url%.git}
  case "$url" in
    https://github.com/*) printf '%s' "${url#https://github.com/}" ;;
    git@github.com:*) printf '%s' "${url#git@github.com:}" ;;
    ssh://git@github.com/*) printf '%s' "${url#ssh://git@github.com/}" ;;
  esac
}
is_halo_clone() {  # is_halo_clone <folder>: one of its remotes points at Halo or at the participant's fork
  local _key url
  while read -r _key url; do
    case "$(repo_of "$url")" in "$UPSTREAM"|"$login/halo") return 0 ;; esac
  done < <(git -C "$1" config --get-regexp '^remote\..*\.url$' 2>/dev/null || true)
  return 1
}
lacks_workflow_scope() {  # lacks_workflow_scope: gh's token lists its scopes, without "workflow"; a fine-grained token lists none
  local scopes
  # CLICOLOR_FORCE and GH_FORCE_TTY make gh color the header names even into a pipe
  scopes=$(CLICOLOR_FORCE='' GH_FORCE_TTY='' gh api -i user 2>/dev/null | tr -d '\r' \
    | sed -n '1,/^$/s/^[Xx]-[Oo][Aa][Uu][Tt][Hh]-[Ss][Cc][Oo][Pp][Ee][Ss]:\(.*\)$/,\1,/p') || return 1
  [ -n "$scopes" ] || return 1
  case "$(printf '%s' "$scopes" | tr -d ' ')" in *,workflow,*) return 1 ;; esac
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

# The pushes in step 3 carry Halo's GitHub Actions workflows, which GitHub accepts only from a token with the
# workflow scope. gh asks for that scope only when it signs in as git's credential helper over HTTPS.
if lacks_workflow_scope; then
  printf '      Your GitHub CLI sign-in lacks the "workflow" scope. Halo holds GitHub Actions workflow files,\n'
  printf '      and GitHub refuses to push them without that scope.\n'
  confirm "Add the scope now (gh auth refresh -h github.com -s workflow)?" \
    || stop "nothing was changed. Run: gh auth refresh -h github.com -s workflow, then run the script again."
  gh auth refresh -h github.com -s workflow \
    || stop "nothing was changed. The GitHub CLI could not add the scope. Run: gh auth refresh -h github.com -s workflow, then run the script again."
  ok "added the workflow scope to the GitHub CLI sign-in"
fi

# Up to the plan the script only reads, so every stop before it leaves everything as it was
tip=$(gh api "repos/$UPSTREAM/branches/$BRANCH" --jq .commit.sha 2>/dev/null) \
  || stop "nothing was changed. $UPSTREAM has no branch $BRANCH. Run the script again once it has."

# The working copy is --dir, else the private copy the script runs in, else ./<name>, never a clone inside a clone
here=$(git rev-parse --show-toplevel 2>/dev/null || true)
here_repo=""
[ -z "$here" ] || here_repo=$(repo_of "$(git -C "$here" remote get-url origin 2>/dev/null || true)")
if [ -z "$dir" ]; then
  if [ -n "$here" ] && [ "$here_repo" = "$login/$name" ]; then
    dir=$here
  elif [ -n "$here" ] && is_halo_clone "$here"; then
    case "$here_repo" in
      "$login/halo"|"$UPSTREAM"|"") stop "nothing was changed. You are in $here, a clone of ${here_repo:-Halo}. Run the script from a folder outside it, or choose a folder with --dir." ;;
      "$login"/*) stop "nothing was changed. You are in $here, your copy of $here_repo, not of $login/$name. To use this copy, run the script here with --name ${here_repo#*/}. To make a new one, run it from a folder outside this copy." ;;
      *) stop "nothing was changed. You are in $here, a clone of $here_repo. Run the script from a folder outside it, or choose a folder with --dir." ;;
    esac
  else
    dir=$name
  fi
fi
case "$dir" in /*) shown=$dir ;; *) shown=./$dir ;; esac
if [ -d "$dir/.git" ]; then
  # only a checkout this script made, or a clone of Halo, is reused: its remotes are about to change
  origin_url=$(git -C "$dir" remote get-url origin 2>/dev/null || true)
  case "$(repo_of "$origin_url")" in
    "$login/$name"|"$UPSTREAM") copy=reuse ;;
    *) stop "nothing was changed. $shown is another git repository (origin: ${origin_url:-none}). Choose another folder with --dir." ;;
  esac
  # A partial or shallow clone lacks objects of Halo's history, and git cannot push that history from it
  q=$(printf %q "$dir"); full=""
  if [ "$(git -C "$dir" config --get remote.origin.promisor)" = true ]; then
    kind=partial; full="git -C $q fetch --refetch https://github.com/$UPSTREAM.git main $BRANCH && git -C $q config --unset remote.origin.promisor && git -C $q config --unset remote.origin.partialclonefilter"
  elif [ "$(git -C "$dir" rev-parse --is-shallow-repository)" = true ]; then
    kind=shallow; full="git -C $q fetch --unshallow https://github.com/$UPSTREAM.git main $BRANCH"
  fi
  if [ -n "$full" ] && ! gh api "repos/$login/$name/branches/main" --silent 2>/dev/null; then
    stop "nothing was changed. $shown is a $kind clone, so git cannot copy Halo's history from it to $login/$name. Make it a full clone, then run the script again: $full"
  fi
else
  [ ! -e "$dir" ] || stop "nothing was changed. $shown exists and is not a git repository. Choose another folder with --dir."
  copy=new
fi

# The public fork is needed only for the final submission: --no-fork, or the answer "later", leaves it for another run
fork=later
if [ "$no_fork" -eq 0 ]; then
  # gh prints GitHub's error on standard output when the repository is missing, so only its exit status counts
  if found=$(gh api "repos/$login/halo" --jq '.parent.full_name // "none"' 2>/dev/null); then parent=$found; else parent=missing; fi
  case "$parent" in
    missing) fork=new ;;
    "$UPSTREAM") fork=old ;;
    *) stop "nothing was changed. $login/halo exists and is not a fork of $UPSTREAM. Rename or remove it and run the script again, or run it with --no-fork to leave the fork for later." ;;
  esac
  if [ "$fork" = new ] && [ "$yes" -ne 1 ]; then
    printf '\n      You have no public fork of %s yet. Your final submission goes there, so it needs to exist,\n' "$UPSTREAM"
    printf '      with the %s app on it, before the cutoff.\n' "$APP"
    while :; do
      printf '\n      Create it now, or later by running this script again? [Now/later] '
      read -r answer || stop "nothing was changed."
      case "$answer" in
        ""|now|Now|y|Y|yes) break ;;
        later|Later|n|N|no) fork=later; break ;;
      esac
    done
  fi
fi

width=$(( ${#login} + 1 + (${#name} > 4 ? ${#name} : 4) ))  # the longer of <login>/<name> and <login>/halo
plan_line() {  # plan_line <color> <what> <description>: a longer <what>, such as a full path, gets a line of its own
  if [ "${#2}" -le "$width" ]; then printf '        %s%-*s%s  %s\n' "$1" "$width" "$2" "$plain" "$3"
  else printf '        %s%s%s\n        %*s  %s\n' "$1" "$2" "$plain" "$width" "" "$3"; fi
}
printf '\n      This creates, on the GitHub account %s:\n\n' "$login"
[ "$fork" = later ] || plan_line "$green" "$login/halo" "public fork of $UPSTREAM with its $BRANCH branch, for the final submission"
plan_line "$pink" "$login/$name" "private repository with Halo's history, where you work and push"
plan_line "$pink" "$shown" "a clone of the private repository, with a branch \"work\" made from \"$BRANCH\""
if [ "$fork" = later ]; then
  printf '\n      The public fork is left for a later run of this script. At the end, this run asks you to install\n'
  printf '      the %s app on the private repository.\n' "$APP"
else
  printf '\n      At the end it asks you to install the %s app on both repositories.\n' "$APP"
fi
printf '      Nothing existing is deleted, and it asks before changing anything.\n'
if [ "$yes" -ne 1 ]; then
  printf '\n      Go ahead? [y/N] '
  read -r answer || stop "nothing was changed. Run the script in a terminal."
  case "$answer" in y|Y|yes) ;; *) stop "nothing was changed." ;; esac
fi

step 2 "Public fork"
fork_branch=none
if [ "$fork" = later ]; then
  printf '      left for later. Run this script again to create it, before the cutoff.\n'
else
  # The final code starts from Halo's competition branch, so the fork carries it at Halo's commit. A fork copies
  # only main: step 3 pushes the branch from the clone, and git pushes it only as a fast-forward.
  forked=0
  if [ "$fork" = new ]; then
    gh api --method POST "repos/$UPSTREAM/forks" -F default_branch_only=true --silent
    for _ in $(seq 1 60); do gh api "repos/$login/halo" --silent 2>/dev/null && break; sleep 2; done
    gh api "repos/$login/halo" --silent 2>/dev/null || stop "GitHub did not finish the fork. Run the script again in a minute."
    forked=1
    ok "forked to ${green}https://github.com/$login/halo${plain}"
  else
    skip "https://github.com/$login/halo"
  fi
  [ "$(gh api "repos/$login/halo" --jq .private)" = false ] || stop "$login/halo is private. The fork has to be public."
  fork_id=$(gh api "repos/$login/halo" --jq .id)
  if ! gh api "repos/$login/halo/branches/$BRANCH" --silent 2>/dev/null; then fork_branch=missing
  elif fork_branch=$(gh api "repos/$login/halo/compare/$tip...$BRANCH" --jq .status 2>/dev/null); then :
  else fork_branch=unknown; fi
  case "$fork_branch" in
    identical) skip "branch $BRANCH of $login/halo" ;;
    missing|behind)
      if [ "$forked" -eq 0 ]; then
        if [ "$fork_branch" = missing ]; then printf '      Your public fork %s/halo has no %s branch yet.\n' "$login" "$BRANCH"
        else printf '      Branch %s of your public fork %s/halo is behind %s.\n' "$BRANCH" "$login" "$UPSTREAM"; fi
        confirm "Push $UPSTREAM's $BRANCH branch to it from your clone in step 3?" \
          || stop "nothing was changed. $login/halo needs the $BRANCH branch of $UPSTREAM: run the script again to push it, or with --no-fork to leave the fork for later."
      fi ;;
    ahead|diverged) stop "branch $BRANCH of $login/halo has commits that $UPSTREAM lacks, and the script does not change a branch you committed to. Move them to another branch, set $BRANCH back to $UPSTREAM's (Sync fork, then Discard commits, on https://github.com/$login/halo/tree/$BRANCH), and run the script again." ;;
    *) stop "GitHub could not compare branch $BRANCH of $login/halo with $UPSTREAM. Run the script again in a minute." ;;
  esac
fi

step 3 "Private repository"
if gh api "repos/$login/$name" --silent 2>/dev/null; then
  [ "$(gh api "repos/$login/$name" --jq .private)" = true ] || stop "$login/$name exists and is public. Choose another name with --name."
  skip "https://github.com/$login/$name"
else
  gh api --method POST user/repos -f name="$name" -F private=true -f description="Halo Competition: private work" --silent
  ok "created ${pink}https://github.com/$login/$name${plain}"
fi
private_id=$(gh api "repos/$login/$name" --jq .id)

if [ "$copy" = reuse ]; then
  skip "$shown"
  cd "$dir"
else
  git clone --quiet "https://github.com/$UPSTREAM.git" "$dir"
  cd "$dir"
  git branch --quiet --move main 2>/dev/null || true
  ok "cloned Halo into ${pink}$shown${plain}"
fi
git remote set-url origin "https://github.com/$login/$name.git"
git config --unset-all remote.origin.pushurl 2>/dev/null || true  # pushes go to the private repository only
if [ "$fork" != later ]; then
  git remote get-url public >/dev/null 2>&1 || git remote add public "https://github.com/$login/halo.git"
fi
git remote get-url halo >/dev/null 2>&1 || git remote add halo "https://github.com/$UPSTREAM.git"

# The work starts from the competition branch of the private copy, and from Halo's while the copy has none
git_gh fetch --quiet "https://github.com/$UPSTREAM.git" "$BRANCH"
tip=$(git rev-parse FETCH_HEAD)
if [ -n "$(git_gh ls-remote --heads origin "$BRANCH")" ]; then
  git_gh fetch --quiet origin "$BRANCH"
  base=$(git rev-parse FETCH_HEAD); private_branch=1
else
  base=$tip; private_branch=0
fi
if git rev-parse --verify --quiet work >/dev/null; then
  # an existing copy stays on the branch it is on
  git merge-base --is-ancestor "$base" work || stop "the branch work in $shown does not descend from $BRANCH ($(printf %.12s "$base")), and the script does not change it. Move its commits onto $BRANCH (from main: git rebase --onto $(printf %.12s "$base") main work) or rename it (git branch -m work work-main), then run the script again."
else
  git checkout --quiet -b work "$base"
fi
if [ -z "$(git_gh ls-remote --heads origin main)" ]; then
  main=main
  if ! git rev-parse --verify --quiet refs/heads/main >/dev/null; then  # a clone of another branch has no local main
    git_gh fetch --quiet "https://github.com/$UPSTREAM.git" main
    main=$(git rev-parse FETCH_HEAD)
  fi
  git_gh push --quiet origin "$main:refs/heads/main"
  ok "pushed Halo's history to $login/$name"
else
  skip "branch main of $login/$name"
fi
if [ "$private_branch" -eq 0 ]; then
  git_gh push --quiet origin "$tip:refs/heads/$BRANCH"
  ok "pushed Halo's $BRANCH branch to $login/$name"
else
  skip "branch $BRANCH of $login/$name"
fi
case "$fork_branch" in
  missing|behind)
    git_gh push --quiet "https://github.com/$login/halo.git" "$tip:refs/heads/$BRANCH" \
      || stop "branch $BRANCH could not be pushed to $login/halo. Press Sync fork on https://github.com/$login/halo/tree/$BRANCH, then run the script again."
    ok "pushed Halo's $BRANCH branch to ${green}$login/halo${plain}" ;;
esac

if [ ! -f competition/submission.yaml ]; then
  [ -f "$package/submission.yaml" ] || stop "this checkout has no competition/submission.yaml, and none is next to setup.sh. Put the one from branch $BRANCH of $UPSTREAM next to setup.sh and run the script again."
  mkdir -p competition
  cp "$package/submission.yaml" competition/submission.yaml
fi
if grep -q '^base_commit: ""' competition/submission.yaml; then
  if [ "$fork" != later ]; then
    # The manifest names a commit that the fork's competition branch holds. Halo may have moved on since step 2.
    # gh prints GitHub's error on standard output, so a failed call counts as unknown whatever it printed
    if in_fork=$(gh api "repos/$login/halo/compare/$BRANCH...$base" --jq .status 2>/dev/null); then :; else in_fork=unknown; fi
    if [ "$in_fork" != behind ] && [ "$in_fork" != identical ]; then
      printf '      Branch %s of your public fork %s/halo does not have Halo %s yet.\n' "$BRANCH" "$login" "$(printf %.12s "$base")"
      confirm "Sync it with $UPSTREAM now (GitHub's Sync fork)?" \
        || stop "base_commit is not set. Sync branch $BRANCH of $login/halo with $UPSTREAM on GitHub, then run the script again."
      gh api --method POST "repos/$login/halo/merge-upstream" -f branch="$BRANCH" --silent \
        || stop "GitHub could not sync $login/halo. Press Sync fork on https://github.com/$login/halo/tree/$BRANCH, then run the script again."
      ok "synced ${green}$login/halo${plain} with $UPSTREAM"
    fi
  fi
  sed "s/^base_commit: \"\"/base_commit: \"$base\"/" competition/submission.yaml > competition/submission.yaml.new
  mv competition/submission.yaml.new competition/submission.yaml
  ok "set base_commit in competition/submission.yaml to Halo $(printf %.12s "$base")"
fi

step 4 "Install the $APP app"
if [ "$fork" = later ]; then
  ids="repository_ids[]=$private_id"; picked="${pink}$login/$name${plain}"
else
  ids="repository_ids[]=$fork_id&repository_ids[]=$private_id"; picked="${pink}$login/$name${plain} and ${green}$login/halo${plain}"
fi
install="https://github.com/apps/$APP/installations/new/permissions?suggested_target_id=$user_id&$ids"
cat <<INSTALL

      GitHub needs one confirmation in the browser. Open this page and press Install:

        $install

      Keep "Only select repositories" and tick only $picked.
      The app copies at most five private and five public repositories per installation,
      so "All repositories" can leave yours out.
      If the app is already on your account, add $picked there and save.
INSTALL
if command -v xdg-open >/dev/null 2>&1; then xdg-open "$install" >/dev/null 2>&1 || true
elif command -v open >/dev/null 2>&1; then open "$install" >/dev/null 2>&1 || true; fi
printf '\n      Press Enter when the app is installed. '
read -r _ || true

again="bash competition/setup.sh"
[ "$name" = halo-private ] || again="$again --name $name"
cat <<DONE

Ready. Your private copy is in $PWD, on the branch "$(git symbolic-ref --short -q HEAD || echo "(detached)")". Go there first:

    cd $(printf %q "$PWD")

  Work on "work", or on any branch that starts from "$BRANCH".
  Push often (git push -u origin work). The app copies your pushed branches about every 30 minutes,
  and its record shows when it first saw your work. It sends no reply.
  Before Dec 13, 11:59 PM PT (Dec 14, 7:59 AM UTC), push your final code to your public fork (git push public work),
  with competition/submission.yaml filled in and competition/SUBMISSION.md written.
DONE
if [ "$fork" = later ]; then
  printf '  You skipped the public fork: run %s in your copy before the cutoff to create it.\n' "$again"
fi
