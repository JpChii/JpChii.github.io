This is my journey into a complete TUI based workflow. It's my opinionated setup for this age of AI engineering with coding agents.

## Where I started: VS Code + WSL

I'm a VS Code user on WSL, and I heavily used all the plugins. But I prefer running Claude Code in my Ubuntu WSL terminal, because the terminal setup just feels right for it.

The problem was the WSL extension. On some days it would suddeåly stop working, and setting it up again was a pain. This kept happening.

## Trying Neovim

Around then I came across Omarchy and wanted to try Neovim for development. I migrated to Neovim on Ubuntu WSL, and it worked out. Neovim is not VS Code, but with LSP and all the powerful plugins out there, it serves my needs.

## The real problem: too many tabs

On a day I work on multiple features, that means multiple branches. Three tabs per feature:

1. Neovim
2. Claude Code
3. Running the app, git commands etc.

It was becoming a pain. I'd have multiple Claude Code sessions running, all mixed in between my Neovim and app terminals, and finding the one I wanted was a mess.

PS: I recently started using git worktrees, and they saved me from switching branches and stashing all the time. The tab problem stayed though.

## Rex, and why I moved on

Then I came across Rex when it was released last week. It looked like a really nice way to organise projects. Instead of switching between Ubuntu tabs, I could see the live status of my agents in one place.

But it required an account to set up. For something that lives in my terminal, that was a dealbreaker for me, so I went looking for an open source alternative.

## Herdr

That's how I found [Herdr](https://herdr.dev/). It does what I wanted from Rex, minus the account. It's open source and runs right in the terminal.

Keyboard based switching between workspaces and agents, and creating new terminals, has made my workflow really fast.

![Herdr with one workspace per feature in the sidebar, live agent status below it, and claude, neovim and app tabs along the top](/assets/images/herdr-workspace-generic.png)

The sidebar lists my workspaces (one per feature) and below it every agent, so I can see them all at once.

I talk about Claude Code in this post because that's what I use, but Herdr isn't tied to it. It works with lots of other coding agents, with official integrations for many of them (`herdr integration install <agent>`), and it has plugins for extending it. The file viewer I use further down is one. The [integrations](https://herdr.dev/tui/docs/integrations/) and [plugins](https://herdr.dev/tui/docs/plugins/) docs list what's available.

## Installing Herdr

Installing was a simple script pull and install. One command, straight from the [install docs](https://herdr.dev/tui/docs/install/):

```bash
curl -fsSL https://herdr.dev/install.sh | sh
```

Then start it with:

```bash
herdr
```

If your shell can't find `herdr`, restart the terminal or check that the install directory is on your PATH. Already use Homebrew? `brew install herdr` works too. To update later, run `herdr update`.

## The best part: it's still there tomorrow

This is the part I want to give a proper shoutout to. Herdr is server based. It starts a background server, and the panes, shells and agents live inside that server, not inside the terminal window you happen to have open.

So at the end of the day I press `prefix+q` to detach. I can close the terminal, close the laptop, go to bed. Next day I open a terminal and run `herdr`, and everything just pops up: same workspaces, same tabs, same agents, and Claude is exactly where I left it. No setting up three tabs per feature again.

PS: from the docs, detach and reattach keeps your processes alive. If the whole server restarts (a reboot, say), the layout comes back but running processes don't. I haven't tested that part yet. The [session state docs](https://herdr.dev/docs/session-state/) explain what survives in each case.

## My setup

The docs I still go back to: [herdr keyboard docs](https://herdr.dev/tui/docs/keyboard/).

### Keybindings

Herdr has a prefix key, default `ctrl+b` (yes, same as tmux). Press it, let go, then press the next key. Most defaults are really easy with the prefix, so I left them alone. Two things I changed, because I do them all day:

| What | Key |
| --- | --- |
| Loop through agents | `alt+a` (changed) |
| Jump to workspace 1..n | `alt+1..n` (changed) |
| New workspace | `prefix+shift+n` |
| Rename workspace | `prefix+shift+w` |
| New tab | `prefix+c` |
| Rename tab | `prefix+shift+t` |
| Goto picker (search agents, tabs, branches) | `prefix+g` |
| Detach, leave everything running | `prefix+q` |

PS: forgot a binding? `prefix+?` shows every active binding.

Here's the `[keys]` part of my `~/.config/herdr/config.toml`:

```toml
[keys]
indexed.workspaces = "alt"
next_agent = "alt+a"
previous_agent = "prefix+,"
```

`indexed.workspaces = "alt"` is what gives me `alt+1..n` for workspaces. `next_agent` loops through agents, and previous agent sits on the prefix as `prefix+,`.

### Naming everything at setup

Whenever I create a workspace, I rename it right away. Same for terminal tabs. Every workspace gets the same three tabs: `claude`, `neovim`, `app`.

It sounds like a small thing, but this is what made the whole setup click for me. The sidebar now reads like a map of my day: one workspace per feature, and I know what's in each without opening anything.

You can see it in the screenshot above: one workspace per feature in the sidebar, and the same three tabs along the top.

### Making the sidebar mine

The sidebar is fully configurable, and I spent a bit of time on it because it's the thing I look at all day. I'm on the Dracula theme with green as my accent. Each workspace shows its name and, under it, the branch and git status. Each agent shows its name, the workspace it belongs to, and its tab. That's why my sidebar in the screenshot reads the way it does.

```toml
[ui.sidebar.spaces]
row_gap = 1
rows = [
  [{ token = "state_icon" }, { token = "workspace", fg = "#1DB954", bold = true }],
  [{ token = "branch", fg = "#8BE9C0" }, { token = "git_status", dim = true }],
]
```

The full config is in the "My full config" section below if you want to copy it.

<img src="/images/herdr.png">

### A file viewer plugin

One plugin I added is [herdr-file-viewer](https://github.com/smarzban/herdr-file-viewer), a read-only file viewer that opens right next to my panes. I bound it to `prefix+f` for a split and `prefix+shift+f` for a tab.

```bash
herdr plugin install smarzban/herdr-file-viewer
```

### Git worktree workflow

One workspace per feature, and one worktree per workspace:

```bash
git checkout -b feat/new-branch
git checkout main
git worktree add trees/new-feature feat/new-branch
```

The `git checkout main` in the middle matters. Git won't add a worktree for a branch that's already checked out, so I switch back to main first.

Then I create a herdr workspace, rename it to the feature, `cd` into the worktree, and set up the three tabs. No more stashing or switching branches. If you're new to worktrees, the [git worktree docs](https://git-scm.com/docs/git-worktree) are worth a read.

### My full config

<details markdown="1">
<summary>~/.config/herdr/config.toml</summary>

```toml
onboarding = false

[ui.toast]
delivery = "system"
delay_seconds = 0

[theme]
name = "dracula"
auto_switch = false

[ui]
status_indicators = "symbols"
accent = "#FFB86C"
pane_borders = "always"
pane_outer_borders = true
pane_gaps = true

[ui.sidebar.spaces]
row_gap = 1
rows = [
  [{ token = "state_icon" }, { token = "workspace", fg = "#1DB954", bold = true }],
  [{ token = "branch", fg = "#8BE9C0" }, { token = "git_status", dim = true }],
]

[ui.sidebar.agents]
row_gap = 1
rows = [
  [{ token = "state_icon" }, { token = "agent", fg = "#1DB954", bold = true }],
  [{ token = "workspace", fg = "#8BE9C0" }, { token = "tab", dim = true }, { token = "machine", dim = true }],
]

[theme.custom]
accent = "#1DB954"
active_row_bg = "#44475A"
selection_bg = "#343746"

[keys]
indexed.workspaces = "alt"
next_agent = "alt+a"
previous_agent = "prefix+,"

[[keys.command]]
key = "prefix+f"
type = "plugin_action"
command = "herdr-file-viewer.open-file-viewer"
description = "open file viewer (split)"

[[keys.command]]
key = "prefix+shift+f"
type = "plugin_action"
command = "herdr-file-viewer.open-file-viewer-tab"
description = "open file viewer (tab)"
```

</details>

## A typical day

Here's what it looks like in practice. I'm working on feature 1 and I've just sent something to Claude. While it works, I want to look at the code changes Claude made in feature 3.

1. `alt+4` –> switch to the feature 3 workspace (it's the 4th one in my sidebar)
2. `prefix`, then `2` –> jump to the neovim tab
3. `<leader>gg` in Neovim –> look at the diff

Three key combos, no hunting through tabs. And when I'm done, `alt+1` takes me straight back to feature 1, where Claude is hopefully finished.

## What's next: Herdr on mobile

Because Herdr is server based, the natural next step for me is taking this beyond my desk: managing my Claude and agent sessions from my phone.

I haven't set this up yet, but per the docs it works over SSH. You run `herdr` on the remote host, detach, and reattach later from wherever you are. Any SSH client should do. If it works the way it reads, I could check which agent is blocked or done from my phone, and send the next prompt without opening the laptop.

There's also an official integration for Claude Code that can resume agent sessions after a restart (`herdr integration install claude`). That's on my list to try too.

I'll write a follow-up once I've actually done it.

## Wrapping up

What still bugs me: Ctrl+Shift+F from my Ubuntu WSL terminal doesn't work inside Herdr, so I had to add a custom keybinding for it.

This setup is for you if:

- you work on WSL
- you prefer Linux or Mac over Windows for development
- you want a terminal native development workflow

It's opinionated, and it's what works for me right now with multiple coding agents running at once. Take what's useful and change the rest.

PS: the setup isn't perfect and I'll keep tweaking it. I'll keep this post updated as my workflow changes. If you've got a better way to do any of this, let me know.
