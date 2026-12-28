# OpenFactory by Agently POC

A POC of [OpenFactory](https://github.com/AgentlyLabs/openfactory), an open source terminal app made by [Agently](https://agently.dev). It puts the AI coding tools you already pay for on one screen, gives them work, and shows what they shipped.

This folder holds notes and printscreens from trying version 1.23.0. It has no application code.

## Install

You need Git, Node.js 18 or newer, and one AI coding CLI that is signed in. Claude Code and Codex can build and review with no extra configuration.

```bash
npm install -g @agentlylabs/openfactory
openfactory --version
```

| Task | Command |
|---|---|
| Try it without installing | `npx @agentlylabs/openfactory` |
| Update | `openfactory update` |
| Remove | `npm uninstall -g @agentlylabs/openfactory` |

## How to run

Run these from the root of this repo:

```bash
cd pocs/openfactory-agently-poc
openfactory open .
```

1. Press `a` to see your AI accounts and connect one.
2. Press `f` to see your factories, then `Enter` to open this one.
3. Press `n` to give it work. This POC used `build a web memory game`.
4. Follow the agent on the Work tab.
5. Review the branch it made. Nothing is merged for you.

The same task from the terminal, with no screen:

```bash
openfactory run "build a web memory game" --with claude-code
```

An agent changes files and runs commands, so use this only in projects you trust.

## How it works

1. OpenFactory finds the AI tools on your computer. Each tool keeps its own sign-in.
2. A factory is a project folder on the OpenFactory screen.
3. Each task gets its own Git worktree and branch, so your working copy does not change.
4. An agent works there. In this POC the builder was `claude-code`.
5. The result waits on that branch until you merge it.
6. The Performance page is computed from the Git history of the repo.

## Architecture

![How one task moved through OpenFactory](docs/architecture.png)

## Printscreens

### Every factory

![List of every factory](printscreens/factories.png)

This page opens with `f`. It lists each factory and its state. Here there is one, `openfactory-agently-poc`. It is not running, it needs a look, and 7 changes shipped in 7 days.

The left column is on every page:

| Section | Key | Shows |
|---|---|---|
| Chats | `c` | Your chats with agents. A `!` marks one that needs attention |
| Usage | `s` | New tokens used this week |
| Accounts | `a` | Each AI tool, and how much of its plan is used |
| Factories | `f` | Your projects |

The top right corner says how many agents are at work and how many things wait for you.

### Performance

![Performance tab](printscreens/performance.png)

This tab compares the last 7 days with the 7 days before.

| Tile | Meaning | Here |
|---|---|---|
| Shipped | Changes that reached the main branch | 7, down 56% from 16 |
| Time to land | Typical time from first commit to landed | no value |
| Were repairs | Share of the changes that were fixes | 0% |
| Taken back | Changes that were undone | 0 |

The chart shows the changes shipped on each of the 14 days, read from `origin/HEAD`. The numbers cover the whole `ai-playground` repo, because this folder is inside it.

### Work

![Work tab while an agent builds](printscreens/work.png)

This tab follows one task while it runs. The task is `build a web memory game`.

* **Right now: Build** shows the last message and the last commands of the agent. The two grey bars cover local paths.
* **What you can do** offers `s` to stop it. You can talk to the agent with `t` only after it ends or you stop it.
* **The way so far** lists the steps. The builder, `claude-code`, had been working for 13 seconds.

The red 9 next to Setup means that none of the 9 rows of the OpenFactory standard pass yet. This POC gave work to an agent without running `openfactory setup` first.

## Features

| Feature | Why |
|---|---|
| All AI accounts on one screen | You see how much of each plan is left |
| One worktree for each task | Agents do not touch your working copy |
| Live view of the work | You see what an agent does and can stop it |
| Performance page | You see what shipped and how much was repair |
| Setup check with 9 rows | It lists what the project lacks for agents to work well |

## Stack

| Tool | Why |
|---|---|
| OpenFactory 1.23.0 | The app this POC tries. It has no npm dependencies |
| Node.js 18 or newer | Runs OpenFactory |
| Git | Gives each task a worktree and a branch |
| Claude Code | The agent that built the task |

## Commands

| Command | Does |
|---|---|
| `openfactory` | Opens the screen |
| `openfactory setup --plan` | Lists the files a setup would add, and writes none |
| `openfactory setup` | Adds the roles, workflows and checks that are missing |
| `openfactory check` | Checks the project against the 9 rows |
| `openfactory pace` | Prints the Performance numbers |
| `openfactory accounts` | Shows what is left of each AI plan |
| `openfactory usage` | Shows what used each plan |
| `openfactory run` | Lists your tasks and workers |

## Result

The agent finished the memory game and committed it on its own branch. It is not merged, so it is not in this folder.
