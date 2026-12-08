---
layout: post
title: "Build a Logged-In Browser Your AI Agents Can Use from Anywhere"
categories: [AI, Coding Agents, MCP, Productivity, Raspberry Pi]
image: /images/remote-browser-for-ai-agents-social.png
---

When I ask a coding agent to summarize my LinkedIn notifications or pull my latest stats, the hard part isn't getting it to click around. It's getting it past the login screen without handing it my password or interrupting what I'm doing on my laptop.

My solution was to put a dedicated browser on a Raspberry Pi 4 at home. I log in by hand, the browser keeps its sessions, and my agents can connect to it from wherever they're running. An old laptop, a Mac mini, or any other computer you can leave on works too.

![An AI agent uses Playwright MCP to reach a logged-in Chromium browser at home through a private SSH tunnel over Tailscale.](/images/remote-browser-for-ai-agents.svg)

## Why a browser at home?

A fresh browser starts with no cookies, so you end up logging in again and dealing with 2FA. Giving an agent your everyday browser solves the login problem, but then you're sharing tabs and the agent stops when you close your laptop. A browser on a cloud VM can stay up, but a new device and a different network can prompt another sign-in check.

A dedicated browser at home gives me one place to log in and one browser profile to maintain. My agent can run on my laptop at a café or on a cloud VM, but the browser itself stays at home. That doesn't exempt automation from a site's rules, and it doesn't keep sessions alive forever. It just means I don't start from an empty browser every time.

## 1. Start Chromium with a dedicated profile

On the home machine, install Chrome or Chromium. This is the command I use as a starting point on Linux:

```bash
chromium --user-data-dir="$HOME/agent-browser-profile" \
  --remote-debugging-port=9222 about:blank
```

The executable name varies by platform. The important parts are the dedicated profile and the debugging port. The profile keeps the agent's sessions separate from my everyday browser. It's also required for remote debugging in [Chrome 136 and later](https://developer.chrome.com/blog/remote-debugging-port). The port exposes the Chrome DevTools Protocol (CDP), which Playwright uses to control the browser.

Keep the debugging port on loopback. On the home machine, `curl -fsS http://127.0.0.1:9222/json/version` should return browser metadata; verify the listener isn't bound to a LAN or public interface before proceeding. Once it's working, configure it to start when your desktop session starts, using desktop autostart on Linux or a LaunchAgent on macOS. Starting on a blank page helps on a Pi. An idle browser is cheap; a live social feed left open isn't.

## 2. Log in by hand

Open the dedicated browser on the home machine, either at its desktop or through private screen sharing. Sign in only to the accounts the agent needs and complete any 2FA prompts yourself. The agent doesn't need your passwords, but it can act as you using the resulting sessions. Treat the browser profile and access to it accordingly.

## 3. Reach it privately with Tailscale and SSH

Install [Tailscale](https://tailscale.com/) on the home machine and on the machine that runs the browser MCP server. Join them to the same tailnet and restrict access so only the devices or identities you trust can SSH into the browser host. For this example, the home machine runs an [OpenSSH server reachable over Tailscale](https://tailscale.com/docs/reference/ssh-over-tailscale), with local forwarding enabled. No router port forwarding is needed.

From the machine running the MCP server, open an SSH tunnel to the browser host. Replace `your-user` and `browser-host` with your SSH username and the host's Tailscale name or IP:

```bash
ssh -N -o ExitOnForwardFailure=yes \
  -L 127.0.0.1:9222:127.0.0.1:9222 your-user@browser-host
```

Leave that running and test from a second terminal on the same machine:

```bash
curl -fsS http://127.0.0.1:9222/json/version
```

If you get browser metadata back, the tunnel works. The first `127.0.0.1:9222` is the listener on the agent machine; the second is Chromium on the home machine. Neither listener needs to be public. If you have agents running on several hosts, each host that runs its own MCP server needs its own tunnel.

## 4. Attach Playwright MCP to the running browser

[MCP](https://modelcontextprotocol.io/) is how an agent gets tools like opening a page, clicking a button, or reading what's on screen. Instead of letting [Playwright MCP](https://github.com/microsoft/playwright-mcp) launch a fresh browser, point it at the CDP endpoint through the tunnel. With Node.js and `npx` installed on the agent machine, use this command:

```bash
npx @playwright/mcp@latest --cdp-endpoint http://127.0.0.1:9222
```

You don't need to run that separately if your agent client launches it for you. Here's how to configure two clients:

**Claude Code**

```bash
claude mcp add remote-browser -- npx @playwright/mcp@latest --cdp-endpoint http://127.0.0.1:9222
```

**Codex** (`~/.codex/config.toml`)

```toml
[mcp_servers.remote-browser]
command = "npx"
args = ["@playwright/mcp@latest", "--cdp-endpoint", "http://127.0.0.1:9222"]
```

Other clients that support local MCP servers can use the same command and arguments. Start with something read-only: “Open my LinkedIn notifications and summarize them. Don't click any actions or send anything.”

For a scheduled job like recording a daily follower count, I don't need MCP at all. A Playwright script can attach to the same browser with `chromium.connectOverCDP("http://127.0.0.1:9222")`. If the script runs on the home machine, it doesn't need the tunnel, and the job can run even when my laptop is closed.

## A few rules I follow

- **Treat CDP like account access.** Anyone who can reach the endpoint can control the browser and access its sessions. I don't publish it or expose it to my whole tailnet, and I close the tunnel when I don't need it.
- **Read first, confirm before writing.** I ask for summaries by default and review actions like sending invites or posting. A browser profile isn't a permission boundary: tool instructions aren't a substitute for limiting the accounts an agent can reach. I also treat instructions found on web pages as untrusted content.
- **Follow each site's automation rules.** A stable browser profile doesn't make prohibited automation okay. For recurring jobs, use an official API when one is available and fits the task.
- **Close heavy tabs and expect to log in again.** Sessions expire. When one does, I open the home browser and sign back in by hand.

That's the part I wanted: one cheap machine at home, one browser I sign into myself, and no need to reopen my laptop just so an agent can read a page.
