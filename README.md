# code-genie

An AI software factory with persistent memory. Code Genie is a web chat
interface where an AI agent plans tasks, reads and writes files in a folder you
select, spawns specialised subagents, and pauses to ask you questions when it
needs clarification. It remembers facts about you across sessions using Mem0.

Built on LangChain's deepagents (planning/todos, filesystem tools, subagent
delegation via the task tool) and LangGraph (the interrupt/resume primitive
that powers human in the loop, both for the ask_user tool and for Plan mode's
approve before write gate), plus Mem0 for persistent memory.

## Architecture

![Code Genie architecture](https://i.postimg.cc/br2W2v7L/diagram.png)

You ask, the agent loop plans with the LLM, then uses its tools. Plan mode
approves before changes, Auto mode builds freely, and memory is remembered
across chats.

## Stack

- Backend: Node.js and Express
- Agent: LangChain's deepagents (`createDeepAgent`), running on LangGraph, with
  a `FilesystemBackend` scoped to the selected folder and named subagents
  (Researcher, Builder, Reviewer) wired through deepagents' task tool
- Human in the loop: a custom `ask_user` tool that calls LangGraph's
  `interrupt()`, plus deepagents' built in HITL middleware (`interruptOn`) for
  Plan mode's write approval gate. Both pause and resume through a LangGraph
  checkpointer keyed by chat id
- Frontend: plain HTML, CSS and JS in `public/`
- LLM: SCX.ai (OpenAI compatible), called through `@langchain/openai`'s
  `ChatOpenAI` client with a custom `baseURL`
- Memory: Mem0 platform when `MEM0_API_KEY` is set, otherwise a local fact store
  that mimics Mem0 by extracting durable facts with the LLM

## Run

```
npm install
npm start
```

Then open http://localhost:4567

Configuration lives in `.env` (SCX key, model, optional Mem0 key, port).

## Features

- Select any folder on your machine and let the agent work inside it
- File tools: list, read, write, edit (scoped to the selected folder)
- Live plan (todos) that updates as the agent works
- Subagents spawn with their name shown in translucent text
- Human in the loop: the agent asks clarifying questions mid task and waits
  for your answer before continuing
- Plan and Auto modes: Plan asks for approval before any file change, Auto
  builds freely
- Sidebar of past chats with auto generated titles
- Per chat memory plus global memory you can promote facts into

## Layout

```
server.js          Express server and routes
lib/scx.js         SCX.ai streaming client (used for chat title generation)
lib/agent.js       deepagents + LangGraph: agent construction, streaming,
                    interrupt/resume for ask_user and Plan mode approval
lib/memory.js      Mem0 (cloud) or local fact store
lib/store.js       Chat persistence
lib/env.js         Minimal .env loader
public/            Frontend (index.html, style.css, app.js)
lamp.png Genie.png Logo and genie artwork
```
