// Code Genie agent loop, backed by LangChain's deepagents (planning/todos,
// filesystem tools, subagent delegation) and LangGraph (the interrupt/resume
// primitive that implements human-in-the-loop).
const { createDeepAgent, FilesystemBackend } = require("deepagents");
const { ChatOpenAI } = require("@langchain/openai");
const { MemorySaver, Command, interrupt } = require("@langchain/langgraph");
const { tool } = require("@langchain/core/tools");
const { z } = require("zod");

// SCX is OpenAI-compatible, so ChatOpenAI with a custom baseURL talks to it
// directly with no extra client code.
const model = new ChatOpenAI({
  model: process.env.SCX_MODEL || "coder",
  apiKey: process.env.SCX_API_KEY || "x",
  configuration: { baseURL: process.env.SCX_BASE_URL || "https://api.scx.ai/v1" },
  streaming: true,
  maxTokens: 8000
});

// The human-in-the-loop tool. Calling interrupt() pauses the LangGraph run
// and surfaces its argument as the run's __interrupt__ value; the graph only
// resumes when the server re-invokes it with `new Command({ resume: answer })`
// against the same thread id, and interrupt() then returns that answer.
const askUserTool = tool(
  async ({ question }) => {
    const answer = interrupt({ question: question });
    return "User answered: " + answer;
  },
  {
    name: "ask_user",
    description: "Pause and ask the user a clarifying question when requirements " +
      "are ambiguous. Use this before making big assumptions.",
    schema: z.object({ question: z.string() })
  }
);

const SUBAGENT_SUFFIX = " You may use the file tools. Report a concise result.";

// Named subagents deepagents wires up behind its built-in "task" tool, so the
// model delegates focused work the same way it used to via spawn_agent.
const subagents = [
  {
    name: "Researcher",
    description: "Investigates the codebase or open requirements and reports findings. " +
      "Good for research before building.",
    systemPrompt: "You are Researcher, a focused subagent inside Code Genie." + SUBAGENT_SUFFIX
  },
  {
    name: "Builder",
    description: "Implements a focused, self-contained piece of code.",
    systemPrompt: "You are Builder, a focused subagent inside Code Genie." + SUBAGENT_SUFFIX
  },
  {
    name: "Reviewer",
    description: "Reviews code that was just written for correctness and quality.",
    systemPrompt: "You are Reviewer, a focused subagent inside Code Genie." + SUBAGENT_SUFFIX
  }
];

const BASE_PROMPT =
  "You are Code Genie, an expert software engineering agent.\n" +
  "Working style (always follow this):\n" +
  "1. For any task with more than one step, plan first with the todo tool, then " +
  "keep it updated as you go. Make todos concrete: name the actual files and " +
  "sections each step covers, not vague steps like 'add styling'.\n" +
  "2. Use the file tools to actually build things in the user's selected folder. " +
  "Do not just describe code, write the files.\n" +
  "3. Delegate focused, self-contained subtasks to the Researcher, Builder, or " +
  "Reviewer subagent via the task tool so heavy work runs in isolation.\n" +
  "4. When requirements are ambiguous, call ask_user instead of guessing.\n" +
  "Use Markdown in your replies. Be concise and never use emojis.\n";

// One checkpointer for the process. This is what makes ask_user's pause/resume
// possible: LangGraph replays state up to the interrupt point using it, keyed
// by thread_id (we use the chat id).
const checkpointer = new MemorySaver();

function buildAgent(folder, mode) {
  const backend = folder ? new FilesystemBackend({ rootDir: folder }) : undefined;
  let systemPrompt = BASE_PROMPT;
  systemPrompt += folder ? "\nProject folder: " + folder + "\n"
    : "\nNo folder is selected yet. If the task needs files, ask the user to pick one.\n";
  if (mode === "plan") {
    systemPrompt += "\nYou are in PLAN mode. Lay out the plan first, then wait for the " +
      "user to approve before you write or edit any files.\n";
  }
  return createDeepAgent({
    model: model,
    backend: backend,
    tools: [askUserTool],
    subagents: subagents,
    systemPrompt: systemPrompt,
    checkpointer: checkpointer,
    // Plan mode reuses the same interrupt mechanism as ask_user, but through
    // deepagents' built-in HITL middleware: it pauses before write_file/
    // edit_file execute and waits for an approve/edit/reject decision.
    interruptOn: mode === "plan" ? { write_file: true, edit_file: true } : undefined
  });
}

const subagentSeen = {}; // thread_id -> Set of subagent names already spawned this turn

function subagentName(nodeName) {
  return subagents.some(function (s) { return s.name === nodeName; }) ? nodeName : null;
}

// Runs one chat turn to completion, looping through interrupt/resume cycles
// as needed, and translating deepagents/LangGraph stream events into the
// same event schema the frontend already understands (text, subtext, agent,
// todos, tool, file, ask).
async function run(opts) {
  const threadId = opts.chatId;
  const agentApp = buildAgent(opts.folder, opts.mode);
  const config = { configurable: { thread_id: threadId } };
  subagentSeen[threadId] = new Set();

  const messages = opts.messages.slice();
  if (opts.memoryContext) {
    const last = messages[messages.length - 1];
    if (last && last.role === "user") {
      last.content = "What you remember about this user:\n" + opts.memoryContext +
        "\n\n" + last.content;
    }
  }

  let input = { messages: messages };
  let finalText = "";
  const pendingWrites = {}; // tool_call_id -> { action, path }, awaiting the tool's result message

  for (;;) {
    const stream = await agentApp.stream(input, Object.assign({}, config, { streamMode: ["messages", "updates"] }));

    for await (const [mode, chunk] of stream) {
      if (mode === "messages") {
        const msgChunk = chunk[0];
        const meta = chunk[1] || {};
        // Only forward assistant text deltas. Tool-result chunks (e.g. the
        // ask_user tool's "User answered: ..." return value) also flow
        // through this stream and must not be echoed back as agent output.
        if (!msgChunk || msgChunk._getType() !== "ai") continue;
        // Content can arrive as a plain string or, for some providers, as an
        // array of content parts (e.g. [{ type: "text", text: "..." }]).
        const text = msgChunk.content;
        const flat = Array.isArray(text)
          ? text.map(function (p) { return typeof p === "string" ? p : (p && p.text) || ""; }).join("")
          : (typeof text === "string" ? text : "");
        if (!flat) continue;
        const node = meta.langgraph_node || "";
        const subName = subagentName(node);
        if (subName) {
          if (!subagentSeen[threadId].has(subName)) {
            subagentSeen[threadId].add(subName);
            opts.emit({ type: "agent", phase: "spawn", name: subName, instructions: "" });
          }
          opts.emit({ type: "subtext", name: subName, text: flat });
        } else {
          opts.emit({ type: "text", name: "", text: flat });
        }
      } else if (mode === "updates") {
        if (chunk.__interrupt__) continue; // handled after the loop via getState
        for (const nodeName of Object.keys(chunk)) {
          const update = chunk[nodeName];
          if (!update) continue;

          if (update.todos) opts.emit({ type: "todos", todos: normalizeTodos(update.todos) });

          // StateBackend (used when no folder is selected) tracks writes in
          // graph state directly.
          if (update.files) {
            for (const p of Object.keys(update.files)) {
              opts.emit({ type: "file", action: "write", path: p });
            }
          }

          // FilesystemBackend (used once a folder is selected) writes
          // straight to disk instead, so watch the write_file/edit_file
          // tool call/result pair to know a real write happened.
          for (const m of update.messages || []) {
            if (m._getType && m._getType() === "ai" && m.tool_calls) {
              for (const tc of m.tool_calls) {
                if (tc.name === "write_file" || tc.name === "edit_file") {
                  pendingWrites[tc.id] = { action: tc.name === "write_file" ? "write" : "edit", path: tc.args.file_path || tc.args.path };
                }
              }
            }
            if (m._getType && m._getType() === "tool" && pendingWrites[m.tool_call_id]) {
              const w = pendingWrites[m.tool_call_id];
              delete pendingWrites[m.tool_call_id];
              if (!/error/i.test(String(m.content))) opts.emit({ type: "file", action: w.action, path: w.path });
            }
          }

          const subName = subagentName(nodeName);
          if (subName && subagentSeen[threadId].has(subName)) {
            opts.emit({ type: "agent", phase: "done", name: subName });
            subagentSeen[threadId].delete(subName);
          }
        }
      }
    }

    const state = await agentApp.getState(config);
    const task = state.tasks && state.tasks[0];
    const pendingInterrupt = task && task.interrupts && task.interrupts[0];

    if (pendingInterrupt) {
      const value = pendingInterrupt.value || {};
      const question = value.question || describeApproval(value);
      opts.emit({ type: "tool", name: "ask_user", label: "Asking for clarification" });
      const answer = await opts.askUser(question);
      input = new Command({ resume: resumeValueFor(value, answer) });
      continue;
    }

    // The last array element isn't reliably the final answer: a resumed
    // tool's result message can land after the AI reply that used it. Walk
    // back to the most recent assistant message instead.
    const outMessages = (state.values && state.values.messages) || [];
    for (let i = outMessages.length - 1; i >= 0; i--) {
      const m = outMessages[i];
      if (m && m._getType && m._getType() === "ai") {
        finalText = typeof m.content === "string" ? m.content : "";
        break;
      }
    }
    break;
  }

  delete subagentSeen[threadId];
  return finalText;
}

// Plan-mode file writes are paused by deepagents' HITL middleware, which
// surfaces a structured actionRequests/reviewConfigs payload rather than a
// plain question. Turn that into a readable approval question, and turn a
// plain-language answer back into the HITLResponse decision it expects.
function describeApproval(value) {
  if (!value.actionRequests) return "Approve this action?";
  return "Here is my plan above. Approve it so I can start making changes, " +
    "or tell me what to adjust.\n\n" +
    value.actionRequests.map(function (a) {
      return a.name + "(" + JSON.stringify(a.args) + ")";
    }).join("\n");
}

function resumeValueFor(value, answer) {
  if (!value.actionRequests) return answer;
  const lower = answer.trim().toLowerCase();
  const isYes = lower === "y" || lower === "yes" || lower === "ok" ||
    lower.startsWith("approve") || lower.startsWith("proceed") ||
    lower.startsWith("go") || lower.startsWith("sure") || lower.startsWith("yep");
  return {
    decisions: value.actionRequests.map(function () {
      return isYes ? { type: "approve" } : { type: "reject", message: answer };
    })
  };
}

function normalizeTodos(todos) {
  return todos.map(function (t) {
    return { task: t.content || t.task, status: t.status };
  });
}

module.exports = { run };
