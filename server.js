const env = require("./lib/env");
env.loadEnv();

const express = require("express");
const fs = require("fs");
const path = require("path");
const os = require("os");

const store = require("./lib/store");
const memory = require("./lib/memory");
const agent = require("./lib/agent");
const scx = require("./lib/scx");

const app = express();
app.use(express.json({ limit: "5mb" }));
app.use(express.static(path.join(__dirname, "public")));

// Serve the two images from the project root.
app.get("/lamp.png", function (req, res) { res.sendFile(path.join(__dirname, "lamp.png")); });
app.get("/genie.png", function (req, res) { res.sendFile(path.join(__dirname, "Genie.png")); });

const GLOBAL_SCOPE = "global"; // memories shared across every chat session
function sessionScope(chatId) { return "s_" + chatId; } // memory private to one chat

// Pending human-in-the-loop questions waiting for an answer.
const pending = {};
let questionCounter = 0;

// --- Chats ---------------------------------------------------------------

app.get("/api/chats", function (req, res) {
  res.json(store.listChats());
});

app.get("/api/chats/:id", function (req, res) {
  const chat = store.getChat(req.params.id);
  if (!chat) return res.status(404).json({ error: "not found" });
  res.json(chat);
});

app.post("/api/chats", function (req, res) {
  const id = "c" + Date.now();
  const chat = { id: id, title: "New chat", folder: req.body.folder || "", messages: [], updated: Date.now() };
  store.saveChat(chat);
  res.json(chat);
});

app.delete("/api/chats/:id", function (req, res) {
  store.deleteChat(req.params.id);
  res.json({ ok: true });
});

// --- Folder browsing -----------------------------------------------------

app.get("/api/dirs", function (req, res) {
  let p = req.query.path || "";
  try {
    // On Windows, an empty path means "show the drive letters".
    if (!p && process.platform === "win32") {
      const drives = [];
      for (let i = 67; i <= 90; i++) { // C..Z
        const letter = String.fromCharCode(i) + ":\\";
        if (fs.existsSync(letter)) drives.push({ name: letter, path: letter });
      }
      return res.json({ path: "", parent: null, dirs: drives });
    }
    if (!p) p = os.homedir();
    const entries = fs.readdirSync(p, { withFileTypes: true });
    const dirs = entries
      .filter(e => e.isDirectory() && !e.name.startsWith("."))
      .map(e => ({ name: e.name, path: path.join(p, e.name) }));
    const parent = path.dirname(p) === p ? "" : path.dirname(p);
    res.json({ path: p, parent: parent, dirs: dirs });
  } catch (e) {
    res.status(400).json({ error: e.message });
  }
});

// --- Memory --------------------------------------------------------------

// Global memory, remembered across every chat session.
app.get("/api/memories/global", async function (req, res) {
  try { res.json(await memory.getAll(GLOBAL_SCOPE)); }
  catch (e) { res.status(500).json({ error: e.message }); }
});

// Memory private to one chat session.
app.get("/api/memories/session/:chatId", async function (req, res) {
  try { res.json(await memory.getAll(sessionScope(req.params.chatId))); }
  catch (e) { res.status(500).json({ error: e.message }); }
});

// Promote a session memory to global so it is remembered everywhere.
app.post("/api/memories/promote", async function (req, res) {
  try { await memory.addFact(GLOBAL_SCOPE, req.body.text); res.json({ ok: true }); }
  catch (e) { res.status(500).json({ error: e.message }); }
});

// Forget a memory. scope is "global" or "s_<chatId>".
app.delete("/api/memories/:scope/:id", async function (req, res) {
  try { await memory.remove(req.params.scope, req.params.id); res.json({ ok: true }); }
  catch (e) { res.status(500).json({ error: e.message }); }
});

// --- Human in the loop: answer a pending question ------------------------

app.post("/api/answer", function (req, res) {
  const id = req.body.requestId;
  const answer = req.body.answer;
  if (pending[id]) {
    pending[id](answer);
    delete pending[id];
    return res.json({ ok: true });
  }
  res.status(404).json({ error: "no pending question" });
});

// --- Chat turn (streamed) ------------------------------------------------

app.post("/api/chat", async function (req, res) {
  const chatId = req.body.chatId;
  const message = req.body.message;
  const memoryOn = req.body.memoryOn !== false;

  const chat = store.getChat(chatId);
  if (!chat) return res.status(404).json({ error: "chat not found" });

  if (req.body.folder) chat.folder = req.body.folder;
  const isFirstMessage = chat.messages.length === 0;
  chat.messages.push({ role: "user", content: message });
  if (isFirstMessage) chat.title = message.slice(0, 40); // temporary, refined below
  store.saveChat(chat);

  res.setHeader("Content-Type", "text/event-stream");
  res.setHeader("Cache-Control", "no-cache");
  res.setHeader("Connection", "keep-alive");

  function emit(event) {
    res.write("data: " + JSON.stringify(event) + "\n\n");
  }

  // askUser pauses the loop until the browser POSTs an answer.
  function askUser(question) {
    return new Promise(function (resolve) {
      const id = "q" + (++questionCounter);
      pending[id] = resolve;
      emit({ type: "ask", requestId: id, question: question });
    });
  }

  try {
    let memoryContext = "";
    if (memoryOn) {
      const globalMems = await memory.search(GLOBAL_SCOPE, message);
      const sessionMems = await memory.search(sessionScope(chatId), message);
      const parts = [];
      if (globalMems.length) parts.push("Global (always remember):\n" + globalMems.join("\n"));
      if (sessionMems.length) parts.push("This chat:\n" + sessionMems.join("\n"));
      memoryContext = parts.join("\n\n");
    }

    // Build the conversation for the model from stored history.
    const convo = chat.messages.map(m => ({ role: m.role, content: m.content }));

    const finalText = await agent.run({
      chatId: chatId,
      messages: convo,
      folder: chat.folder,
      emit: emit,
      askUser: askUser,
      memoryContext: memoryContext,
      mode: req.body.mode === "plan" ? "plan" : "auto"
    });

    chat.messages.push({ role: "assistant", content: finalText });

    // After the first exchange, replace the placeholder with a summary title.
    if (isFirstMessage) {
      try {
        const title = await scx.chatPlain([
          { role: "system", content: "You generate chat titles. Reply with ONLY a short " +
            "title of 3 to 6 words that summarizes the user's request. No quotes, no code, " +
            "no explanation, no trailing punctuation." },
          { role: "user", content: "User request: " + message + "\n\nTitle:" }
        ]);
        // Trim, take the first non-empty line, strip stray formatting.
        const lines = title.trim().split("\n").map(s => s.trim()).filter(Boolean);
        let clean = (lines[0] || "").replace(/^["'`]|["'`]$/g, "").replace(/[.]+$/, "").slice(0, 50);
        if (clean) chat.title = clean;
      } catch (e) {}
    }
    store.saveChat(chat);

    if (memoryOn) {
      memory.add(sessionScope(chatId), [
        { role: "user", content: message },
        { role: "assistant", content: finalText }
      ]).catch(function () {});
    }

    emit({ type: "done", title: chat.title });
  } catch (e) {
    emit({ type: "error", message: e.message });
  }
  res.end();
});

const PORT = process.env.PORT || 3000;
app.listen(PORT, function () {
  console.log("Code Genie running at http://localhost:" + PORT);
});
