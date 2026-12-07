const assert = require("node:assert/strict");
const fs = require("node:fs");
const vm = require("node:vm");

class Element {
  constructor(tag) { this.tag = tag; this.style = {}; this.children = []; this.events = {}; this.value = ""; }
  append(...items) { this.children.push(...items); }
  appendChild(item) { this.append(item); }
  setAttribute() {}
  addEventListener(name, fn) { this.events[name] = fn; }
}

async function main() {
  let extension;
  const saved = new Map();
  const timers = [];
  const context = {
    app: { registerExtension(value) { extension = value; } },
    document: { createElement: tag => new Element(tag) },
    console,
    setTimeout: fn => timers.push(fn),
    fetch: async (url, options) => {
      if (url.endsWith("presets")) return { json: async () => ({ presets: {} }) };
      const body = JSON.parse(options.body);
      if ("api_key" in body) saved.set(body.api_url, body.api_key);
      return { ok: true, json: async () => ({ ok: true, saved: saved.has(body.api_url), variable: "TEST_KEY" }) };
    },
  };
  const source = fs.readFileSync(require("node:path").join(__dirname, "../js/prompt_enhancer.js"), "utf8");
  vm.runInNewContext(source.replace(/^import .*;\r?\n/, ""), context);
  class Node {
    constructor() {
      this.widgets = [
        { name: "backend", value: "OpenRouter" },
        { name: "api_url", value: "https://openrouter.ai/api/v1" },
        ...["api_key", "openrouter_key", "nanogpt_key"].map(name => ({ name, value: "", inputEl: new Element("input") })),
      ];
      this.size = [460, 540];
      this.onNodeCreated();
    }
    setDirtyCanvas() {}
    addDOMWidget(name, type, panel, options) { this.panel = panel; this.panelOptions = options; return {}; }
  }
  await extension.beforeRegisterNodeDef(Node, { name: "PromptEnhancer" });
  const node = new Node();
  const legacy = node.widgets.find(w => w.name === "openrouter_key");
  legacy.value = "old-workflow-secret";
  node.onConfigure({});
  await new Promise(resolve => setImmediate(resolve));
  assert.equal(saved.get("https://openrouter.ai/api/v1"), "old-workflow-secret");
  for (const widget of node.widgets.filter(w => w.name.endsWith("key"))) {
    assert.equal(widget.value, "");
    assert.equal(widget.serializeValue(), "");
  }
  const row = node.panel.children[0];
  const [input, save] = row.children;
  assert.equal(input.type, "password");
  input.value = "new-local-secret";
  await save.events.click();
  assert.equal(input.value, "");
  assert.equal(saved.get("https://openrouter.ai/api/v1"), "new-local-secret");
  assert.equal(node.panelOptions.serialize, false);
  assert.ok(!JSON.stringify(node.widgets).includes("secret"));
  const fresh = new Node();
  for (const timer of timers) await timer();
  assert.match(fresh.panel.children[1].textContent, /Saved key available/);
  console.log("PASS: local save, legacy migration, new node reuse, and secret-free widget serialization");
}
main().catch(error => { console.error(error); process.exitCode = 1; });
