"use strict";

const form = document.querySelector("#chat-form");
const prompt = document.querySelector("#prompt");
const send = document.querySelector("#send");
const clear = document.querySelector("#clear");
const conversation = document.querySelector("#conversation");
const empty = document.querySelector("#empty");
const notice = document.querySelector("#notice");
const health = document.querySelector("#health");
let history = [];
let busy = false;
let maxContext = "当前模型的";

function message(role, content) {
  empty.hidden = true;
  const article = document.createElement("article");
  article.className = `message ${role}`;
  const label = document.createElement("strong");
  label.textContent = role === "user" ? "你" : "Qwen3-0.6B";
  const text = document.createElement("p");
  text.textContent = content;
  article.append(label, text);
  conversation.append(article);
  conversation.scrollTop = conversation.scrollHeight;
  return { article, text };
}

async function checkHealth() {
  try {
    const response = await fetch("/ready", { signal: AbortSignal.timeout(7000) });
    const data = await response.json();
    if (!response.ok || data.status !== "ready") throw new Error("not ready");
    maxContext = data.max_context_length;
    document.querySelector("#context").textContent = `短上下文试验：${maxContext} tokens`;
    health.textContent = data.busy ? "● 模型服务在线 · 处理中" : "● 模型服务已就绪";
    health.className = "online";
  } catch {
    health.textContent = "● 模型服务未连接 · 请检查启动终端";
    health.className = "offline";
  }
}

form.addEventListener("submit", async (event) => {
  event.preventDefault();
  const content = prompt.value.trim();
  if (!content || busy) return;
  busy = true;
  send.disabled = clear.disabled = prompt.disabled = true;
  send.textContent = "生成中…";
  notice.textContent = "模型正在生成完整回复，首次请求可能较慢。";
  message("user", content);
  const pending = message("assistant", "正在思考…");
  const messages = [...history.slice(-12), { role: "user", content }];
  prompt.value = "";
  const started = performance.now();
  try {
    const response = await fetch("/v1/chat/completions", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ model: "qwen3-0.6b", messages, stream: false, max_tokens: 96, reasoning_effort: "none" }),
      signal: AbortSignal.timeout(310000),
    });
    const data = await response.json();
    if (!response.ok) throw new Error(data.error?.message || `请求失败（${response.status}）`);
    const choice = data.choices?.[0];
    const reply = choice?.message?.content;
    if (typeof reply !== "string" || !reply.trim()) throw new Error("模型没有返回正文，请换一个简短问题重试。");
    pending.text.textContent = reply;
    history.push({ role: "user", content }, { role: "assistant", content: reply });
    const seconds = ((performance.now() - started) / 1000).toFixed(1);
    notice.textContent = `用时 ${seconds} 秒${choice.finish_reason === "length" ? " · 已达到本次生成上限" : ""}`;
  } catch (error) {
    pending.article.classList.add("failed");
    pending.text.textContent = error.name === "TimeoutError" ? "等待模型超时，请检查模型服务。" : error.message;
    notice.textContent = /context|上下文|token.*limit/i.test(error.message)
      ? `已超过模型的 ${maxContext} tokens 上下文，请清空对话或缩短问题后再发送。`
      : "这次失败的消息未加入后续上下文；输入内容已恢复，可以重试。";
    prompt.value = content;
  } finally {
    busy = false;
    send.disabled = clear.disabled = prompt.disabled = false;
    send.textContent = "发送";
    conversation.scrollTop = conversation.scrollHeight;
    prompt.focus();
    checkHealth();
  }
});

prompt.addEventListener("keydown", (event) => {
  if (event.key === "Enter" && !event.shiftKey && !event.isComposing) {
    event.preventDefault();
    form.requestSubmit();
  }
});

clear.addEventListener("click", () => {
  if (busy) return;
  history = [];
  conversation.querySelectorAll(".message").forEach((item) => item.remove());
  empty.hidden = false;
  prompt.value = "";
  notice.textContent = "对话已清空。";
  prompt.focus();
});

checkHealth();
setInterval(checkHealth, 15000);
