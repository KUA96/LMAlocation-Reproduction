"use strict";
const at = id => document.getElementById(id);
const make = (tag, text) => { const el = document.createElement(tag); if (text != null) el.textContent = text; return el; };
let last, ready = false, busy = false, mode = "localize", service;
const categoryNames = {
  lexical: "Lexical（词汇歧义）", syntactic: "Syntactic（句法歧义）", semantic: "Semantic（语义歧义）",
  pragmatic: "Pragmatic（语用歧义）", syntax: "Grammatical（语法歧义）", language_error: "Language Error（语言错误）"
};
const detectionNames = {ambiguous: "检出歧义", unambiguous: "未检出歧义", abstained: "未能确定", failed: "检测失败"};

function values(node, entries) {
  const list = make("dl"); list.className = "result-fields";
  for (const [label, value] of entries) {
    if (value == null || value === "") continue;
    list.append(make("dt", label), make("dd", value));
  }
  node.replaceChildren(list);
}
function showSpans(node, items, empty) {
  node.replaceChildren(...(items.length ? items.map(item => {
    const li = make("li", item.text); li.append(make("code", `[${item.start}, ${item.end})`)); return li;
  }) : [make("li", empty)]));
}
function highlight(node, text, items) {
  const chars = Array.from(text);
  let end = 0;
  node.replaceChildren();
  for (const item of items) {
    if (end > item.start) continue; // Final locations are normally disjoint.
    const mark = make("mark", chars.slice(item.start, item.end).join(""));
    mark.dataset.start = item.start;
    mark.dataset.end = item.end;
    node.append(chars.slice(end, item.start).join(""), mark);
    end = item.end;
  }
  node.append(chars.slice(end).join(""));
}
function modelStatus(data) {
  if (data.status === "skipped") return "未调用定位模型";
  const jointStatus = data.validation?.joint2_status;
  if (data.mode === "frozen_archive" || data.mode === "offline_replay") {
    return jointStatus === "failed" ? "使用历史回包（历史评审未通过）" : "使用历史回包";
  }
  if (data.status === "failed" || jointStatus === "failed") return "调用失败";
  if (jointStatus === "accepted" || jointStatus === "skipped_by_rule") return "已完成";
  return data.usage?.some(entry => entry.stage === "agent" && entry.status === "received") ? "已完成" : "未调用";
}

function showReadings(node, readings) {
  const items = (readings ?? []).filter(reading => typeof reading.text === "string" && reading.text.trim());
  node.replaceChildren(...(items.length ? items.map((reading, index) => {
    const article = make("article");
    article.append(make("h5", `解释 ${index + 1}`), make("p", reading.text));
    return article;
  }) : [make("p", "暂无候选解释。")]));
}

function showClarifications(node, data) {
  const repair = data.repair ?? {};
  // Keep explicit advice from the result. Reading constraints merely restate the readings.
  const advice = [repair.agent_fix_candidates, repair.missing_context,
    data.mode === "frozen_archive" ? data.clarification_excerpt : null]
    .filter(value => typeof value === "string" && value.trim());
  if (!advice.length && typeof data.cause === "string") {
    const sentences = data.cause.match(/(?:^|(?<=[。！？]))\s*(?:需补充|应明确|建议)[^。！？]*[。！？]?/g) ?? [];
    advice.push(...sentences.map(text => text.trim()));
  }
  node.replaceChildren(...(advice.length ? [...new Set(advice)].map(text => {
    const paragraph = make("p", text);
    paragraph.className = "result-text";
    return paragraph;
  }) : [make("p", "暂无单独的澄清建议。")]));
}

function diagnosticMessage(diagnostic) {
  if (!diagnostic?.issue) return "";
  const {label, message} = diagnostic.issue;
  const fallback = diagnostic.agent_fallback ? " 已保留 Agent 的合法定位。" : "";
  const reference = diagnostic.log_available ? ` 追踪编号 ${diagnostic.trace_id}` : " 本地诊断日志写入失败。";
  return `${label}：${message}${fallback}${reference}`;
}

function show(data) {
  last = data;
  at("result").hidden = false;
  at("empty").hidden = true;
  at("copy").textContent = "复制定位";
  at("copy").hidden = !data.final.length;
  const detection = data.detection;
  values(at("detection-result"), detection ? [
    ["检测状态", detectionNames[detection.detection_status] ?? "未记录"],
    ["识别类型", (detection.ambiguity_types ?? []).map(type => categoryNames[type] ?? "未知类型").join("、") || "无"]
  ] : [["检测状态", "未执行 · 已指定类型"], ["指定类型", categoryNames[data.category] ?? "未指定"]]);
  const source = {live: "本次实时分析", frozen_archive: "未重新调用模型", offline_replay: "离线重放，未重新调用模型"};
  const shape = data.status === "skipped" ? "未进入定位" : data.final.length > 1 ? "多片段" : data.final.length === 1 ? "单连续" : "空输出";
  values(at("result-status"), [
    ["归档结果", source[data.mode] ?? "未记录"],
    ["调用模型状态", data.diagnostic?.issue
      ? `${data.diagnostic.issue.label}未完成${data.diagnostic.agent_fallback ? " · 已保留 Agent 定位" : ""}`
      : modelStatus(data)],
    ["片段结构", shape]
  ]);
  highlight(at("highlight"), data.requirement, data.final);
  showSpans(at("locations"), data.final, "没有有效最终片段");
  at("cause").textContent = data.cause || "暂无成因说明。";
  showReadings(at("readings"), data.final_interpretations);
  showClarifications(at("clarifications"), data);
  at("error").textContent = diagnosticMessage(data.diagnostic);
}

async function json(url) {
  const r = await fetch(url);
  if (!r.ok) throw new Error("无法读取本地演示数据");
  return r.json();
}
function reset() { at("error").textContent = ""; at("progress").hidden = true; }
at("examples").addEventListener("change", async () => {
  reset();
  const id = at("examples").value;
  if (!id) return;
  try {
    const selectedMode = mode;
    const data = await json("/api/examples/" + encodeURIComponent(id) + "?mode=" + selectedMode);
    if (selectedMode !== mode || at("examples").value !== id) return;
    at("requirement").value = data.requirement; at("category").value = data.category ?? "";
    show(data);
  } catch (error) { at("error").textContent = error.message; }
});
at("form").addEventListener("submit", async event => {
  event.preventDefault();
  if (mode !== "localize" || !ready || busy) return;
  busy = true; at("analyze").disabled = at("examples").disabled = true;
  for (const radio of document.querySelectorAll("[name=mode]")) radio.disabled = true;
  reset(); at("progress").hidden = false; at("result").hidden = at("copy").hidden = true;
  at("empty").hidden = false; at("empty").textContent = "等待 Pipeline 处理。";
  try {
    const data = {requirement:at("requirement").value};
    if (mode === "localize") data.category = at("category").value;
    const response = await fetch("/api/analyze", {
      method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify(data)});
    if (!response.ok) {
      const failure = response.status === 503 ? await response.json().catch(() => null) : null;
      throw new Error(failure?.detail || `分析未启动（HTTP ${response.status}）`);
    }
    const reader = response.body.getReader(), decoder = new TextDecoder();
    let pending = "", finished = false;
    for (;;) {
      const {value, done} = await reader.read();
      pending += decoder.decode(value, {stream:!done});
      const lines = pending.split("\n"); pending = lines.pop();
      for (const line of lines.filter(Boolean)) {
        const item = JSON.parse(line);
        if (item.event === "result") { show(item.data); finished = true; }
        if (item.event === "error") throw new Error(diagnosticMessage(item.diagnostic) || "本次分析失败，请检查服务后再试。");
      }
      if (done) break;
    }
    if (!finished) throw new Error("连接结束，未收到最终结果。");
  } catch (error) {
    at("empty").textContent = "本次未取得可展示结果。";
    at("error").textContent = error.message;
  } finally {
    at("progress").hidden = true;
    busy = false; at("analyze").disabled = !ready; at("examples").disabled = false;
    for (const radio of document.querySelectorAll("[name=mode]")) radio.disabled = false;
  }
});
at("copy").addEventListener("click", async () => {
  try { await navigator.clipboard.writeText(last.final.map(x => `${x.text} [${x.start}, ${x.end})`).join("\n")); at("copy").textContent = "已复制"; }
  catch { at("error").textContent = "浏览器未允许写入剪贴板，请选中文字复制。"; }
});
async function changeMode() {
  mode = document.querySelector("[name=mode]:checked").value;
  const selectedMode = mode;
  reset(); last = undefined;
  at("result").hidden = at("copy").hidden = true;
  at("empty").hidden = false;
  at("empty").textContent = "选择一条归档示例，即可查看真实历史结果。";
  const endToEnd = mode === "end_to_end";
  at("category-group").hidden = endToEnd;
  at("category").required = !endToEnd;
  at("category").disabled = endToEnd;
  ready = !endToEnd && Boolean(service?.live_ready);
  at("analyze").disabled = !ready;
  at("availability").textContent = ready && service?.localize_mode === "offline_replay" ? "当前为验收用离线重放，只接收已绑定的样本。" : ready ? "实时模式已启用。" :
    endToEnd ? "端到端仅提供归档示例。" : "实时请求未启用。归档示例可直接查看。";
  at("examples").replaceChildren(make("option","选择一条示例"));
  at("examples").options[0].value = "";
  const samples = await json("/api/examples?mode=" + selectedMode);
  if (mode !== selectedMode) return;
  for (const sample of samples) {
    const opt = make("option", (sample.category ?? "未定位") + " · " + sample.sample_id);
    opt.value = sample.sample_id; at("examples").append(opt);
  }
}
for (const radio of document.querySelectorAll("[name=mode]")) radio.addEventListener("change", () =>
  changeMode().catch(error => { at("error").textContent = error.message; }));
json("/api/status").then(status => {
  service = status;
  at("requirement").maxLength = status.limit;
  return changeMode();
}).catch(error => { at("error").textContent = error.message; });
