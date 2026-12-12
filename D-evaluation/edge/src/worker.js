"use strict";

// Only the isolated content script at this exact top-level project may request a review.
const REVIEW_ID = chrome.runtime.id;
const PROJECT_URL = "https://cn.overleaf.com/project/__PROJECT_ID__";
const SERVICE_URL = "http://127.0.0.1:18743/";

function demoUrl(url) {
  return url === PROJECT_URL || url === PROJECT_URL + "#";
}
function fromDemo(sender) {
  return sender.id === REVIEW_ID &&
    sender.frameId === 0 && Number.isInteger(sender.tab?.id) &&
    demoUrl(sender.url) &&
    (!sender.origin || sender.origin === "https://cn.overleaf.com") &&
    (!sender.tab.url || demoUrl(sender.tab.url));
}

function failure(status) {
  return {phase: "error", status, elapsed: 0, run: ""};
}

async function queryReview(action) {
  const response = await fetch(SERVICE_URL, {
    method: "POST", mode: "cors", credentials: "omit", redirect: "error",
    cache: "no-store",
    headers: {"Content-Type": "application/json"},
    body: JSON.stringify({action}),
    signal: AbortSignal.timeout(7000)
  });
  if (!response.ok) return failure("本地审校服务拒绝了请求。");
  const data = await response.json();
  if (!data || !["idle", "running", "done", "error"].includes(data.phase) ||
      typeof data.run !== "string" || typeof data.status !== "string" ||
      !Number.isFinite(data.elapsed) || data.elapsed < 0) {
    return failure("本地审校状态无法读取。");
  }
  const {phase, status, elapsed, run} = data;
  if (data.profile && data.profile !== "short") return failure("请连接短稿审校服务。");
  const result = {phase, status, elapsed, run};
  if (phase === "done") {
    if (!Array.isArray(data.plan?.issues) || !data.plan.files ||
        typeof data.plan.files !== "object" || Array.isArray(data.plan.files)) {
      return failure("本地审校结果不完整。");
    }
    result.plan = {issues: data.plan.issues, files: data.plan.files};
  }
  return result;
}

chrome.runtime.onMessage.addListener((message, sender, respond) => {
  if (!fromDemo(sender)) return false;
  if (!message || typeof message !== "object" || Array.isArray(message) ||
      Object.keys(message).length !== 1 || !Object.hasOwn(message, "action") ||
      (message.action !== "start" && message.action !== "status")) {
    respond(failure("仅支持启动审校或查看进度。"));
    return false;
  }
  queryReview(message.action).then(
    respond,
    () => respond(failure("无法连接本地审校服务，请检查服务后重新查看进度。"))
  );
  return true;
});
