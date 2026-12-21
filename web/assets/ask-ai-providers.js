// Plain scripts also run when the book is opened directly from disk.
const askProviderGroups = {
  "网页 · 携带提问": {
    chatgpt: { name: "ChatGPT", url: "https://chatgpt.com/", param: "q" },
    claude: { name: "Claude", url: "https://claude.ai/new", param: "q" },
    perplexity: { name: "Perplexity", url: "https://www.perplexity.ai/search", param: "q" },
    grok: { name: "Grok", url: "https://grok.com/", param: "q" },
    kimi: {
      name: "Kimi", url: "https://www.kimi.com/", param: "prefill_prompt",
      directUrl: "https://www.kimi.com/_prefill_chat?send_immediately=false",
      notice: "Kimi 会预填提问，确认后再发送。",
    },
    deepseek: {
      name: "DeepSeek", url: "https://chat.deepseek.com/", param: "q",
      notice: "请先登录 DeepSeek。若登录后未带入提问，可返回这里复制。",
    },
    qwen: {
      name: "千问（Qwen）", url: "https://www.qianwen.com/chat/", param: "q", autoSend: true,
    },
    wenxin: {
      name: "百度文心助手", url: "https://wenxin.baidu.com/", param: "word", autoSend: true,
      directUrl: "https://wenxin.baidu.com/search",
    },
    glmGlobal: {
      name: "Z.ai（GLM 国际版）", url: "https://zchat.z.ai/", param: "q",
      notice: "Z.ai 需要登录，已登录时可能直接发送提问。",
    },
  },
  "网页 · 复制后粘贴": {
    glm: { name: "智谱清言（GLM）", url: "https://chatglm.cn/" },
    doubao: { name: "豆包", url: "https://www.doubao.com/chat/" },
    yuanbao: { name: "腾讯元宝", url: "https://yuanbao.tencent.com/" },
    qwenGlobal: { name: "Qwen 国际版", url: "https://chat.qwen.ai/" },
    gemini: { name: "Gemini", url: "https://gemini.google.com/app" },
  },
  "唤起桌面应用或终端": {
    desktop: { name: "Claude Desktop", url: "claude://claude.ai/new", param: "q" },
    code: { name: "Claude Code 桌面版", url: "claude://code/new", param: "q" },
    cli: { name: "Claude Code CLI", url: "claude-cli://open", param: "q" },
    cowork: { name: "Claude Cowork", url: "claude://cowork/new", param: "q" },
  },
  "仅复制提问": {
    chatgptDesktop: { name: "ChatGPT 桌面版" },
    workbuddy: { name: "WorkBuddy" },
    harness: { name: "DeepSeek Harness" },
    local: { name: "其他本地应用" },
  },
};
const askProviders = Object.assign({}, ...Object.values(askProviderGroups));

// Accept a website or a single query value placeholder. Never interpolate into the host.
function customProvider(value) {
  try {
    const url = new URL(value);
    if (url.protocol !== "https:" || url.username || url.password) return null;
    let param;
    if (value.includes("{prompt}")) {
      const entry = [...url.searchParams].find(([, item]) => item === "{prompt}");
      if (!entry?.[0] || value.split("{prompt}").length !== 2) return null;
      param = entry[0];
      url.searchParams.delete(param);
    }
    return { name: url.host, url: url.href, param };
  } catch {
    return null;
  }
}

function askDestination(id, prompt, custom) {
  const provider = id === "custom" ? customProvider(custom) : askProviders[id];
  if (!provider) return null;
  const { name, url, param } = provider;
  if (!url) return { name, copy: true };
  const app = !url.startsWith("https:");
  if (param) {
    // Keep the normal chat page as the fallback for long questions.
    const link = new URL(provider.directUrl || url);
    link.searchParams.set(param, prompt);
    // Some protocol handlers treat a literal "+" as part of the prompt.
    link.search = link.searchParams.toString().replaceAll("+", "%20");
    const href = link.href;
    // Fall back with the entire prompt, including long code blocks and questions.
    if (href.length <= 6000 && !(id === "cli" && prompt.length > 5000)) {
      return { name, href, app, copy: false, autoSend: provider.autoSend, notice: provider.notice };
    }
  }
  return { name, href: url, app, copy: true, tooLong: Boolean(param) };
}
