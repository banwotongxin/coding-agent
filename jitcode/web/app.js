'use strict';

(() => {
  const STATUS_LABELS = {
    idle: '待命',
    queued: '排队中',
    running: '运行中',
    completed: '已验证',
    unverified: '未验证',
    blocked: '受阻',
    cancelled: '已取消',
  };

  const PLAN_MARKS = {
    pending: '[ ]',
    in_progress: '[>]',
    done: '[x]',
    skipped: '[-]',
  };

  const state = {
    token: localStorage.getItem('jitcode.token') || '',
    sessionId: null,
    activeRunId: null,
    lastRunId: null,
    lastFinishedRunId: null,
    running: false,
    hasDiff: false,
    filterStatus: '',
    searchQuery: '',
    selectedFeedbackKind: 'accept',
    sseController: null,
    currentAssistantEl: null,
    currentAssistantText: '',
    subagents: new Map(),
    renderedPromptIds: new Set(),
    toastTimer: null,
  };

  const $ = (id) => document.getElementById(id);

  function showToast(msg) {
    const el = $('toast');
    el.textContent = msg;
    el.hidden = false;
    clearTimeout(state.toastTimer);
    state.toastTimer = setTimeout(() => { el.hidden = true; }, 3200);
  }

  function authHeaders(extra = {}) {
    const headers = { ...extra };
    if (state.token) {
      headers.Authorization = state.token.startsWith('Bearer ') ? state.token : `Bearer ${state.token}`;
    }
    return headers;
  }

  async function api(path, options = {}) {
    const headers = authHeaders(options.headers || {});
    if (options.body && !headers['Content-Type']) {
      headers['Content-Type'] = 'application/json';
    }
    const resp = await fetch(path, { ...options, headers });
    const text = await resp.text();
    let data = null;
    try { data = text ? JSON.parse(text) : null; } catch { data = text; }
    if (!resp.ok) {
      const msg = (data && data.error) || (data && data.detail) || `请求失败（HTTP ${resp.status}）`;
      throw new Error(msg);
    }
    return data;
  }

  function setStatus(status) {
    const badge = $('status-badge');
    badge.dataset.status = status || 'idle';
    badge.textContent = STATUS_LABELS[status] || status || '待命';
    state.running = status === 'running' || status === 'queued';
    $('cancel-btn').hidden = !state.running;
    $('send-btn').disabled = state.running;
    $('revert-btn').disabled = !state.sessionId || state.running || !state.hasDiff;
    $('refresh-diff-btn').disabled = !state.sessionId;
    $('fb-submit').disabled = !state.lastRunId;
  }

  function clearStreamIfEmpty() {
    const empty = $('empty-state');
    if (empty) empty.remove();
  }

  function scrollStream() {
    const s = $('stream');
    s.scrollTop = s.scrollHeight;
  }

  function appendUserMessage(text) {
    clearStreamIfEmpty();
    const wrap = document.createElement('div');
    wrap.className = 'msg msg-user';
    const bubble = document.createElement('div');
    bubble.className = 'msg-bubble';
    bubble.textContent = text;
    wrap.appendChild(bubble);
    $('stream').appendChild(wrap);
    scrollStream();
  }

  function ensureAssistantBubble() {
    if (!state.currentAssistantEl) {
      clearStreamIfEmpty();
      const wrap = document.createElement('div');
      wrap.className = 'msg msg-assistant';
      const label = document.createElement('div');
      label.className = 'msg-label';
      label.textContent = 'JitCode';
      const bubble = document.createElement('div');
      bubble.className = 'msg-bubble';
      wrap.append(label, bubble);
      $('stream').appendChild(wrap);
      state.currentAssistantEl = bubble;
      state.currentAssistantText = '';
    }
    return state.currentAssistantEl;
  }

  function appendNotice(text) {
    clearStreamIfEmpty();
    const row = document.createElement('div');
    row.className = 'notice-row';
    row.textContent = text;
    $('stream').appendChild(row);
    scrollStream();
  }

  function appendTool(name, detail = '', ok = null) {
    clearStreamIfEmpty();
    state.currentAssistantEl = null;
    const det = document.createElement('details');
    det.className = 'tool-row';
    if (ok === true) det.dataset.ok = 'true';
    if (ok === false) det.dataset.ok = 'false';

    const sum = document.createElement('summary');
    const nm = document.createElement('span');
    nm.className = 'tool-name';
    nm.textContent = name;
    const st = document.createElement('span');
    st.className = 'tool-state';
    st.textContent = ok === null ? '执行中…' : (ok ? '完成' : '失败');
    sum.append(nm, st);
    det.appendChild(sum);

    if (detail) {
      const pre = document.createElement('pre');
      pre.className = 'tool-body';
      pre.textContent = detail;
      det.appendChild(pre);
    }
    $('stream').appendChild(det);
    scrollStream();
    return det;
  }

  function updateLastTool(name, ok, output) {
    const rows = Array.from(document.querySelectorAll('.tool-row')).reverse();
    const match = rows.find((el) => el.querySelector('.tool-name')?.textContent === name && !el.dataset.ok);
    if (!match) {
      appendTool(name, output, ok);
      return;
    }
    match.dataset.ok = ok ? 'true' : 'false';
    const st = match.querySelector('.tool-state');
    if (st) st.textContent = ok ? '完成' : '失败';
    if (output) {
      let body = match.querySelector('.tool-body');
      if (!body) {
        body = document.createElement('pre');
        body.className = 'tool-body';
        match.appendChild(body);
      }
      body.textContent = output;
    }
    scrollStream();
  }

  function appendVerdict(status, text) {
    clearStreamIfEmpty();
    state.currentAssistantEl = null;
    const row = document.createElement('div');
    row.className = 'verdict-row';
    row.dataset.status = status || 'idle';
    row.textContent = `${STATUS_LABELS[status] || status}${text ? ' — ' + text : ''}`;
    $('stream').appendChild(row);
    scrollStream();
  }

  function renderPlan(items) {
    const panel = $('panel-plan');
    panel.innerHTML = '';
    if (!Array.isArray(items) || !items.length) {
      const empty = document.createElement('div');
      empty.className = 'panel-empty';
      empty.textContent = '任务创建计划后将在这里显示实时进度。';
      panel.appendChild(empty);
      return;
    }
    for (const item of items) {
      const row = document.createElement('div');
      row.className = 'plan-item';
      row.dataset.status = item.status || 'pending';
      const mark = document.createElement('span');
      mark.className = 'plan-mark';
      mark.textContent = PLAN_MARKS[item.status] || '[ ]';
      const title = document.createElement('span');
      title.textContent = item.title || '';
      row.append(mark, title);
      panel.appendChild(row);
    }
  }

  function renderDiff(diffText) {
    state.hasDiff = Boolean(diffText && diffText.trim());
    $('revert-btn').disabled = !state.sessionId || state.running || !state.hasDiff;
    const panel = $('panel-diff');
    panel.innerHTML = '';
    if (!state.hasDiff) {
      const empty = document.createElement('div');
      empty.className = 'panel-empty';
      empty.textContent = '暂无文件变更。';
      panel.appendChild(empty);
      return;
    }
    const pre = document.createElement('pre');
    pre.className = 'diff-view';
    for (const line of diffText.split('\n')) {
      const span = document.createElement('span');
      span.className = 'diff-line';
      if (line.startsWith('+++ ') || line.startsWith('--- ')) span.classList.add('diff-file');
      else if (line.startsWith('@@')) span.classList.add('diff-hunk');
      else if (line.startsWith('+')) span.classList.add('diff-add');
      else if (line.startsWith('-')) span.classList.add('diff-del');
      span.textContent = line;
      pre.appendChild(span);
    }
    panel.appendChild(pre);
  }

  function resetFeedbackForm() {
    state.selectedFeedbackKind = 'accept';
    document.querySelectorAll('.fb-btn').forEach((b) => {
      b.classList.toggle('selected', b.dataset.kind === 'accept');
    });
    const score = $('fb-score');
    const comment = $('fb-comment');
    const status = $('fb-status');
    if (score) score.value = '';
    if (comment) comment.value = '';
    if (status) status.textContent = '';
  }

  function renderApprovalCard(params) {
    if (params.id && state.renderedPromptIds.has(params.id)) return;
    if (params.id) state.renderedPromptIds.add(params.id);
    clearStreamIfEmpty();
    const card = document.createElement('div');
    card.className = 'prompt-card approval';
    if (params.id) card.dataset.promptId = params.id;
    const head = document.createElement('div');
    head.className = 'prompt-head';
    head.textContent = '需要你的审批才能继续执行';
    const detail = document.createElement('pre');
    detail.className = 'prompt-detail';
    detail.textContent = params.description || (params.payload && params.payload.description) || '';
    const actions = document.createElement('div');
    actions.className = 'prompt-actions';

    const allowBtn = document.createElement('button');
    allowBtn.className = 'primary-btn';
    allowBtn.type = 'button';
    allowBtn.textContent = '批准执行';

    const denyBtn = document.createElement('button');
    denyBtn.className = 'ghost-btn danger-text';
    denyBtn.type = 'button';
    denyBtn.textContent = '拒绝';

    async function respond(allow) {
      allowBtn.disabled = true;
      denyBtn.disabled = true;
      try {
        await api(`/v1/prompts/${encodeURIComponent(params.id)}/respond`, {
          method: 'POST',
          body: JSON.stringify({ allow }),
        });
        head.textContent = allow ? '已批准执行' : '已拒绝该操作';
      } catch (err) {
        showToast(err.message);
        allowBtn.disabled = false;
        denyBtn.disabled = false;
      }
    }

    allowBtn.addEventListener('click', () => respond(true));
    denyBtn.addEventListener('click', () => respond(false));
    actions.append(allowBtn, denyBtn);
    card.append(head, detail, actions);
    $('stream').appendChild(card);
    scrollStream();
  }

  function renderClarificationCard(params) {
    if (params.id && state.renderedPromptIds.has(params.id)) return;
    if (params.id) state.renderedPromptIds.add(params.id);
    clearStreamIfEmpty();
    const card = document.createElement('div');
    card.className = 'prompt-card';
    if (params.id) card.dataset.promptId = params.id;
    const head = document.createElement('div');
    head.className = 'prompt-head';
    head.textContent = '需要你补充确认需求意图';

    const questions = Array.isArray(params.questions)
      ? params.questions
      : (params.payload && Array.isArray(params.payload.questions) ? params.payload.questions : []);

    const input = document.createElement('input');
    input.className = 'prompt-input';
    input.placeholder = '输入你的确认或补充说明';
    const sendBtn = document.createElement('button');
    sendBtn.className = 'primary-btn';
    sendBtn.type = 'button';
    sendBtn.textContent = '发送回复';

    const optionButtons = [];
    async function submitAnswer(answerText) {
      sendBtn.disabled = true;
      optionButtons.forEach((b) => { b.disabled = true; });
      try {
        await api(`/v1/prompts/${encodeURIComponent(params.id)}/respond`, {
          method: 'POST',
          body: JSON.stringify({ answer: answerText }),
        });
        head.textContent = `已回复确认信息：${answerText || '（空）'}`;
        input.disabled = true;
      } catch (err) {
        showToast(err.message);
        sendBtn.disabled = false;
        optionButtons.forEach((b) => { b.disabled = false; });
      }
    }

    card.appendChild(head);
    if (questions.length && questions.every((q) => q && typeof q.question === 'string')) {
      for (const q of questions) {
        const qEl = document.createElement('div');
        qEl.className = 'prompt-question';
        qEl.textContent = q.question;
        card.appendChild(qEl);
        if (Array.isArray(q.options) && q.options.length) {
          const optsRow = document.createElement('div');
          optsRow.className = 'prompt-options';
          for (const opt of q.options) {
            const btn = document.createElement('button');
            btn.className = 'ghost-btn';
            btn.type = 'button';
            btn.textContent = String(opt);
            btn.addEventListener('click', () => {
              input.value = String(opt);
              submitAnswer(String(opt));
            });
            optionButtons.push(btn);
            optsRow.appendChild(btn);
          }
          card.appendChild(optsRow);
        }
      }
    } else {
      const detail = document.createElement('pre');
      detail.className = 'prompt-detail';
      detail.textContent = JSON.stringify(questions, null, 2);
      card.appendChild(detail);
    }

    sendBtn.addEventListener('click', () => submitAnswer(input.value.trim()));
    card.append(input, sendBtn);
    $('stream').appendChild(card);
    scrollStream();
  }

  function handleStreamEvent(eventName, params) {
    switch (eventName) {
      case 'session.started':
        state.sessionId = params.session_id || state.sessionId;
        loadSessions().catch(() => {});
        break;
      case 'message.delta': {
        const bubble = ensureAssistantBubble();
        state.currentAssistantText += params.text || '';
        bubble.textContent = state.currentAssistantText;
        scrollStream();
        break;
      }
      case 'tool.started':
        appendTool(params.name || 'tool');
        break;
      case 'tool.completed':
        updateLastTool(params.name || 'tool', !!params.ok, params.output || '');
        break;
      case 'plan.updated':
        renderPlan(params.items || []);
        break;
      case 'agent.notice':
        appendNotice(params.text || '');
        break;
      case 'approval.required':
        renderApprovalCard(params);
        break;
      case 'clarification.required':
        renderClarificationCard(params);
        break;
      case 'subagent.started': {
        const el = appendTool(`子智能体(${params.role || 'explore'}): ${params.subagent_id || ''}`, params.task || '');
        state.subagents.set(params.subagent_id, el);
        break;
      }
      case 'subagent.tool': {
        const el = state.subagents.get(params.subagent_id);
        if (el) {
          let body = el.querySelector('.tool-body');
          if (!body) {
            body = document.createElement('pre');
            body.className = 'tool-body';
            el.appendChild(body);
          }
          body.textContent += `\n· ${params.name} (${params.ok ? '成功' : '失败'})`;
        }
        break;
      }
      case 'subagent.completed': {
        const el = state.subagents.get(params.subagent_id);
        if (el) {
          el.dataset.ok = params.ok ? 'true' : 'false';
          const st = el.querySelector('.tool-state');
          if (st) st.textContent = params.ok ? '完成' : '未完成';
        }
        break;
      }
      case 'task.finished':
        state.activeRunId = null;
        state.lastFinishedRunId = params.run_id || state.lastRunId;
        setStatus(params.status || (params.verified ? 'completed' : 'unverified'));
        appendVerdict(params.status, params.verdict || params.reason || '');
        refreshSideData();
        break;
      case 'task.failed':
        state.activeRunId = null;
        state.lastFinishedRunId = params.run_id || state.lastRunId;
        setStatus(params.status || 'blocked');
        appendVerdict(params.status || 'blocked', params.text || '任务执行失败');
        refreshSideData();
        break;
      case 'task.completed': {
        const alreadyFinished = state.lastFinishedRunId && (!params.run_id || state.lastFinishedRunId === params.run_id);
        state.activeRunId = null;
        setStatus(params.status || 'completed');
        if (!state.currentAssistantText && params.text) {
          ensureAssistantBubble().textContent = params.text;
        }
        if (!alreadyFinished) {
          refreshSideData();
        }
        break;
      }
    }
  }

  async function subscribeSSE(runId) {
    if (state.sseController) state.sseController.abort();
    const controller = new AbortController();
    state.sseController = controller;
    let lastId = '0';

    while (!controller.signal.aborted && state.activeRunId === runId) {
      try {
        const resp = await fetch(`/v1/tasks/${encodeURIComponent(runId)}/events`, {
          headers: authHeaders({ 'Last-Event-ID': lastId }),
          signal: controller.signal,
        });
        if (!resp.ok || !resp.body) break;
        const reader = resp.body.getReader();
        const decoder = new TextDecoder();
        let buffer = '';
        while (true) {
          const { value, done } = await reader.read();
          if (done) break;
          buffer += decoder.decode(value, { stream: true });
          const frames = buffer.split('\n\n');
          buffer = frames.pop() || '';
          for (const frame of frames) {
            let evName = 'message';
            let dataRaw = '';
            for (const line of frame.split('\n')) {
              if (line.startsWith('id:')) lastId = line.slice(3).trim();
              else if (line.startsWith('event:')) evName = line.slice(6).trim();
              else if (line.startsWith('data:')) dataRaw += line.slice(5).trim();
            }
            if (!dataRaw) continue;
            try {
              const parsed = JSON.parse(dataRaw);
              handleStreamEvent(parsed.event || evName, parsed.params || {});
            } catch { /* ignore malformed frame */ }
          }
        }
        break;
      } catch (err) {
        if (controller.signal.aborted) break;
        await new Promise((r) => setTimeout(r, 800));
      }
    }
  }

  async function loadSessions() {
    const qs = new URLSearchParams({ limit: '50' });
    if (state.filterStatus) qs.set('status', state.filterStatus);
    if (state.searchQuery) qs.set('q', state.searchQuery);
    const items = await api(`/v1/sessions?${qs.toString()}`);
    const list = $('session-list');
    list.innerHTML = '';
    if (!items.length) {
      const p = document.createElement('div');
      p.className = 'panel-empty';
      p.style.padding = '8px 6px';
      p.textContent = '没有匹配的会话';
      list.appendChild(p);
      return;
    }
    for (const item of items) {
      const row = document.createElement('div');
      row.className = 'session-item' + (item.session_id === state.sessionId ? ' active' : '');

      const mainBtn = document.createElement('button');
      mainBtn.className = 'session-main';
      mainBtn.type = 'button';

      const dot = document.createElement('span');
      dot.className = 'dot';
      dot.dataset.status = item.status || '';

      const body = document.createElement('div');
      body.className = 'session-item-body';
      const title = document.createElement('div');
      title.className = 'session-item-title';
      title.textContent = item.title || item.session_id.slice(0, 12);
      const meta = document.createElement('div');
      meta.className = 'session-item-meta';
      meta.textContent = `${STATUS_LABELS[item.status] || item.status || '未知'} · ${item.changed_files || 0} 文件`;
      body.append(title, meta);
      mainBtn.append(dot, body);
      mainBtn.addEventListener('click', () => openSession(item));

      const del = document.createElement('button');
      del.className = 'session-del';
      del.type = 'button';
      del.title = '删除会话';
      del.setAttribute('aria-label', '删除会话');
      del.textContent = '×';
      del.addEventListener('click', async () => {
        if (!confirm(`确定删除会话「${title.textContent}」？`)) return;
        try {
          await api(`/v1/sessions/${encodeURIComponent(item.session_id)}`, { method: 'DELETE' });
          if (state.sessionId === item.session_id) resetToNewSession();
          loadSessions();
        } catch (err) {
          showToast(err.message);
        }
      });

      row.append(mainBtn, del);
      list.appendChild(row);
    }
  }

  function isSystemDialogNotice(text) {
    return (
      text === '用户请求撤销，重新检查文件状态。' ||
      text.startsWith('任务已取消：') ||
      text.startsWith('上次未完成，重新检查工作区：')
    );
  }

  async function renderPendingPrompts(runId) {
    if (!runId) return;
    try {
      const pending = await api(`/v1/prompts/pending?run_id=${encodeURIComponent(runId)}`);
      for (const p of pending) {
        if (p.kind === 'approval') renderApprovalCard(p);
        else if (p.kind === 'clarification') renderClarificationCard(p);
      }
    } catch { /* ignore */ }
  }

  async function openSession(item) {
    if (state.sseController) state.sseController.abort();
    state.sessionId = item.session_id;
    state.activeRunId = null;
    state.currentAssistantEl = null;
    state.currentAssistantText = '';
    state.subagents.clear();
    state.renderedPromptIds.clear();
    resetFeedbackForm();
    $('session-title').textContent = item.title || item.session_id.slice(0, 12);
    setStatus(item.status || 'idle');
    $('sidebar').classList.remove('open');

    const stream = $('stream');
    stream.innerHTML = '';
    try {
      const data = await api(`/v1/sessions/${encodeURIComponent(item.session_id)}`);
      const dialog = Array.isArray(data.dialog) ? data.dialog : [];
      let turnIndex = 0;
      dialog.forEach((raw) => {
        const entry = String(raw);
        if (isSystemDialogNotice(entry)) {
          appendNotice(entry);
          return;
        }
        if (turnIndex % 2 === 0) {
          appendUserMessage(entry);
        } else {
          ensureAssistantBubble().textContent = entry;
          state.currentAssistantEl = null;
        }
        turnIndex += 1;
      });
      renderPlan(data.plan || []);
      await loadDiff();
      const runs = await loadRuns();
      state.lastRunId = runs[0]?.run_id || null;
      $('fb-submit').disabled = !state.lastRunId;
      const runningRun = runs.find((r) => r.status === 'running' || r.status === 'queued');
      if (runningRun) {
        state.activeRunId = runningRun.run_id;
        setStatus(runningRun.status);
        subscribeSSE(runningRun.run_id);
        await renderPendingPrompts(runningRun.run_id);
      }
      loadSessions();
    } catch (err) {
      showToast(err.message);
    }
  }

  async function loadDiff() {
    if (!state.sessionId) {
      renderDiff('');
      return;
    }
    try {
      const data = await api(`/v1/sessions/${encodeURIComponent(state.sessionId)}/diff`);
      renderDiff(data.diff || '');
    } catch (err) {
      showToast(err.message);
    }
  }

  async function loadRuns() {
    const qs = new URLSearchParams({ limit: '30' });
    if (state.sessionId) qs.set('session_id', state.sessionId);
    const runs = await api(`/v1/runs?${qs.toString()}`);
    const panel = $('panel-runs');
    panel.innerHTML = '';
    if (!runs.length) {
      const empty = document.createElement('div');
      empty.className = 'panel-empty';
      empty.textContent = '暂无运行记录。';
      panel.appendChild(empty);
      return runs;
    }
    for (const r of runs) {
      const card = document.createElement('div');
      card.className = 'run-card';
      const top = document.createElement('div');
      top.className = 'run-card-top';
      const id = document.createElement('strong');
      id.style.fontFamily = 'var(--font-mono)';
      id.style.fontSize = '12px';
      id.textContent = r.run_id.slice(0, 10);
      const badge = document.createElement('span');
      badge.className = 'status-badge';
      badge.dataset.status = r.status;
      badge.textContent = STATUS_LABELS[r.status] || r.status;
      top.append(id, badge);

      const meta = document.createElement('div');
      meta.className = 'run-meta';
      const totalTok = (r.input_tokens || 0) + (r.output_tokens || 0);
      meta.textContent = `${r.steps || 0} 步 · ${totalTok} tok · $${Number(r.estimated_cost || 0).toFixed(4)} · ${r.policy_version || '-'}`;
      card.append(top, meta);
      if (r.error_summary) {
        const err = document.createElement('div');
        err.className = 'run-err';
        err.textContent = `${r.error_type ? '[' + r.error_type + '] ' : ''}${r.error_summary}`;
        card.appendChild(err);
      }
      panel.appendChild(card);
    }
    return runs;
  }

  async function refreshStatusAndConfig() {
    try {
      const health = await api('/v1/health');
      $('health-label').textContent = health.ok ? '服务在线' : '服务异常';
    } catch {
      $('health-label').textContent = '未连接';
    }
    try {
      const [st, cfg] = await Promise.all([api('/v1/status'), api('/v1/config')]);
      $('lifetime-tokens').textContent = String(st.lifetime_usage?.total_tokens || 0);
      $('policy-version').textContent = cfg.policy_version || '-';
      $('config-summary').textContent =
        `租户: ${cfg.tenant_id}\n步数上限: ${cfg.steps} | Token 上限: ${cfg.tokens}\n自动审查: ${cfg.auto_review ? '开启' : '关闭'} | 允许训练: ${cfg.allow_training ? '是' : '否'}`;
    } catch {
      // 未鉴权时不弹窗打扰
    }
  }

  function refreshSideData() {
    loadSessions().catch(() => {});
    loadDiff().catch(() => {});
    loadRuns().catch(() => {});
    refreshStatusAndConfig().catch(() => {});
  }

  const STARTERS = [
    {
      label: '解释仓库架构与调用链路（只读）',
      prompt: '解释这个仓库的整体模块架构和一次任务的调用链路',
      readonly: true,
    },
    {
      label: '审查代码潜在风险（只读）',
      prompt: '检查当前工作区最近的改动或潜在风险，并给出改进建议',
      readonly: true,
    },
    {
      label: '运行测试并修复失败',
      prompt: '运行测试并修复发现的失败用例',
      readonly: false,
    },
  ];

  function buildEmptyState() {
    const empty = document.createElement('div');
    empty.className = 'empty-state';
    empty.id = 'empty-state';
    const h2 = document.createElement('h2');
    h2.textContent = '把任务交给 JitCode';
    const p = document.createElement('p');
    p.textContent = '支持流式输出、实时工具轨迹、并发只读子智能体、人工审批与一键撤销改动。输入需求即可开始。';
    const list = document.createElement('div');
    list.className = 'starter-list';
    for (const item of STARTERS) {
      const btn = document.createElement('button');
      btn.className = 'starter';
      btn.type = 'button';
      btn.textContent = item.label;
      btn.addEventListener('click', () => submitTask(item.prompt, item.readonly));
      list.appendChild(btn);
    }
    empty.append(h2, p, list);
    return empty;
  }

  function resetToNewSession() {
    if (state.sseController) state.sseController.abort();
    state.sessionId = null;
    state.activeRunId = null;
    state.lastRunId = null;
    state.lastFinishedRunId = null;
    state.currentAssistantEl = null;
    state.currentAssistantText = '';
    state.subagents.clear();
    state.renderedPromptIds.clear();
    resetFeedbackForm();
    $('session-title').textContent = '新会话';
    setStatus('idle');
    renderPlan([]);
    renderDiff('');
    const stream = $('stream');
    stream.innerHTML = '';
    stream.appendChild(buildEmptyState());
    loadSessions().catch(() => {});
  }

  async function submitTask(prompt, readonlyOverride = null) {
    const text = prompt.trim();
    if (!text || state.running) return;
    const readonly = readonlyOverride === null ? $('readonly-toggle').checked : readonlyOverride;
    appendUserMessage(text);
    state.currentAssistantEl = null;
    state.currentAssistantText = '';
    state.lastFinishedRunId = null;
    state.subagents.clear();
    resetFeedbackForm();
    setStatus('queued');
    if (!state.sessionId) $('session-title').textContent = text.slice(0, 28);
    try {
      const idemKey = `ui-${Date.now()}-${Math.random().toString(16).slice(2, 8)}`;
      const res = await api('/v1/tasks', {
        method: 'POST',
        headers: { 'Idempotency-Key': idemKey },
        body: JSON.stringify({
          prompt: text,
          session_id: state.sessionId,
          readonly,
        }),
      });
      state.activeRunId = res.run_id;
      state.lastRunId = res.run_id;
      state.sessionId = res.session_id;
      setStatus('running');
      subscribeSSE(res.run_id);
    } catch (err) {
      setStatus('blocked');
      appendVerdict('blocked', err.message);
      showToast(err.message);
    }
  }

  function bindEvents() {
    $('new-session-btn').addEventListener('click', resetToNewSession);
    $('toggle-sidebar').addEventListener('click', () => $('sidebar').classList.toggle('open'));
    $('toggle-inspector').addEventListener('click', () => $('inspector').classList.toggle('open'));

    $('session-search').addEventListener('input', (ev) => {
      state.searchQuery = ev.target.value.trim();
      loadSessions().catch(() => {});
    });

    document.querySelectorAll('.chip').forEach((chip) => {
      chip.addEventListener('click', () => {
        document.querySelectorAll('.chip').forEach((c) => c.classList.remove('active'));
        chip.classList.add('active');
        state.filterStatus = chip.dataset.filter || '';
        loadSessions().catch(() => {});
      });
    });

    document.querySelectorAll('.starter').forEach((btn) => {
      btn.addEventListener('click', () => {
        submitTask(btn.dataset.prompt || '', btn.dataset.readonly === 'true');
      });
    });

    $('composer').addEventListener('submit', (ev) => {
      ev.preventDefault();
      const input = $('prompt-input');
      const val = input.value;
      input.value = '';
      submitTask(val);
    });

    $('prompt-input').addEventListener('keydown', (ev) => {
      if (ev.key === 'Enter' && !ev.shiftKey) {
        ev.preventDefault();
        $('composer').requestSubmit();
      }
    });

    $('cancel-btn').addEventListener('click', async () => {
      if (!state.activeRunId) return;
      try {
        await api(`/v1/tasks/${encodeURIComponent(state.activeRunId)}/cancel`, { method: 'POST' });
        showToast('已请求取消任务');
      } catch (err) {
        showToast(err.message);
      }
    });

    $('refresh-diff-btn').addEventListener('click', () => {
      activateTab('diff');
      loadDiff();
    });

    $('revert-btn').addEventListener('click', async () => {
      if (!state.sessionId || !confirm('确认撤销该会话记录的文件改动？')) return;
      try {
        const res = await api(`/v1/sessions/${encodeURIComponent(state.sessionId)}/revert`, { method: 'POST' });
        const msg = res.result || '撤销完成';
        showToast(msg);
        appendNotice(msg);
        loadDiff();
        loadSessions().catch(() => {});
      } catch (err) {
        showToast(err.message);
      }
    });

    document.querySelectorAll('.tab').forEach((tab) => {
      tab.addEventListener('click', () => activateTab(tab.dataset.tab));
    });

    document.querySelectorAll('.fb-btn').forEach((btn) => {
      btn.addEventListener('click', () => {
        document.querySelectorAll('.fb-btn').forEach((b) => b.classList.remove('selected'));
        btn.classList.add('selected');
        state.selectedFeedbackKind = btn.dataset.kind;
      });
    });
    document.querySelector('.fb-btn[data-kind="accept"]')?.classList.add('selected');

    $('fb-submit').addEventListener('click', async () => {
      if (!state.lastRunId) return;
      const rawScore = $('fb-score').value.trim();
      const score = rawScore ? Number(rawScore) : null;
      try {
        await api(`/v1/runs/${encodeURIComponent(state.lastRunId)}/feedback`, {
          method: 'POST',
          body: JSON.stringify({
            kind: state.selectedFeedbackKind,
            score,
            comment: $('fb-comment').value.trim(),
          }),
        });
        $('fb-status').textContent = '已提交反馈';
        $('fb-comment').value = '';
      } catch (err) {
        showToast(err.message);
      }
    });

    $('open-settings').addEventListener('click', () => {
      $('cfg-token').value = state.token;
      refreshStatusAndConfig();
      $('settings-dialog').showModal();
    });

    $('clear-token-btn').addEventListener('click', () => {
      state.token = '';
      localStorage.removeItem('jitcode.token');
      $('cfg-token').value = '';
      showToast('已清除本地凭据');
    });

    $('close-settings-btn').addEventListener('click', () => {
      $('settings-dialog').close();
    });

    $('settings-form').addEventListener('submit', () => {
      state.token = $('cfg-token').value.trim();
      if (state.token) localStorage.setItem('jitcode.token', state.token);
      else localStorage.removeItem('jitcode.token');
      refreshSideData();
    });
  }

  function activateTab(name) {
    document.querySelectorAll('.tab').forEach((t) => t.classList.toggle('active', t.dataset.tab === name));
    document.querySelectorAll('.tab-panel').forEach((p) => p.classList.toggle('active', p.id === `panel-${name}`));
    if (name === 'runs') loadRuns().catch(() => {});
    if (name === 'diff') loadDiff().catch(() => {});
  }

  async function restoreActiveRunOnBoot() {
    try {
      const st = await api('/v1/status');
      const active = Array.isArray(st.active_runs) ? st.active_runs[0] : null;
      if (active && active.run_id && !state.sessionId && !state.activeRunId) {
        state.activeRunId = active.run_id;
        state.lastRunId = active.run_id;
        state.sessionId = active.session_id || null;
        let title = '进行中的会话';
        if (state.sessionId) {
          try {
            const sdata = await api(`/v1/sessions/${encodeURIComponent(state.sessionId)}`);
            if (Array.isArray(sdata.dialog) && sdata.dialog.length) {
              const first = String(sdata.dialog[0]);
              title = first.trim().split('\n')[0].slice(0, 80) || title;
              appendUserMessage(first);
            }
          } catch { /* session may not have been flushed yet */ }
        }
        $('session-title').textContent = title;
        setStatus('running');
        subscribeSSE(active.run_id);
        await renderPendingPrompts(active.run_id);
        loadSessions().catch(() => {});
      }
    } catch { /* ignore when unauthenticated */ }
  }

  bindEvents();
  refreshSideData();
  restoreActiveRunOnBoot();
})();
