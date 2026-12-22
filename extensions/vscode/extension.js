'use strict';

const vscode = require('vscode');
const { spawn } = require('child_process');
const { createInterface } = require('readline');
const path = require('path');
const { window, workspace } = vscode;

function activate(context) {
  const output = window.createOutputChannel('JitCode');
  let backend;
  let active;
  let busy = false;
  let disposed = false;

  function report(error) {
    if (disposed) return;
    output.appendLine(`\n[错误] ${error.message}`);
    output.show(true);
    void window.showErrorMessage(`JitCode：${error.message}`);
  }

  function connect(root) {
    const python = workspace.getConfiguration('jitcode').get('pythonPath', 'python');
    if (python !== 'python' && !path.isAbsolute(python)) {
      throw new Error('请将 jitcode.pythonPath 设置为可信解释器的绝对路径。');
    }
    if (backend?.root === root && backend.python === python) return backend;
    backend?.dispose();

    const child = spawn(python, ['-I', '-B', '-m', 'jitcode', '--rpc', '--root', root], {
      cwd: context.extensionPath, stdio: 'pipe', shell: false, windowsHide: true
    });
    const pending = new Map();
    let nextId = 0;
    let closed = false;
    const lines = createInterface({ input: child.stdout.setEncoding('utf8'), crlfDelay: Infinity });

    function close(error) {
      if (closed) return;
      closed = true;
      lines.close();
      if (backend === client) {
        backend = undefined;
        active = undefined;
      }
      if (error && !pending.size) report(error);
      for (const request of pending.values()) {
        request.reject(error || new Error('后端已关闭。'));
      }
      pending.clear();
      if (child.exitCode === null && child.signalCode === null && child.pid) child.kill();
    }

    function request(method, params = {}) {
      return new Promise((resolve, reject) => {
        if (closed) return reject(new Error('后端已退出。'));
        const id = ++nextId;
        const line = JSON.stringify({ jsonrpc: '2.0', id, method, params });
        pending.set(id, { resolve, reject });
        try {
          child.stdin.write(line + '\n', 'utf8', error => { if (error) close(error); });
        } catch (error) {
          close(error);
        }
      });
    }

    const client = { root, python, request, dispose: () => close() };
    backend = client;
    for (const emitter of [child, child.stdin, child.stdout, child.stderr, lines]) {
      emitter.on('error', close);
    }
    child.stderr.setEncoding('utf8').on('data', text => {
      if (!closed) output.append(text);
    });
    child.once('close', (code, signal) => close(new Error(`后端已退出（${signal ?? code}）。请检查解释器和 jitcode 安装。`)));
    child.once('exit', () => {
      // 先让 stdout 排空；子进程继承管道时不能无限等待 close。
      if (!closed) setTimeout(() => close(new Error('后端进程已退出。')), 500).unref();
    });
    lines.on('line', line => {
      if (closed || !line.trim()) return;
      let msg;
      try {
        msg = JSON.parse(line);
      } catch {
        return close(new Error('后端返回了无效的 JSON。'));
      }
      if (msg?.jsonrpc !== '2.0') return close(new Error('无效的 JSON-RPC 消息。'));
      if (msg.method) {
        if (active) onEvent(active, msg.method, msg.params || {});
        return;
      }
      const request = pending.get(msg.id);
      if (!request) return;
      pending.delete(msg.id);
      if (msg.error) request.reject(new Error(msg.error.message || '请求失败。'));
      else request.resolve(msg.result);
    });
    return client;
  }

  async function approve(task, { id, description }) {
    if (active !== task || task.cancelling) return;
    const preview = typeof description === 'string' ? description.trim() : '';
    const answer = preview && !task.readonly && await window.showWarningMessage(
      '是否允许 JitCode 执行以下操作？',
      { modal: true, detail: `${task.client.root}\n\n${preview}` },
      '同意', { title: '拒绝', isCloseAffordance: true }
    );
    if (active !== task || task.cancelling) return;
    await task.client.request('task.approve', { allow: answer === '同意', id });
  }

  function onEvent(task, method, params) {
    const text = typeof params.text === 'string' ? params.text : '';
    switch (method) {
      case 'session.started':
        output.appendLine(`\n[会话] ${params.session_id}`);
        context.workspaceState.update(task.key, params.session_id).then(undefined, report);
        break;
      case 'message.delta':
        output.append(text);
        break;
      case 'approval.required':
        task.approvals = task.approvals.then(() => approve(task, params)).catch(report);
        break;
      case 'tool.started':
        output.appendLine(`\n[工具开始] ${params.name}`);
        break;
      case 'tool.completed':
        output.appendLine(`\n[工具${params.ok ? '完成' : '失败'}] ${params.name}`);
        break;
      case 'task.completed':
      case 'task.failed': {
        active = undefined;
        const failed = method === 'task.failed';
        output.appendLine(`\n[任务${failed ? '失败' : '完成'}]`);
        if (text) output.appendLine(text);
        if (failed) output.show(true);
        break;
      }
    }
  }

  async function cancel() {
    const task = active;
    if (!task) return window.showInformationMessage('没有正在运行的任务。');
    if (task.cancelling) return;
    task.cancelling = true;
    try {
      await task.client.request('task.cancel');
      if (active === task) output.appendLine('\n[已请求取消]');
    } catch (error) {
      task.cancelling = false;
      throw error;
    }
  }

  async function run(command) {
    if (!workspace.isTrusted) throw new Error('仅支持可信工作区。');
    if (command === 'cancel') return cancel();
    if (busy || active) throw new Error('请先完成或取消当前操作。');
    busy = true;
    try {
      const folders = workspace.workspaceFolders;
      if (!folders?.length) throw new Error('请先打开工作区文件夹。');
      const folder = folders.length === 1 ? folders[0] : await window.showWorkspaceFolderPick();
      if (!folder) return;
      const root = folder.uri.fsPath;
      const key = `jitcode.session:${folder.uri.toString()}`;
      let session_id;
      if (command !== 'start') {
        session_id = (await window.showInputBox({
          title: 'JitCode 会话 ID', value: context.workspaceState.get(key, ''),
          prompt: `工作区：${root}`
        }))?.trim();
        if (!session_id) return;
      }
      if (command === 'diff' || command === 'undo') {
        const undo = command === 'undo';
        if (undo && await window.showWarningMessage('确认撤销该会话的变更？',
          { modal: true, detail: `${root}\n会话：${session_id}` }, '撤销') !== '撤销') return;
        if (disposed) return;
        const client = connect(root);
        if (undo) active = { client, key, readonly: false, approvals: Promise.resolve() };
        let result;
        try {
          result = await client.request(undo ? 'change.revert' : 'change.diff', { session_id });
        } finally {
          if (undo) active = undefined;
        }
        if (typeof result !== 'string') throw new Error('后端未返回变更文本。');
        if (undo || !result) {
          output.appendLine(result || (undo ? '撤销完成。' : '没有差异。'));
          output.show(true);
        } else {
          const doc = await workspace.openTextDocument({ language: 'diff', content: result });
          await window.showTextDocument(doc, { preview: true });
        }
        return;
      }
      const prompt = (await window.showInputBox({ title: 'JitCode', prompt: '请输入任务描述' }))?.trim();
      if (!prompt) return;
      const mode = await window.showQuickPick([
        { label: '只读', readonly: true }, { label: '允许申请修改', readonly: false }
      ], { title: '选择任务模式' });
      if (!mode || disposed) return;
      output.show(true);
      output.appendLine(`\n[开始任务] ${root}（${mode.label}）`);
      const client = connect(root);
      const task = { client, key, readonly: mode.readonly, approvals: Promise.resolve() };
      // 通知可能先于启动响应到达，不能用启动响应判断任务完成。
      active = task;
      try {
        const accepted = await client.request('task.start', { prompt, readonly: mode.readonly, session_id });
        if (accepted !== true) throw new Error('后端未接受任务。');
      } catch (error) {
        if (active === task) active = undefined;
        throw error;
      }
    } finally {
      busy = false;
    }
  }

  context.subscriptions.push(output, { dispose() {
    disposed = true;
    backend?.dispose();
  } });
  for (const command of ['start', 'cancel', 'diff', 'undo', 'resume']) {
    context.subscriptions.push(vscode.commands.registerCommand(`jitcode.${command}`, () => run(command).catch(report)));
  }
}

module.exports = { activate };
