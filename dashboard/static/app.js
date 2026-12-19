const $ = (selector) => document.querySelector(selector);
let activePlan = null;
let currentStatus = null;
let toastTimer = null;

const jointsNode = $('#joints');
for (let index = 1; index <= 7; index += 1) {
  const card = document.createElement('div');
  card.className = 'joint-card';
  card.innerHTML = `<span>JOINT ${String(index).padStart(2, '0')}</span><strong id="joint-${index}">—</strong><em>角度 / rad</em>`;
  jointsNode.appendChild(card);
}

function notify(message, isError = false) {
  const node = $('#toast');
  node.textContent = message;
  node.className = `toast ${isError ? 'error' : ''}`;
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => node.classList.add('hidden'), 4500);
}

async function api(path, options = {}) {
  const response = await fetch(path, {
    headers: { 'Content-Type': 'application/json', ...(options.headers || {}) },
    ...options,
  });
  const body = await response.json().catch(() => ({}));
  if (!response.ok) throw new Error(body.detail || `请求失败 (${response.status})`);
  return body;
}

function modeDescription(mode) {
  if (mode === 'hardware') return 'Panda2018 已连接 libfranka。硬件执行仍需控制台独立启用、最新状态验证和操作员准确确认。';
  if (mode === 'read-only') return '控制器已连接真实硬件并持续读取状态；当前模式拒绝所有运动命令。';
  if (mode === 'dry-run') return '仅执行模拟与安全校验，不连接真实控制器，也不会更新机器人状态。';
  if (mode === 'mock') return '当前连接模拟机器人，可验证完整控制流程，但不会连接 Franka 物理硬件。';
  return '机器人模式未被识别。';
}

async function refreshStatus() {
  try {
    const data = await api('/api/status');
    currentStatus = data;
    const status = data.status;
    const state = data.state;
    $('#connection').className = 'connection online';
    $('#connection b').textContent = '服务在线';
    $('#mode-heading').textContent = `${status.mode.toUpperCase()} MODE`;
    $('#mode-description').textContent = modeDescription(status.mode);
    $('#controller-status').textContent = status.controller_status;
    $('#actions-count').textContent = status.actions_executed;
    $('#uptime').textContent = `${status.uptime_s.toFixed(0)} s`;
    const stateAge = Math.max(0, Date.now() / 1000 - state.timestamp);
    $('#state-age').textContent = `${stateAge.toFixed(2)} s`;
    data.q.forEach((value, index) => {
      $(`#joint-${index + 1}`).textContent = Number(value).toFixed(6);
    });
    const enabled = Boolean(data.dashboard_motion_enabled && status.mode !== 'read-only' && status.mode !== 'dry-run');
    const permission = $('#permission-card');
    permission.className = `permission ${enabled ? 'enabled' : ''}`;
    $('#permission').textContent = enabled ? '执行已启用' : '只读模式';
    $('#permission-note').textContent = enabled
      ? (status.mode === 'hardware' ? 'Robot Server 已授权硬件运动' : '仅允许 mock 模拟状态更新')
      : 'Dashboard 运动执行未启用';
    $('#sidebar-permission').textContent = enabled ? '运动已启用' : '默认只读';
    $('#delta-limit').textContent = `最大 Δ ${data.constraints.max_delta_rad.toFixed(4)} rad`;
    $('#duration-limit').textContent = `时长 ${data.constraints.trajectory_duration_min_s.toFixed(2)}–${data.constraints.trajectory_duration_max_s.toFixed(2)} s`;
    if (activePlan) updateExecuteButton();
  } catch (error) {
    currentStatus = null;
    $('#connection').className = 'connection offline';
    $('#connection b').textContent = '连接中断';
    $('#mode-heading').textContent = 'Robot Server 离线';
    $('#mode-description').textContent = '无法连接 Panda2018 Robot Server。请检查网络、服务进程和端口 9000。';
  }
}

function updateExecuteButton() {
  const confirmed = $('#confirmation').value === 'EXECUTE';
  const enabled = confirmed && activePlan && currentStatus && currentStatus.dashboard_motion_enabled;
  $('#execute').disabled = !enabled;
}

function renderPreview(plan) {
  activePlan = plan;
  $('#preview').classList.remove('hidden');
  $('#preview-summary').textContent = `J${plan.joint}：${plan.before_q[plan.joint - 1].toFixed(6)} → ${plan.target_q[plan.joint - 1].toFixed(6)} rad，位移 ${plan.displacement >= 0 ? '+' : ''}${plan.displacement.toFixed(6)} rad，轨迹 ${plan.duration_s.toFixed(2)} s。`;
  $('#target-joints').innerHTML = plan.target_q.map((value, index) => `<span>J${index + 1}<b>${value.toFixed(6)}</b></span>`).join('');
  $('#confirmation').value = '';
  $('#preview-badge').textContent = plan.dashboard_motion_enabled ? '等待操作员确认' : '已验证 · 不执行';
  updateExecuteButton();
}

$('#preview-form').addEventListener('submit', async (event) => {
  event.preventDefault();
  const button = event.submitter;
  button.disabled = true;
  try {
    const plan = await api('/api/preview', {
      method: 'POST',
      body: JSON.stringify({
        joint: Number($('#joint').value),
        displacement: Number($('#displacement').value),
        duration_s: Number($('#duration').value),
      }),
    });
    renderPreview(plan);
    notify('目标校验通过，请检查七个关节后再确认。');
    await refreshEvents();
  } catch (error) {
    notify(error.message, true);
    await refreshEvents();
  } finally {
    button.disabled = false;
  }
});

$('#confirmation').addEventListener('input', updateExecuteButton);
$('#execute').addEventListener('click', async () => {
  if (!activePlan) return;
  $('#execute').disabled = true;
  try {
    const result = await api('/api/execute', {
      method: 'POST',
      body: JSON.stringify({ plan_id: activePlan.plan_id, confirmation: $('#confirmation').value }),
    });
    notify(`运动执行并验证完成。最大位置误差 ${result.max_error_rad.toExponential(3)} rad。`);
    activePlan = null;
    $('#preview').classList.add('hidden');
    await Promise.all([refreshStatus(), refreshEvents()]);
  } catch (error) {
    notify(error.message, true);
    await refreshEvents();
    updateExecuteButton();
  }
});

async function refreshEvents() {
  try {
    const data = await api('/api/events?limit=80');
    const events = data.events.slice().reverse();
    $('#events').innerHTML = events.length ? events.map((entry) => {
      const time = new Date(entry.timestamp * 1000).toLocaleTimeString('zh-CN');
      const detail = entry.message || (entry.plan_id ? `计划 ${entry.plan_id.slice(0, 8)}` : '');
      return `<div class="event ${entry.ok === false ? 'error' : 'ok'}"><time>${time}</time><span class="event-name">${entry.event}</span><span class="event-detail">${detail}</span></div>`;
    }).join('') : '<p class="empty">暂无控制台操作记录。</p>';
  } catch (error) {
    // 下一轮轮询会更新连接状态，避免重复提示。
  }
}

document.querySelectorAll('.phase').forEach((button) => {
  button.addEventListener('click', () => {
    const phase = Number(button.dataset.phase);
    let target = $('.hero');
    if (phase === 2 || phase === 3) target = $('.command-panel');
    if (phase >= 4) target = $('.roadmap');
    target.scrollIntoView({ behavior: 'smooth', block: 'start' });
  });
});

$('#refresh-events').addEventListener('click', refreshEvents);
refreshStatus();
refreshEvents();
setInterval(refreshStatus, 1000);
setInterval(refreshEvents, 5000);
