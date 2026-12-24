const $ = (selector) => document.querySelector(selector);
const CHECKPOINT_INSTRUCTION = 'Pick up the cube, move it to the green airborne target, and hold it still.';
let activePlan = null;
let currentStatus = null;
let actionConfirmed = false;
let toastTimer = null;
let pendingConnectionTarget = null;
let connectionStates = {};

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

function renderConnection(target, state) {
  const card = $(`#${target}-connection-card`);
  card.className = `service-card ${state.connected ? 'online' : 'offline'}`;
  $(`#${target}-connection-state`).textContent = state.connected ? '已连接' : '未连接';
  $(`#${target}-connection-endpoint`).textContent = `${state.host}:${state.port}`;
  let detail = state.connected ? `延迟 ${state.latency_ms.toFixed(1)} ms` : (state.error || '服务不可达');
  if (target === 'robot' && state.connected) {
    detail += ` · ${state.mode || 'unknown'} · 控制器 ${state.controller_status || 'unknown'}`;
  }
  $(`#${target}-connection-detail`).textContent = detail;
}

async function refreshConnections(showMessage = false) {
  try {
    const states = await api('/api/connections');
    connectionStates = states;
    renderConnection('inference', states.inference);
    renderConnection('robot', states.robot);
    const both = states.inference.connected && states.robot.connected;
    $('#connection').className = `connection ${both ? 'online' : 'offline'}`;
    $('#connection b').textContent = both ? '全部服务在线' : '部分连接中断';
    if (showMessage) notify(both ? 'RTX 推理服务与 Robot Server 均已连接。' : '连接探测完成，仍有服务不可达。', !both);
    return states;
  } catch (error) {
    $('#connection').className = 'connection offline';
    $('#connection b').textContent = '连接探测失败';
    if (showMessage) notify(error.message, true);
    return null;
  }
}

function openLoginDialog(target) {
  pendingConnectionTarget = target;
  const state = connectionStates[target];
  $('#ssh-title').textContent = target === 'inference' ? '连接 RTX 推理服务' : '连接 Panda2018 Robot Server';
  $('#ssh-host').value = state?.host || '';
  $('#ssh-username').value = state?.ssh_user || '';
  $('#ssh-password').value = '';
  $('#ssh-restart').checked = target === 'inference';
  $('#model-mode-field').classList.toggle('hidden', target !== 'inference');
  $('#ssh-model-mode').value = 'rdt';
  $('#ssh-message').className = 'ssh-message hidden';
  $('#ssh-safety').textContent = target === 'robot'
    ? '连接后只启动 mock 模式；不会连接 libfranka，也不会执行物理运动。密码仅用于本次连接，不会保存。'
    : '连接后通过 SSH 启动 RTX 推理服务。密码仅用于本次连接，不会保存。';
  $('#ssh-dialog').showModal();
  setTimeout(() => $('#ssh-password').focus(), 0);
}

async function connectService() {
  const target = pendingConnectionTarget;
  if (!target) return;
  const button = $('#ssh-submit');
  button.disabled = true;
  button.textContent = '正在连接并启动…';
  $('#ssh-message').className = 'ssh-message hidden';
  try {
    const password = $('#ssh-password').value;
    const state = await api(`/api/connections/${target}/connect`, {
      method: 'POST',
      body: JSON.stringify({
        host: $('#ssh-host').value.trim(),
        username: $('#ssh-username').value.trim(),
        password,
        restart: $('#ssh-restart').checked,
        model_mode: target === 'inference' ? $('#ssh-model-mode').value : null,
      }),
    });
    renderConnection(target, state);
    notify(state.connected ? `${state.label} 连接成功。` : `${state.label} 不可达：${state.error || '未知错误'}`, !state.connected);
    if (state.connected) {
      $('#ssh-dialog').close();
      if (target === 'robot') await refreshStatus();
    } else {
      $('#ssh-message').textContent = state.error || '远端服务未启动';
      $('#ssh-message').className = 'ssh-message error';
    }
  } catch (error) {
    $('#ssh-message').textContent = error.message;
    $('#ssh-message').className = 'ssh-message error';
  } finally {
    $('#ssh-password').value = '';
    button.disabled = false;
    button.textContent = '连接并启动服务';
  }
}

$('#stop-loop').addEventListener('click', async () => {
  try {
    const reply = await api('/api/closed-loop/stop', {method: 'POST'});
    if (!reply.stop_confirmed) throw new Error('控制器未确认停止');
    notify('已锁存停止请求');
    await refreshStatus();
  } catch (error) {
    notify(error.message, true);
  }
});

function renderLoop(data) {
  const state = data.state;
  const loop = state.closed_loop;
  const task = data.task;
  const result = task?.success == null ? '目标未确认' : (task.success ? '成功' : '未成功');
  const progress = loop?.executed_steps == null ? '无执行进度' :
    `${loop.executed_steps.toFixed(1)} / ${loop.accepted_steps} 步 · 剩余 ${loop.remaining_s.toFixed(2)} s`;
  const phase = state.stop_requested ? (state.stop_confirmed ? '已停止' : '停止待确认') :
    (task?.phase || loop?.state || '空闲');
  $('#loop-progress').textContent = [phase, progress, result, task?.error].filter(Boolean).join(' · ');
  const xyz = state.O_T_EE?.slice(12, 15).map(x => x.toFixed(4)).join(', ') || '无实测值';
  const width = state.gripper_width_m == null ? '未知' : (state.gripper_width_m * 1000).toFixed(1) + ' mm';
  $('#loop-feedback').textContent = `末端 XYZ (m)  ${xyz} · 夹爪 ${width} · ${state.gripper_is_grasped ? '已抓取' : '未抓取'} · ${state.collision ? '碰撞报警' : '无碰撞报警'}`;
  $('#stop-loop').disabled = !data.dashboard_motion_enabled || !loop || state.stop_confirmed;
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
    renderLoop(data);
    const stateAge = state.feedback_age_s;
    $('#state-age').textContent = Number.isFinite(stateAge) ? `${stateAge.toFixed(3)} s` : '—';
    data.q.forEach((value, index) => {
      $(`#joint-${index + 1}`).textContent = Number(value).toFixed(6);
    });
    const enabled = Boolean(data.dashboard_motion_enabled && !state.stop_requested && !state.closed_loop && status.mode !== 'read-only' && status.mode !== 'dry-run');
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
    $('#loop-progress').textContent = '反馈中断，停止状态未知';
    $('#loop-feedback').textContent = '无实时反馈';
    $('#mode-heading').textContent = 'Robot Server 离线';
    $('#mode-description').textContent = 'Panda2018 Robot Server 未连接。请点击上方“连接 / 重试”按钮。';
  }
}

function updateExecuteButton() {
  const enabled = actionConfirmed && activePlan && currentStatus && currentStatus.dashboard_motion_enabled && !currentStatus.state.stop_requested && !currentStatus.state.closed_loop;
  $('#execute').disabled = !enabled;
}

function renderPreview(plan) {
  activePlan = plan;
  actionConfirmed = false;
  $('#preview').classList.remove('hidden');
  $('#preview-summary').textContent = `J${plan.joint}：${plan.before_q[plan.joint - 1].toFixed(6)} → ${plan.target_q[plan.joint - 1].toFixed(6)} rad，位移 ${plan.displacement >= 0 ? '+' : ''}${plan.displacement.toFixed(6)} rad，轨迹 ${plan.duration_s.toFixed(2)} s。`;
  $('#target-joints').innerHTML = plan.target_q.map((value, index) => `<span>J${index + 1}<b>${value.toFixed(6)}</b></span>`).join('');
  $('#confirm-action').textContent = '点击确认本次动作';
  $('#confirm-action').disabled = false;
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

$('#confirm-action').addEventListener('click', () => {
  if (!activePlan) return;
  actionConfirmed = true;
  $('#confirm-action').textContent = '本次动作已确认';
  $('#confirm-action').disabled = true;
  $('#preview-badge').textContent = '已确认 · 等待执行';
  updateExecuteButton();
});

$('#execute').addEventListener('click', async () => {
  if (!activePlan || !actionConfirmed) return;
  $('#execute').disabled = true;
  try {
    const result = await api('/api/execute', {
      method: 'POST',
      body: JSON.stringify({ plan_id: activePlan.plan_id, confirmation: 'EXECUTE' }),
    });
    notify(`运动执行并验证完成。最大位置误差 ${result.max_error_rad.toExponential(3)} rad。`);
    activePlan = null;
    actionConfirmed = false;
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

async function refreshCameras() {
  try {
    const snapshot = await api('/api/cameras');
    const capturedAt = snapshot.captured_at_ns ? snapshot.captured_at_ns / 1000000 : null;
    snapshot.views.forEach((view) => {
      const card = $(`.camera-card[data-camera="${view.id}"]`);
      const image = $(`#camera-${view.id}`);
      if (!card || !image) return;
      image.src = `data:image/jpeg;base64,${view.image}`;
      image.alt = `${view.label} ${view.model} 实时画面`;
      card.querySelector('.camera-overlay').classList.add('hidden');
      card.querySelector('.camera-role').textContent = view.label;
      card.querySelector('.camera-caption strong').textContent = snapshot.live ? 'LIVE' : 'SYNTH';
      card.querySelector('.camera-caption em').textContent = view.model;
      const serial = view.serial_number == null ? '合成' : view.serial_number;
      const cameraTime = capturedAt == null ? '—' : new Date(capturedAt).toLocaleTimeString('zh-CN');
      card.querySelector('.camera-meta').textContent = `序列号 ${serial} · 采样 ${cameraTime}`;
    });
    const status = $('#camera-status');
    status.className = `camera-status ${snapshot.live ? 'online' : 'synthetic'}`;
    status.innerHTML = `<i></i>${snapshot.live ? '3 路实时' : '合成预览'}`;
    $('#camera-note').textContent = snapshot.live
      ? '三台物理 ZED 相机已按配置序列号连接，画面约 2 Hz 刷新。'
      : '当前为合成预览；在 Jetson 使用 python3 -m dashboard --cameras 可连接物理相机。';
  } catch (error) {
    $('#camera-status').className = 'camera-status offline';
    $('#camera-status').innerHTML = '<i></i>采集异常';
    $('#camera-note').textContent = `相机采集不可用：${error.message}`;
  }
  window.setTimeout(refreshCameras, 500);
}

document.querySelectorAll('.phase').forEach((button) => {
  button.addEventListener('click', () => {
    const phase = Number(button.dataset.phase);
    let target = $('.hero');
    if (phase === 2 || phase === 3) target = $('.command-panel');
    if (phase === 4) target = $('#camera-panel');
    if (phase === 5) target = $('.roadmap');
    target.scrollIntoView({ behavior: 'smooth', block: 'start' });
  });
});

$('#inference-form').addEventListener('submit', async (event) => {
  event.preventDefault();
  const button = $('#run-inference');
  button.disabled = true;
  button.textContent = '采集并推理中…';
  try {
    const result = await api('/api/inference', {
      method: 'POST',
      body: JSON.stringify({ instruction: CHECKPOINT_INSTRUCTION }),
    });
    const reply = result.reply;
    $('#inference-result').classList.remove('hidden');
    $('#inference-mode').textContent = `模型 ${reply.model_mode}`;
    $('#inference-latency').textContent = `往返 ${result.round_trip_ms.toFixed(1)} ms`;
    $('#inference-horizon').textContent = `Horizon ${reply.horizon}`;
    $('#action-chunk').textContent = JSON.stringify(result.actions, null, 2);
    $('#inference-meta').textContent = `请求 ${result.id} · 相机 ${JSON.stringify(result.camera_serials)} · ${result.safety_message} · 未执行机器人动作`;
    notify(
      result.safety_valid
        ? 'RDT 三路相机推理完成，action chunk 通过动作上限检查。'
        : `RDT 推理完成，但动作被安全拦截：${result.safety_message}`,
      !result.safety_valid,
    );
  } catch (error) {
    notify(error.message, true);
  } finally {
    button.disabled = false;
    button.textContent = '发送相机数据并运行推理';
  }
});

document.querySelectorAll('[data-connect]').forEach((button) => {
  button.addEventListener('click', () => openLoginDialog(button.dataset.connect));
});
$('#ssh-form').addEventListener('submit', async (event) => {
  event.preventDefault();
  await connectService();
});
$('#ssh-close').addEventListener('click', () => $('#ssh-dialog').close());
$('#ssh-cancel').addEventListener('click', () => $('#ssh-dialog').close());
$('#connect-all').addEventListener('click', async () => {
  $('#connect-all').disabled = true;
  await refreshConnections(true);
  $('#connect-all').disabled = false;
  refreshStatus();
});

$('#refresh-events').addEventListener('click', refreshEvents);
refreshStatus();
refreshEvents();
refreshCameras();
refreshConnections();
setInterval(refreshStatus, 1000);
setInterval(refreshEvents, 5000);
setInterval(refreshConnections, 5000);
