const maskflowJobStatus = {
  queued: '等待上传',
  uploading: '上传样图',
  pilot_annotating: '试标中 (第1张)',
  pilot_ready: '待确认试标效果',
  annotating: '批量自动标注',
  needs_weights: '待 SAM 3 权重',
  needs_review: '待人工复核',
  needs_samples: '待补充样图',
  preparing: '准备训练数据',
  training: '模型训练中',
  packaging: '自动成包验收中',
  completed: '已成包 · 待审批',
  failed: '执行失败',
  cancelled: '已取消',
};

const maskflowDownloads = {
  dataset: '下载训练集',
  onnx: '下载 ONNX',
  bundle: '下载训练包',
};

const MASKFLOW_STAGES = [
  { key: 'pilot', idx: 1, label: '1. 试标校准' },
  { key: 'review', idx: 2, label: '2. 复核与补样' },
  { key: 'training', idx: 3, label: '3. 后台训练' },
  { key: 'ready', idx: 4, label: '4. 成包待审' },
];

const MASKFLOW_ACCEPT = '.jpg,.jpeg,.png,.bmp,.webp,.tiff,.mp4,.avi,.mov,.mkv,.flv,.wmv';

function _mfStageStepperHtml(job) {
  const curIdx = Number(job.stage_index || 1);
  const failed = job.status === 'failed' || job.status === 'cancelled';
  return `<div style="display:grid;grid-template-columns:repeat(4,1fr);gap:4px;margin-bottom:2px;">
    ${MASKFLOW_STAGES.map(st => {
      const done = !failed && curIdx > st.idx;
      const active = !failed && curIdx === st.idx;
      const isErr = failed && curIdx === st.idx;
      const bg = isErr
        ? 'rgba(239,68,68,.16)'
        : active
          ? 'rgba(37,99,235,.22)'
          : done
            ? 'rgba(34,197,94,.14)'
            : 'rgba(255,255,255,.03)';
      const border = isErr
        ? 'rgba(239,68,68,.5)'
        : active
          ? 'rgba(59,130,246,.65)'
          : done
            ? 'rgba(34,197,94,.42)'
            : 'var(--border)';
      const color = isErr
        ? '#fca5a5'
        : active
          ? '#93c5fd'
          : done
            ? '#86efac'
            : 'var(--muted)';
      return `<div style="padding:5px 4px;border-radius:6px;text-align:center;font-size:10.5px;font-weight:${active ? 600 : 500};background:${bg};border:1px solid ${border};color:${color};white-space:nowrap;overflow:hidden;text-overflow:ellipsis;">${escHtml(st.label)}</div>`;
    }).join('')}
  </div>`;
}

function _mfPromptChipsHtml(job) {
  const prompts = job.prompts || {};
  const entries = Object.entries(prompts);
  if (!entries.length) return '';
  const renderChip = ([cn, en]) =>
    `<span style="font-size:11px;padding:2px 7px;border-radius:5px;background:rgba(255,255,255,.04);border:1px solid var(--border);color:var(--text-2);max-width:100%;overflow:hidden;text-overflow:ellipsis;white-space:nowrap;" title="${escHtml(cn)} -> ${escHtml(en)}"><b style="color:var(--text);font-weight:500;">${escHtml(cn)}</b> · ${escHtml(en)}</span>`;
  if (entries.length <= 3) {
    return `<div style="display:flex;flex-wrap:wrap;gap:5px;">${entries.map(renderChip).join('')}</div>`;
  }
  const head = entries.slice(0, 3).map(renderChip).join('');
  const rest = entries.slice(3).map(renderChip).join('');
  return `
    <div style="display:flex;flex-direction:column;gap:5px;">
      <div style="display:flex;flex-wrap:wrap;gap:5px;">${head}</div>
      <details>
        <summary style="cursor:pointer;font-size:11px;color:var(--muted);">展开其余 ${entries.length - 3} 个类别映射</summary>
        <div style="display:flex;flex-wrap:wrap;gap:5px;margin-top:5px;">${rest}</div>
      </details>
    </div>`;
}

function _mfReviewUrl(job) {
  if (job.review_url) return job.review_url;
  if (job.web_url && job.project_id) return `${job.web_url}/annotate.html?projectId=${encodeURIComponent(job.project_id)}`;
  return job.web_url ? `${job.web_url}/annotate.html` : '';
}

function _mfCardInnerHtml(job, compact = false) {
  const id = Number(job.id);
  const readiness = job.readiness;
  const notes = [...(readiness?.blockers || []), ...(readiness?.suggestions || [])].slice(0, 4);
  const reviewUrl = _mfReviewUrl(job);
  const metric = Object.entries(job.metrics || {}).map(([name, value]) =>
    `<span>${escHtml(name)} ${Number(value).toFixed(3)}</span>`
  ).join(' · ');
  const isPilotWait = job.status === 'pilot_ready';
  const isPilotRunning = job.status === 'pilot_annotating' || job.status === 'uploading' || job.status === 'queued';
  const isBusy = ['queued', 'uploading', 'pilot_annotating', 'annotating', 'preparing', 'training', 'packaging'].includes(job.status);
  const tagCls = job.status === 'failed'
    ? 'tag-ng'
    : job.status === 'completed'
      ? 'tag-pass'
      : (isPilotWait || job.status === 'needs_review' || job.status === 'needs_samples' || job.status === 'needs_weights')
        ? 'tag-warn'
        : 'tag-blue';

  const isEcc = job.annotation_engine === 'ecc_transfer';
  const pilotPreviewHtml = job.pilot_preview_url ? `
    <div style="border-radius:7px;overflow:hidden;border:1px solid var(--border);background:#000;position:relative;">
      <img src="${escHtml(job.pilot_preview_url)}" style="width:100%;max-height:210px;object-fit:contain;display:block;cursor:zoom-in;" onclick="openImgModal('${isEcc ? 'ECC 刚体对齐迁移核验预览' : 'SAM3 试标效果预览'} (任务 #${id})', this.src)" />
      <div style="padding:4px 8px;background:rgba(9,13,22,.88);border-top:1px solid var(--border);font-size:11px;color:var(--text-2);display:flex;justify-content:space-between;align-items:center;">
        <span>${isEcc ? '模板框 vs ECC 迁移预览（点击放大）' : '第 1 张试标叠加预览（点击放大）'}</span>
        <span>${isEcc && job.ecc_stats?.transferred_images ? `已自动迁移 ${job.ecc_stats.transferred_images} 张 · 跳过 ${job.ecc_stats.skipped_missing_boxes || 0} 空位` : `已试标 ${Number(job.pilot_retry_count || 0)}/${Number(job.pilot_max_retries || 2)} 轮改写`}</span>
      </div>
    </div>` : '';

  const stopLossHtml = (isPilotWait && job.pilot_stop_loss) ? `
    <div style="padding:8px 10px;border-radius:6px;background:rgba(245,158,11,.12);border:1px solid rgba(245,158,11,.35);font-size:11.5px;color:#fcd34d;line-height:1.5;">
      文本提示词已达 2 轮止损上限。建议直接点击下方「打开 MaskFlow 点选标注」，在画面上点 2 下即可精准锁定目标，然后保存复核。
    </div>` : '';

  const noTargetsHtml = job.no_targets_alert ? `
    <div style="padding:8px 10px;border-radius:6px;background:rgba(245,158,11,.12);border:1px solid rgba(245,158,11,.35);font-size:11.5px;color:#fcd34d;line-height:1.5;">
      批量自动标注中有超过 30% 的样图未检测到目标（未标注 ${Number(job.unannotated_count || 0)}/${Number(job.sample_count || 0)} 张），建议进入 MaskFlow 点选补标或补充多角度样图。
    </div>` : '';

  const trainBarHtml = (job.status === 'training' && job.epochs) ? (() => {
    const pct = Math.min(100, Math.max(4, Math.round((Number(job.epoch || 0) / Number(job.epochs || 1)) * 100)));
    return `<div style="display:grid;gap:4px;">
      <div style="display:flex;justify-content:space-between;font-size:11px;color:var(--text-2);">
        <span>YOLO11 训练进度</span><span>Epoch ${Number(job.epoch || 0)} / ${Number(job.epochs)} (${pct}%)</span>
      </div>
      <div style="height:6px;border-radius:99px;background:rgba(255,255,255,.08);overflow:hidden;">
        <div style="height:100%;width:${pct}%;background:#2563eb;transition:width .35s ease;"></div>
      </div>
    </div>`;
  })() : '';

  const autoPackHtml = (job.status === 'completed' && job.auto_pack?.ok) ? `
    <div style="padding:8px 10px;border-radius:6px;background:rgba(34,197,94,.12);border:1px solid rgba(34,197,94,.35);font-size:11.5px;color:#86efac;line-height:1.5;">
      已自动拉回 best.onnx 成包并完成守护验收（模式：${job.auto_pack.judgement_mode === 'counting' ? '部件计数' : '瑕疵检出'}）。请核对下方规则与矩阵后直接点击批准发布。
    </div>` : (job.status === 'completed' && job.auto_pack && !job.auto_pack.ok) ? `
    <div style="padding:8px 10px;border-radius:6px;background:rgba(239,68,68,.12);border:1px solid rgba(239,68,68,.35);font-size:11.5px;color:#fca5a5;line-height:1.5;">
      自动成包异常：${escHtml(job.auto_pack.error || '未知错误')}。可在下方归档处下载 ONNX 手动导入。
    </div>` : '';

  const archiveLinks = (job.downloads || []).filter(kind => Object.hasOwn(maskflowDownloads, kind));
  const archiveDetailsHtml = archiveLinks.length ? `
    <details style="margin-top:2px;">
      <summary style="cursor:pointer;font-size:11px;color:var(--muted);">归档文件与高级详情 (${archiveLinks.length} 项可下载)</summary>
      <div style="display:flex;gap:6px;flex-wrap:wrap;margin-top:6px;">
        ${archiveLinks.map(kind => `<a class="btn btn-xs" href="/api/maskflow/jobs/${id}/download/${kind}">${maskflowDownloads[kind]}</a>`).join('')}
        ${job.project_id ? `<span style="font-size:11px;color:var(--muted);align-self:center;">MaskFlow 项目：${escHtml(job.project_name)}</span>` : ''}
      </div>
    </details>` : (job.project_id ? `<div style="font-size:11px;color:var(--muted);">MaskFlow 项目 · ${escHtml(job.project_name)} · ${job.sample_count} 张样图</div>` : '');

  return `
    <div style="display:flex;align-items:center;justify-content:space-between;gap:8px;flex-wrap:wrap;">
      <div style="display:flex;align-items:center;gap:6px;">
        ${isBusy ? '<span class="spinner"></span>' : ''}
        <strong style="font-size:12.5px;">深度学习闭环 #${id}${compact ? '' : ` · ${escHtml(job.model_code)}`}</strong>
      </div>
      <span class="tag ${tagCls}">${escHtml(maskflowJobStatus[job.status] || job.stage_label || job.status)}</span>
    </div>
    ${_mfStageStepperHtml(job)}
    <div style="color:var(--text-2);font-size:12px;line-height:1.5;">${escHtml(job.detail || '')}</div>
    ${_mfPromptChipsHtml(job)}
    ${pilotPreviewHtml}
    ${stopLossHtml}
    ${noTargetsHtml}
    ${trainBarHtml}
    ${autoPackHtml}
    ${readiness?.images ? `<div style="font-size:11.5px;color:var(--text-2);">数据集划分：训练 ${readiness.train} / 验证 ${readiness.val} / 测试 ${readiness.test}（总计 ${readiness.images} 张）</div>` : ''}
    ${notes.length ? `<ul style="margin:0;padding-left:16px;font-size:11.5px;color:var(--text-2);line-height:1.5;">${notes.map(n => `<li>${escHtml(n)}</li>`).join('')}</ul>` : ''}
    ${metric ? `<div style="font-size:11.5px;color:var(--text-2);">验证指标：${metric}</div>` : ''}
    <div style="display:flex;gap:6px;flex-wrap:wrap;align-items:center;">
      ${isPilotWait ? `<button type="button" class="btn btn-primary btn-xs" data-mf-confirm-pilot="${id}">满意，批量标注全部样图</button>` : ''}
      ${isPilotWait && !job.pilot_stop_loss ? `<button type="button" class="btn btn-xs" data-mf-ai-refine="${id}">让 AI 看图改写提示词</button>` : ''}
      ${job.project_id && reviewUrl ? `<a class="btn ${job.status === 'needs_review' || job.pilot_stop_loss ? 'btn-primary ' : ''}btn-xs" href="${escHtml(reviewUrl)}" target="_blank" rel="noopener noreferrer">${job.pilot_stop_loss ? '打开 MaskFlow 点选标注' : '打开 MaskFlow 复核'}</a>` : ''}
      ${job.can_add_samples ? `<button type="button" class="btn btn-xs" data-mf-samples="${id}">补传不同板件样图</button>` : ''}
      ${job.status === 'failed' || job.status === 'cancelled' ? `<button type="button" class="btn btn-xs" data-mf-retry="${id}">重试任务</button>` : ''}
    </div>
    ${archiveDetailsHtml}`;
}

function maskflowJobCard(job) {
  return `<article style="border:1px solid var(--border);border-radius:8px;padding:10px;display:grid;gap:8px;background:var(--bg);">
    ${_mfCardInnerHtml(job, false)}
  </article>`;
}

async function _mfBindActions(container, onRefresh) {
  if (container.dataset.mfBound === '1') return;
  container.dataset.mfBound = '1';

  let picker = document.getElementById('mf-global-sample-picker');
  if (!picker) {
    picker = document.createElement('input');
    picker.id = 'mf-global-sample-picker';
    picker.type = 'file';
    picker.hidden = true;
    picker.multiple = true;
    picker.accept = MASKFLOW_ACCEPT;
    document.body.appendChild(picker);
  }

  container.addEventListener('click', async event => {
    const confirmBtn = event.target.closest('[data-mf-confirm-pilot]');
    if (confirmBtn) {
      const jid = confirmBtn.dataset.mfConfirmPilot;
      confirmBtn.disabled = true;
      confirmBtn.textContent = '放行批量标注中...';
      try {
        await api(`/api/maskflow/jobs/${jid}/confirm_pilot`, { method: 'POST' });
        showToast('已确认试标效果，开始批量标注全部样图');
        if (onRefresh) await onRefresh();
      } catch (e) {
        showToast(e.message, 4500);
        confirmBtn.disabled = false;
        confirmBtn.textContent = '满意，批量标注全部样图';
      }
      return;
    }

    const aiRefineBtn = event.target.closest('[data-mf-ai-refine]');
    if (aiRefineBtn) {
      const jid = aiRefineBtn.dataset.mfAiRefine;
      if (typeof agSend === 'function') {
        agSend(`请用 Read 检查当前深度学习任务 #${jid} 的 SAM3 试标图（pilot_preview_local），判断有无漏标或误标，然后调用 refine_maskflow_pilot 优化英文提示词并重跑第 1 张试标图。`);
      } else {
        showToast('请在左侧质量智能体对话中让 AI 检查试标图并改写提示词', 4000);
      }
      return;
    }

    const samplesBtn = event.target.closest('[data-mf-samples]');
    if (samplesBtn) {
      picker.dataset.jobId = samplesBtn.dataset.mfSamples;
      picker._onRefresh = onRefresh;
      picker.click();
      return;
    }

    const retryBtn = event.target.closest('[data-mf-retry]');
    if (retryBtn) {
      const jid = retryBtn.dataset.mfRetry;
      retryBtn.disabled = true;
      try {
        await api(`/api/maskflow/jobs/${jid}/retry`, { method: 'POST' });
        showToast(`已重新提交训练任务 #${jid}`);
        if (onRefresh) await onRefresh();
      } catch (e) {
        showToast(e.message, 4500);
      } finally {
        retryBtn.disabled = false;
      }
    }
  });

  if (picker.dataset.mfChangeBound !== '1') {
    picker.dataset.mfChangeBound = '1';
    picker.addEventListener('change', async () => {
      if (!picker.files.length) return;
      const jid = picker.dataset.jobId;
      const body = new FormData();
      for (const file of picker.files) body.append('files', file);
      picker.value = '';
      try {
        await api(`/api/maskflow/jobs/${jid}/samples`, { method: 'POST', body });
        showToast('已补传样图，正在同步到 MaskFlow');
        if (typeof picker._onRefresh === 'function') await picker._onRefresh();
      } catch (e) {
        showToast(e.message, 4500);
      }
    });
  }
}

window.renderInlineMaskFlowCard = function renderInlineMaskFlowCard(proposal, hostEl) {
  if (!hostEl) return;
  const job = proposal?.training_job;
  if (!job) {
    hostEl.style.display = 'none';
    hostEl.innerHTML = '';
    return;
  }
  hostEl.style.display = 'block';
  hostEl.innerHTML = `
    <div style="border:1px solid rgba(59,130,246,.35);border-radius:9px;padding:11px;display:grid;gap:8px;background:var(--bg);">
      ${_mfCardInnerHtml(job, true)}
    </div>`;
  _mfBindActions(hostEl, async () => {
    if (proposal?.id && typeof openProposalArtifact === 'function') {
      await openProposalArtifact(proposal.id);
    }
    if (typeof refreshAll === 'function') refreshAll();
  });
};

function _extractDefaultChineseLabels(proposal) {
  const intent = (proposal?.input_intent || '').trim();
  if (!intent) return '';
  const cleaned = intent
    .replace(/^(请|帮我|检测|识别|看看|数一下|统计|检查|寻找|框出|只框|标注)/g, '')
    .replace(/(是否|有没有|漏件|缺件|缺失|错插|不良|缺陷|外观|每个.*)/g, '')
    .trim();
  return cleaned.slice(0, 60);
}

function openMaskFlowTraining(proposal = null) {
  const reference = proposal?.media_path && proposal.id;
  const spec = proposal?.inspection_spec || {};
  const hasBoxes = Array.isArray(proposal?.annotations) && proposal.annotations.length > 0;
  const defEngine = (hasBoxes && (spec.annotation_engine || 'ecc_transfer') === 'ecc_transfer') ? 'ecc_transfer' : 'sam3_pilot';
  const defCrop = spec.board_crop_mode || 'none';
  const defaultLabels = (Array.isArray(spec.target_labels) && spec.target_labels.length)
    ? spec.target_labels.join('、')
    : _extractDefaultChineseLabels(proposal);
  openModal(proposal ? `升级深度学习闭环 · ${proposal.model_code}` : '从样图训练深度学习模型', `
    <div id="mf-training-pane">
      <form id="mf-training-form">
        <div style="display:grid;grid-template-columns:1fr 1fr;gap:10px;">
          <div class="field"><label for="mf-training-code">料号</label>
            <input id="mf-training-code" name="model_code" required maxlength="100" value="${escHtml(proposal?.model_code || '')}"></div>
          <div class="field"><label for="mf-training-mode">检测形态</label>
            <select id="mf-training-mode" name="mode">
              <option value="detection">目标框检测（接插件 / 计数 / 防错插）</option>
              <option value="segmentation">轮廓分割（异形瑕疵 / 面积）</option>
            </select></div>
        </div>
        <div style="display:grid;grid-template-columns:1fr 1fr;gap:10px;">
          <div class="field"><label for="mf-training-engine">标注迁移引擎</label>
            <select id="mf-training-engine" name="annotation_engine">
              <option value="ecc_transfer" ${defEngine === 'ecc_transfer' ? 'selected' : ''} ${hasBoxes ? '' : 'disabled'}>复用画布框 + ECC 刚体迁移${hasBoxes ? ` (${proposal.annotations.length} 框)` : ' (需先在画布标框)'}</option>
              <option value="sam3_pilot" ${defEngine === 'sam3_pilot' ? 'selected' : ''}>SAM3 1 张试标校准 (通用散件/瑕疵)</option>
            </select></div>
          <div class="field"><label for="mf-training-crop">板件裁切模式</label>
            <select id="mf-training-crop" name="board_crop_mode">
              <option value="none" ${defCrop === 'none' ? 'selected' : ''}>整图模式（单板拍摄）</option>
              <option value="auto_split_3" ${defCrop === 'auto_split_3' ? 'selected' : ''}>三联板自动切单板（小目标放大 3 倍）</option>
            </select></div>
        </div>
        <div class="field">
          <label for="mf-training-labels">要检测的中文目标（ECC 模式可留空自动沿用画布框类别；SAM3 模式自动转英文词）</label>
          <textarea id="mf-training-labels" name="labels" rows="2" ${defEngine === 'sam3_pilot' ? 'required' : ''} placeholder="例如：白色接插件、黄色接插件、黑色蜂鸣器">${escHtml(defaultLabels)}</textarea>
        </div>
        ${reference ? `<label style="display:flex;align-items:center;gap:6px;margin-bottom:8px;font-size:12px;color:var(--text-2);cursor:pointer;">
          <input style="width:auto;" type="checkbox" name="proposal_id" value="${Number(reference)}" checked> 绑定当前提案 #${Number(reference)}（复用参考素材与检验规程，训完自动拉回成包验收）</label>` : ''}
        <label id="mf-pilot-opt-row" style="display:${defEngine === 'sam3_pilot' ? 'flex' : 'none'};align-items:center;gap:6px;margin-bottom:10px;font-size:12px;color:var(--text-2);cursor:pointer;">
          <input style="width:auto;" type="checkbox" name="pilot_first" value="true" checked> 先用 1 张样图试标校准（推荐，确认 SAM3 框准后再批量标注）
        </label>
        <div class="field"><label for="mf-training-files">补充样图或视频（可选；ECC 模式绑定视频将自动抽取多帧并切单板）</label>
          <input id="mf-training-files" name="files" type="file" accept="${MASKFLOW_ACCEPT}" multiple></div>
        <details style="margin-bottom:10px;">
          <summary style="cursor:pointer;color:var(--text-2);font-size:12px;">高级训练参数（默认小样本自动升至 80 轮以保证收敛）</summary>
          <div style="display:grid;grid-template-columns:1fr 1fr;gap:10px;margin-top:6px;">
            <div class="field"><label for="mf-training-epochs">训练轮数</label>
              <input id="mf-training-epochs" name="epochs" type="number" min="1" max="1000" value="50" required></div>
            <div class="field"><label for="mf-training-size">输入尺寸（像素）</label>
              <input id="mf-training-size" name="image_size" type="number" min="32" max="4096" value="640" required></div>
          </div>
        </details>
        <button class="btn btn-primary btn-sm" id="mf-training-start" type="submit" disabled>启动深度学习闭环</button>
        <div id="mf-config" role="status" style="margin-top:8px;font-size:12px;color:var(--text-2);"></div>
      </form>
      <div id="mf-training-jobs" style="display:grid;gap:8px;margin-top:14px;" aria-label="近期训练任务"></div>
    </div>`);

  const pane = document.getElementById('mf-training-pane');
  const form = pane.querySelector('#mf-training-form');
  const engSel = pane.querySelector('#mf-training-engine');
  const lblTa = pane.querySelector('#mf-training-labels');
  const pilotRow = pane.querySelector('#mf-pilot-opt-row');
  if (engSel) {
    engSel.addEventListener('change', () => {
      const isSam = engSel.value === 'sam3_pilot';
      if (pilotRow) pilotRow.style.display = isSam ? 'flex' : 'none';
      if (lblTa) lblTa.required = isSam;
    });
  }
  const start = pane.querySelector('#mf-training-start');
  const config = pane.querySelector('#mf-config');
  const jobs = pane.querySelector('#mf-training-jobs');
  let sending = false;
  let lastCards = '';
  let refreshVersion = 0;
  let timer;
  const visible = () => pane.isConnected && document.getElementById('modal-bg').classList.contains('open');

  async function refresh() {
    clearTimeout(timer);
    if (!visible()) return;
    const version = ++refreshVersion;
    try {
      const qs = proposal?.model_code ? `?model_code=${encodeURIComponent(proposal.model_code)}` : '';
      const data = await api(`/api/maskflow/jobs${qs}`);
      if (!visible() || version !== refreshVersion) return;
      start.disabled = sending || !data.configured;
      config.textContent = data.configured
        ? '流程：1 张试标校准 -> 复核补样 -> 自动训练 -> 自动拉回 ONNX 成包验收。'
        : '请在 Hub 启动环境配置 MASKFLOW_URL 和 MASKFLOW_API_TOKEN。';
      const cards = (data.jobs || []).map(maskflowJobCard).join('');
      if (lastCards !== cards) {
        jobs.innerHTML = cards;
        lastCards = cards;
      }
    } catch (error) {
      if (visible() && version === refreshVersion) config.textContent = error.message;
    } finally {
      if (visible() && version === refreshVersion) timer = setTimeout(refresh, 5000);
    }
  }

  _mfBindActions(jobs, refresh);

  form.addEventListener('submit', async event => {
    event.preventDefault();
    const body = new FormData(form);
    if (!form.elements.files.files.length) body.delete('files');
    if (!form.elements.pilot_first.checked) body.set('pilot_first', 'false');
    if (!body.has('files') && !body.has('proposal_id')) {
      showToast('请选择样图、视频或勾选绑定当前提案素材');
      return;
    }
    sending = true;
    start.disabled = true;
    start.textContent = '提交中...';
    try {
      const job = await api('/api/maskflow/jobs', { method: 'POST', body });
      form.elements.files.value = '';
      showToast(`已启动深度学习闭环 #${job.id}，正在执行试标校准`);
      if (proposal?.id && body.has('proposal_id')) {
        closeModal();
        if (typeof openProposalArtifact === 'function') await openProposalArtifact(proposal.id);
        if (typeof refreshAll === 'function') refreshAll();
        return;
      }
    } catch (error) {
      showToast(error.message, 4500);
    } finally {
      sending = false;
      start.textContent = '启动深度学习闭环';
      if (visible()) await refresh();
    }
  });

  refresh();
}
