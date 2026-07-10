/* leica-lab frontend — vanilla JS, no external resources. */
(() => {
  'use strict';

  // ------------------------------------------------------------------ state
  const state = {
    images: [],       // [{id, name, w, h, thumb, status: 'idle'|'processing'|'done', log, outStamp}]
    presets: [],      // [{id, name, created, thumb}]
    pmRefs: [],       // reference uploads for preset creation: [{id, name, thumb}]
    job: null,        // {id, ids, kind} while a batch job is running
    pollTimer: null,
    frame: false,     // [라이카 액자] toggle — affects download + lightbox preview
    lightboxId: null,
    sliderPos: 0.5,   // before/after divider position 0..1
  };

  const BADGE = { idle: '대기', processing: '처리중', done: '완료' };

  // ------------------------------------------------------------------ dom
  const $ = (sel) => document.querySelector(sel);
  const el = {
    btnAdd: $('#btn-add'),
    btnEnhance: $('#btn-enhance'),
    presetSelect: $('#preset-select'),
    btnApplyPreset: $('#btn-apply-preset'),
    btnManagePresets: $('#btn-manage-presets'),
    strength: $('#strength'),
    strengthVal: $('#strength-val'),
    frameCheck: $('#frame-check'),
    btnDownload: $('#btn-download'),
    progress: $('#progress'),
    progressFill: $('#progress-fill'),
    progressText: $('#progress-text'),
    empty: $('#empty'),
    grid: $('#grid'),
    dropOverlay: $('#drop-overlay'),
    lightbox: $('#lightbox'),
    lbName: $('#lb-name'),
    lbFrame: $('#lb-frame'),
    lbClose: $('#lb-close'),
    compare: $('#compare'),
    imgAfter: $('#img-after'),
    imgBefore: $('#img-before'),
    handle: $('#compare-handle'),
    lbLog: $('#lb-log'),
    lbLogPre: $('#lb-log-pre'),
    presetModal: $('#preset-modal'),
    pmClose: $('#pm-close'),
    pmDrop: $('#pm-drop'),
    pmRefs: $('#pm-refs'),
    pmName: $('#pm-name'),
    pmCreate: $('#pm-create'),
    pmList: $('#pm-list'),
    pmListEmpty: $('#pm-list-empty'),
    fileInput: $('#file-input'),
    pmFileInput: $('#pm-file-input'),
    toast: $('#toast'),
  };

  // ------------------------------------------------------------------ helpers
  async function api(path, opts = {}) {
    const res = await fetch(path, opts);
    if (!res.ok) {
      let detail = res.status + ' ' + res.statusText;
      try {
        const j = await res.json();
        if (j && j.detail) detail = String(j.detail);
      } catch (e) { /* non-JSON error body */ }
      throw new Error(detail);
    }
    return res.json();
  }

  function jsonReq(body) {
    return {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(body),
    };
  }

  const byId = (id) => state.images.find((i) => i.id === id);
  const strengthValue = () => Number(el.strength.value) / 100;
  const isPmOpen = () => !el.presetModal.classList.contains('hidden');
  const isLbOpen = () => !el.lightbox.classList.contains('hidden');

  let toastTimer = null;
  function toast(msg) {
    el.toast.textContent = msg;
    el.toast.classList.remove('hidden');
    clearTimeout(toastTimer);
    toastTimer = setTimeout(() => el.toast.classList.add('hidden'), 2600);
  }

  // ------------------------------------------------------------------ upload
  async function uploadFiles(fileList, target) {
    const files = Array.from(fileList).filter(
      (f) => /^image\/(jpeg|png)$/.test(f.type) || /\.(jpe?g|png)$/i.test(f.name)
    );
    if (!files.length) {
      toast('JPG/PNG 파일만 업로드할 수 있습니다');
      return;
    }
    const fd = new FormData();
    for (const f of files) fd.append('files', f);
    let list;
    try {
      list = await api('/api/upload', { method: 'POST', body: fd });
    } catch (err) {
      toast('업로드 실패: ' + err.message);
      return;
    }
    if (list.length < files.length) {
      toast((files.length - list.length) + '개 파일은 업로드하지 못했습니다');
    }
    if (target === 'refs') {
      for (const it of list) state.pmRefs.push(it);
      renderPmRefs();
    } else {
      for (const it of list) {
        state.images.push({ ...it, status: 'idle', log: null, outStamp: 0 });
      }
      renderGrid();
    }
  }

  // ------------------------------------------------------------------ grid
  function cardThumbUrl(img) {
    if (img.status === 'done') {
      return '/api/image/' + img.id + '?v=out_thumb&t=' + img.outStamp;
    }
    return img.thumb || '/api/image/' + img.id + '?v=thumb';
  }

  function renderGrid() {
    el.grid.textContent = '';
    el.empty.classList.toggle('hidden', state.images.length > 0);
    for (const img of state.images) {
      const card = document.createElement('div');
      card.className = 'card';
      card.dataset.id = img.id;

      const thumbWrap = document.createElement('div');
      thumbWrap.className = 'card-thumb';
      const t = document.createElement('img');
      t.src = cardThumbUrl(img);
      t.alt = img.name;
      t.loading = 'lazy';
      t.draggable = false;
      thumbWrap.appendChild(t);

      const meta = document.createElement('div');
      meta.className = 'card-meta';
      const name = document.createElement('span');
      name.className = 'card-name';
      name.textContent = img.name;
      name.title = img.name;
      const badge = document.createElement('span');
      badge.className = 'badge badge-' + img.status;
      badge.textContent = BADGE[img.status];
      meta.appendChild(name);
      meta.appendChild(badge);

      card.appendChild(thumbWrap);
      card.appendChild(meta);
      card.addEventListener('click', () => openLightbox(img.id));
      el.grid.appendChild(card);
    }
  }

  function updateCard(img) {
    const card = el.grid.querySelector('.card[data-id="' + img.id + '"]');
    if (!card) return;
    const badge = card.querySelector('.badge');
    badge.className = 'badge badge-' + img.status;
    badge.textContent = BADGE[img.status];
    const t = card.querySelector('.card-thumb img');
    const url = cardThumbUrl(img);
    if (t.getAttribute('src') !== url) t.src = url;
  }

  // ------------------------------------------------------------------ jobs
  function setBusy(busy) {
    el.btnEnhance.disabled = busy;
    el.btnApplyPreset.disabled = busy;
  }

  function showProgress(done, total) {
    el.progress.classList.remove('hidden');
    const pct = total ? Math.round((done / total) * 100) : 0;
    el.progressFill.style.width = pct + '%';
    el.progressText.textContent = done + ' / ' + total;
  }

  function hideProgress() {
    el.progress.classList.add('hidden');
  }

  let pollFails = 0;

  function startJob(jobId, ids, kind) {
    state.job = { id: jobId, ids, kind };
    pollFails = 0;
    for (const id of ids) {
      const img = byId(id);
      if (img) {
        img.status = 'processing';
        updateCard(img);
      }
    }
    setBusy(true);
    showProgress(0, ids.length);
    state.pollTimer = setInterval(pollJob, 700);
  }

  async function pollJob() {
    if (!state.job) return;
    let job;
    try {
      job = await api('/api/job/' + state.job.id);
      pollFails = 0;
    } catch (err) {
      // Transient poll failures (GPU load, sleep/wake) must not kill a running
      // batch's UI — only give up after several consecutive misses.
      pollFails++;
      if (pollFails >= 5) finishJob('작업 상태 조회 실패: ' + err.message);
      return;
    }
    showProgress(job.done, job.total);
    for (const r of job.results || []) {
      const img = byId(r.id);
      if (img && img.status !== 'done') {
        img.status = 'done';
        img.log = r.log || null;
        img.outStamp = Date.now();
        updateCard(img);
        if (state.lightboxId === img.id) refreshLightbox();
      }
    }
    if (job.status === 'done') finishJob(null);
    else if (job.status === 'error') finishJob(job.error || '처리 중 오류가 발생했습니다');
  }

  function finishJob(errMsg) {
    clearInterval(state.pollTimer);
    state.pollTimer = null;
    const ids = state.job ? state.job.ids : [];
    state.job = null;
    setBusy(false);
    for (const id of ids) {
      const img = byId(id);
      if (img && img.status === 'processing') {
        img.status = 'idle';
        updateCard(img);
      }
    }
    if (errMsg) {
      hideProgress();
      toast(errMsg);
    } else {
      setTimeout(hideProgress, 900);
      toast('처리 완료');
    }
  }

  // ------------------------------------------------------------------ enhance / preset apply
  el.btnEnhance.addEventListener('click', async () => {
    if (state.job) { toast('작업이 진행 중입니다'); return; }
    const ids = state.images.map((i) => i.id);
    if (!ids.length) { toast('사진을 먼저 추가하세요'); return; }
    const s = strengthValue();
    const body = {
      ids,
      options: { tone: 1.0, wb: 1.0, denoise: 1.0, skin_smooth: s, skin_tone: s },
    };
    try {
      const res = await api('/api/enhance', jsonReq(body));
      startJob(res.job_id, ids, 'enhance');
    } catch (err) {
      toast('자동 보정 시작 실패: ' + err.message);
    }
  });

  el.btnApplyPreset.addEventListener('click', async () => {
    if (state.job) { toast('작업이 진행 중입니다'); return; }
    const presetId = el.presetSelect.value;
    if (!presetId) { toast('프리셋을 선택하세요'); return; }
    const ids = state.images.map((i) => i.id);
    if (!ids.length) { toast('사진을 먼저 추가하세요'); return; }
    const body = { ids, preset_id: presetId, strength: strengthValue() };
    try {
      const res = await api('/api/preset/apply', jsonReq(body));
      startJob(res.job_id, ids, 'preset');
    } catch (err) {
      toast('프리셋 적용 시작 실패: ' + err.message);
    }
  });

  // ------------------------------------------------------------------ download
  el.btnDownload.addEventListener('click', async () => {
    const ids = state.images.map((i) => i.id);
    if (!ids.length) { toast('다운로드할 사진이 없습니다'); return; }
    // POST + blob: hundreds of ids would overflow a GET request line.
    el.btnDownload.disabled = true;
    try {
      const res = await fetch('/api/download', jsonReq({ ids, frame: state.frame }));
      if (!res.ok) throw new Error(res.status + ' ' + res.statusText);
      const blob = await res.blob();
      const url = URL.createObjectURL(blob);
      const a = document.createElement('a');
      a.href = url;
      a.download = 'leica-lab.zip';
      a.click();
      setTimeout(() => URL.revokeObjectURL(url), 10000);
    } catch (err) {
      toast('다운로드 실패: ' + err.message);
    } finally {
      el.btnDownload.disabled = false;
    }
  });

  // ------------------------------------------------------------------ frame toggle (header + lightbox, kept in sync)
  function setFrame(v) {
    state.frame = v;
    el.frameCheck.checked = v;
    el.lbFrame.checked = v;
    if (state.lightboxId) refreshLightbox();
  }
  el.frameCheck.addEventListener('change', () => setFrame(el.frameCheck.checked));
  el.lbFrame.addEventListener('change', () => setFrame(el.lbFrame.checked));

  // ------------------------------------------------------------------ lightbox
  function afterUrl(img) {
    if (state.frame) return '/api/image/' + img.id + '?v=framed&t=' + img.outStamp;
    if (img.status === 'done') return '/api/image/' + img.id + '?v=out&t=' + img.outStamp;
    return '/api/image/' + img.id + '?v=orig';
  }

  function openLightbox(id) {
    const img = byId(id);
    if (!img) return;
    state.lightboxId = id;
    el.lbName.textContent = img.name;
    el.lbFrame.checked = state.frame;
    setSliderPos(0.5);
    refreshLightbox();
    el.lightbox.classList.remove('hidden');
  }

  function refreshLightbox() {
    const img = byId(state.lightboxId);
    if (!img) return;
    el.imgBefore.src = '/api/image/' + img.id + '?v=orig';
    el.imgAfter.src = afterUrl(img);
    if (img.log) {
      el.lbLog.classList.remove('hidden');
      el.lbLogPre.textContent = JSON.stringify(img.log, null, 2);
    } else {
      el.lbLog.classList.add('hidden');
      el.lbLogPre.textContent = '';
    }
  }

  function closeLightbox() {
    state.lightboxId = null;
    el.lightbox.classList.add('hidden');
  }

  el.lbClose.addEventListener('click', closeLightbox);
  el.lightbox.addEventListener('click', (e) => {
    if (e.target === el.lightbox) closeLightbox();
  });

  // Before/after divider — pointer events cover mouse and touch.
  function setSliderPos(frac) {
    state.sliderPos = Math.min(1, Math.max(0, frac));
    const pct = (state.sliderPos * 100).toFixed(2);
    el.imgBefore.style.clipPath = 'inset(0 ' + (100 - Number(pct)).toFixed(2) + '% 0 0)';
    el.handle.style.left = pct + '%';
  }

  let dragging = false;
  function sliderFromEvent(e) {
    const rect = el.compare.getBoundingClientRect();
    if (rect.width > 0) setSliderPos((e.clientX - rect.left) / rect.width);
  }
  el.compare.addEventListener('pointerdown', (e) => {
    dragging = true;
    el.compare.setPointerCapture(e.pointerId);
    sliderFromEvent(e);
  });
  el.compare.addEventListener('pointermove', (e) => {
    if (dragging) sliderFromEvent(e);
  });
  el.compare.addEventListener('pointerup', () => { dragging = false; });
  el.compare.addEventListener('pointercancel', () => { dragging = false; });

  // ------------------------------------------------------------------ preset manager
  async function refreshPresets() {
    state.presets = await api('/api/presets');
    renderPresetSelect();
    renderPmList();
  }

  function renderPresetSelect() {
    const cur = el.presetSelect.value;
    el.presetSelect.textContent = '';
    const ph = document.createElement('option');
    ph.value = '';
    ph.textContent = '프리셋 선택';
    el.presetSelect.appendChild(ph);
    for (const p of state.presets) {
      const o = document.createElement('option');
      o.value = p.id;
      o.textContent = p.name;
      el.presetSelect.appendChild(o);
    }
    if (state.presets.some((p) => p.id === cur)) el.presetSelect.value = cur;
  }

  function renderPmList() {
    el.pmList.textContent = '';
    el.pmListEmpty.classList.toggle('hidden', state.presets.length > 0);
    for (const p of state.presets) {
      const li = document.createElement('li');
      const img = document.createElement('img');
      if (p.thumb) img.src = p.thumb;
      img.alt = '';
      img.draggable = false;
      const name = document.createElement('span');
      name.className = 'pm-name';
      name.textContent = p.name;
      name.title = p.name;
      const date = document.createElement('span');
      date.className = 'pm-date';
      date.textContent = (p.created || '').slice(0, 10);
      const del = document.createElement('button');
      del.type = 'button';
      del.className = 'danger';
      del.textContent = '삭제';
      del.addEventListener('click', async () => {
        try {
          await api('/api/preset/' + p.id, { method: 'DELETE' });
          await refreshPresets();
          toast('프리셋을 삭제했습니다');
        } catch (err) {
          toast('삭제 실패: ' + err.message);
        }
      });
      li.appendChild(img);
      li.appendChild(name);
      li.appendChild(date);
      li.appendChild(del);
      el.pmList.appendChild(li);
    }
  }

  function renderPmRefs() {
    el.pmRefs.textContent = '';
    for (const r of state.pmRefs) {
      const item = document.createElement('div');
      item.className = 'pm-ref';
      const img = document.createElement('img');
      img.src = r.thumb || '/api/image/' + r.id + '?v=thumb';
      img.alt = r.name;
      img.draggable = false;
      const rm = document.createElement('button');
      rm.type = 'button';
      rm.className = 'pm-ref-rm';
      rm.textContent = '×';
      rm.title = '제거';
      rm.addEventListener('click', () => {
        state.pmRefs = state.pmRefs.filter((x) => x.id !== r.id);
        renderPmRefs();
      });
      item.appendChild(img);
      item.appendChild(rm);
      el.pmRefs.appendChild(item);
    }
  }

  function openPresetModal() {
    el.presetModal.classList.remove('hidden');
    refreshPresets().catch((err) => toast('프리셋 목록 로딩 실패: ' + err.message));
  }
  function closePresetModal() {
    el.presetModal.classList.add('hidden');
  }

  el.btnManagePresets.addEventListener('click', openPresetModal);
  el.pmClose.addEventListener('click', closePresetModal);
  el.presetModal.addEventListener('click', (e) => {
    if (e.target === el.presetModal) closePresetModal();
  });

  el.pmCreate.addEventListener('click', async () => {
    const name = el.pmName.value.trim();
    if (!name) { toast('프리셋 이름을 입력하세요'); return; }
    if (!state.pmRefs.length) { toast('참조 사진을 추가하세요'); return; }
    el.pmCreate.disabled = true;
    try {
      await api('/api/preset/create', jsonReq({ name, ref_ids: state.pmRefs.map((r) => r.id) }));
      state.pmRefs = [];
      renderPmRefs();
      el.pmName.value = '';
      await refreshPresets();
      toast('프리셋을 만들었습니다');
    } catch (err) {
      toast('프리셋 생성 실패: ' + err.message);
    } finally {
      el.pmCreate.disabled = false;
    }
  });

  // ------------------------------------------------------------------ file pickers
  el.btnAdd.addEventListener('click', () => el.fileInput.click());
  el.fileInput.addEventListener('change', () => {
    if (el.fileInput.files.length) uploadFiles(el.fileInput.files, 'grid');
    el.fileInput.value = '';
  });
  el.pmDrop.addEventListener('click', () => el.pmFileInput.click());
  el.pmFileInput.addEventListener('change', () => {
    if (el.pmFileInput.files.length) uploadFiles(el.pmFileInput.files, 'refs');
    el.pmFileInput.value = '';
  });

  // ------------------------------------------------------------------ drag & drop (whole window; routed to refs while preset modal is open)
  let dragDepth = 0;
  function hasFiles(e) {
    return !!(e.dataTransfer && Array.from(e.dataTransfer.types || []).includes('Files'));
  }
  function hideDragUi() {
    el.dropOverlay.classList.add('hidden');
    el.pmDrop.classList.remove('drag');
  }
  window.addEventListener('dragenter', (e) => {
    if (!hasFiles(e)) return;
    e.preventDefault();
    dragDepth++;
    if (isPmOpen()) el.pmDrop.classList.add('drag');
    else el.dropOverlay.classList.remove('hidden');
  });
  window.addEventListener('dragover', (e) => {
    if (hasFiles(e)) e.preventDefault();
  });
  window.addEventListener('dragleave', (e) => {
    if (!hasFiles(e)) return;
    dragDepth = Math.max(0, dragDepth - 1);
    if (dragDepth === 0) hideDragUi();
  });
  window.addEventListener('drop', (e) => {
    if (!hasFiles(e)) return;
    e.preventDefault();
    dragDepth = 0;
    hideDragUi();
    uploadFiles(e.dataTransfer.files, isPmOpen() ? 'refs' : 'grid');
  });

  // ------------------------------------------------------------------ misc ui
  el.strength.addEventListener('input', () => {
    el.strengthVal.textContent = el.strength.value + '%';
  });

  document.addEventListener('keydown', (e) => {
    if (e.key !== 'Escape') return;
    if (isLbOpen()) closeLightbox();
    else if (isPmOpen()) closePresetModal();
  });

  // ------------------------------------------------------------------ init
  async function init() {
    el.strengthVal.textContent = el.strength.value + '%';
    try {
      const list = await api('/api/images');
      // has_out: previously enhanced photos must come back as 완료 after refresh,
      // or the grid/slider would silently show originals while download ships outputs.
      state.images = list.map((it) => ({
        ...it,
        status: it.has_out ? 'done' : 'idle',
        log: null,
        outStamp: it.has_out ? 1 : 0,
      }));
      renderGrid();
    } catch (err) {
      toast('이미지 목록 로딩 실패: ' + err.message);
    }
    try {
      await refreshPresets();
    } catch (err) {
      toast('프리셋 목록 로딩 실패: ' + err.message);
    }
  }

  init();
})();
