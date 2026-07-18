/* leica-lab frontend — vanilla JS, no external resources. */
(() => {
  'use strict';

  // ------------------------------------------------------------------ state
  const state = {
    images: [],       // [{id, name, w, h, thumb, status, log, outStamp, rating, flag, frame}]
    presets: [],      // [{id, name, created, thumb}]
    pmRefs: [],       // reference uploads for preset creation: [{id, name, thumb}]
    job: null,        // {id, ids, kind} while a batch job is running
    pollTimer: null,
    selected: new Set(),
    lastAnchor: null, // last clicked card id (shift-range anchor)
    filter: { flag: 'all', minRating: 0 },
    clipboard: null,  // {params, geom} copied from the adjust panel
    lightboxId: null,
    sliderPos: 0.5,   // before/after divider position 0..1
    beforeUrl: null,  // objectURL of the before-side preview blob (pending geometry)
    holdBefore: false,
    eyedrop: false,
    clip: false,      // clipping overlay on
    zoom: { s: 1, tx: 0, ty: 0 },
    crop: { active: false, rot90: 0, angle: 0, box: null, aspect: 'free', prevGeom: null },
    adjust: {         // manual adjust panel (lightbox)
      params: {},     // current slider values {key: -100..100}
      geom: null,     // {rot90, angle, crop:[x,y,w,h]|null} | null
      dirty: false,   // changed since last full-res apply (or server restore)
      hist: [],       // session undo stack of {params, geom}
      histIdx: -1,
      timer: null,    // preview debounce timer
      seq: 0,         // preview request sequence (stale responses dropped)
      url: null,      // objectURL of the last preview blob
      applying: false, // full-res apply in flight (blocks batch jobs, like state.job)
    },
  };

  const BADGE = { idle: '대기', processing: '처리중', done: '완료' };

  // ------------------------------------------------------------------ dom
  const $ = (sel) => document.querySelector(sel);
  const el = {
    btnAdd: $('#btn-add'),
    btnEnhance: $('#btn-enhance'),
    optTone: $('#opt-tone'),
    optWb: $('#opt-wb'),
    optDenoise: $('#opt-denoise'),
    optSkin: $('#opt-skin'),
    presetSelect: $('#preset-select'),
    btnApplyPreset: $('#btn-apply-preset'),
    btnManagePresets: $('#btn-manage-presets'),
    strength: $('#strength'),
    strengthVal: $('#strength-val'),
    strengthPreset: $('#strength-preset'),
    strengthPresetVal: $('#strength-preset-val'),
    frameCheck: $('#frame-check'),
    btnDownload: $('#btn-download'),
    btnSelectAll: $('#btn-select-all'),
    btnSelectNone: $('#btn-select-none'),
    selCount: $('#sel-count'),
    btnDelSelected: $('#btn-del-selected'),
    btnSyncSelected: $('#btn-sync-selected'),
    filterFlag: $('#filter-flag'),
    filterRating: $('#filter-rating'),
    progress: $('#progress'),
    progressFill: $('#progress-fill'),
    progressText: $('#progress-text'),
    empty: $('#empty'),
    grid: $('#grid'),
    dropOverlay: $('#drop-overlay'),
    lightbox: $('#lightbox'),
    lbName: $('#lb-name'),
    lbExif: $('#lb-exif'),
    lbFrame: $('#lb-frame'),
    lbClose: $('#lb-close'),
    lbPrev: $('#lb-prev'),
    lbNext: $('#lb-next'),
    lbStars: $('#lb-stars'),
    lbPick: $('#lb-pick'),
    lbReject: $('#lb-reject'),
    lbZoom: $('#lb-zoom'),
    lbEyedrop: $('#lb-eyedrop'),
    lbClip: $('#lb-clip'),
    lbCrop: $('#lb-crop'),
    cropBar: $('#crop-bar'),
    cropAspect: $('#crop-aspect'),
    cropRl: $('#crop-rl'),
    cropRr: $('#crop-rr'),
    cropAngle: $('#crop-angle'),
    cropAngleVal: $('#crop-angle-val'),
    cropReset: $('#crop-reset'),
    cropCancel: $('#crop-cancel'),
    cropOk: $('#crop-ok'),
    cropBox: $('#crop-box'),
    compare: $('#compare'),
    zoomWrap: $('#zoom-wrap'),
    imgAfter: $('#img-after'),
    imgBefore: $('#img-before'),
    clipOverlay: $('#clip-overlay'),
    handle: $('#compare-handle'),
    lbLog: $('#lb-log'),
    lbLogPre: $('#lb-log-pre'),
    histo: $('#histo'),
    adjSliders: $('#adjust-sliders'),
    adjCopy: $('#adj-copy'),
    adjPaste: $('#adj-paste'),
    adjReset: $('#adj-reset'),
    adjApply: $('#adj-apply'),
    presetModal: $('#preset-modal'),
    pmClose: $('#pm-close'),
    pmDrop: $('#pm-drop'),
    pmRefs: $('#pm-refs'),
    pmName: $('#pm-name'),
    pmCreate: $('#pm-create'),
    pmList: $('#pm-list'),
    pmListEmpty: $('#pm-list-empty'),
    exportModal: $('#export-modal'),
    exClose: $('#ex-close'),
    exTargetSel: $('#ex-target-sel'),
    exTargetAll: $('#ex-target-all'),
    exSelLabel: $('#ex-sel-label'),
    exAllLabel: $('#ex-all-label'),
    exQuality: $('#ex-quality'),
    exSize: $('#ex-size'),
    exFrame: $('#ex-frame'),
    exGo: $('#ex-go'),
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
  const enhanceStrength = () => Number(el.strength.value) / 100;
  const presetStrength = () => Number(el.strengthPreset.value) / 100;
  const isPmOpen = () => !el.presetModal.classList.contains('hidden');
  const isLbOpen = () => !el.lightbox.classList.contains('hidden');
  const isExOpen = () => !el.exportModal.classList.contains('hidden');

  const cloneGeom = (g) => (g ? JSON.parse(JSON.stringify(g)) : null);
  function geomIsIdentity(g) {
    return !g || (((g.rot90 | 0) % 4) === 0 && Math.abs(g.angle || 0) <= 1e-3 && !g.crop);
  }
  // Geometry sent to the render endpoints for the current view.
  function renderGeom() {
    if (state.crop.active) {
      return { rot90: state.crop.rot90, angle: state.crop.angle, crop: null };
    }
    return state.adjust.geom || {};
  }

  // Largest centered axis-aligned rect inside a w x h image rotated by deg
  // (mirror of engine inscribed_crop; normalized x, y, w, h).
  function inscribedCrop(w, h, deg) {
    const a = Math.abs(deg * Math.PI / 180);
    if (!w || !h || a < 1e-6) return { x: 0, y: 0, w: 1, h: 1 };
    const longer = Math.max(w, h), shorter = Math.min(w, h);
    const sinA = Math.sin(a), cosA = Math.cos(a);
    let wr, hr;
    if (shorter <= 2 * sinA * cosA * longer || Math.abs(sinA - cosA) < 1e-10) {
      const half = 0.5 * shorter;
      if (w >= h) { wr = half / sinA; hr = half / cosA; }
      else { wr = half / cosA; hr = half / sinA; }
    } else {
      const cos2a = cosA * cosA - sinA * sinA;
      wr = (w * cosA - h * sinA) / cos2a;
      hr = (h * cosA - w * sinA) / cos2a;
    }
    const nw = Math.min(1, wr / w), nh = Math.min(1, hr / h);
    return { x: 0.5 - nw / 2, y: 0.5 - nh / 2, w: nw, h: nh };
  }

  // Shrink a normalized box (on a cw x ch pixel canvas) to a pixel ratio, centered.
  function fitAspect(box, ratio, cw, ch) {
    if (!ratio) return { ...box };
    const pw = box.w * cw, ph = box.h * ch;
    let nw = pw, nh = pw / ratio;
    if (nh > ph) { nh = ph; nw = ph * ratio; }
    const cx = box.x + box.w / 2, cy = box.y + box.h / 2;
    return {
      x: Math.max(0, cx - (nw / cw) / 2),
      y: Math.max(0, cy - (nh / ch) / 2),
      w: nw / cw,
      h: nh / ch,
    };
  }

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
        state.images.push({
          ...it, status: 'idle', log: null, outStamp: 0,
          rating: 0, flag: '', frame: false,
        });
      }
      renderGrid();
    }
  }

  // ------------------------------------------------------------------ grid + filter + selection
  function visibleImages() {
    return state.images.filter((img) => {
      if (state.filter.flag === 'pick' && img.flag !== 'pick') return false;
      if (state.filter.flag === 'norej' && img.flag === 'reject') return false;
      if (state.filter.flag === 'reject' && img.flag !== 'reject') return false;
      if ((img.rating || 0) < state.filter.minRating) return false;
      return true;
    });
  }

  // Selection first; otherwise everything passing the filter.
  function targetIds() {
    const sel = [...state.selected].filter((id) => byId(id));
    return sel.length ? sel : visibleImages().map((i) => i.id);
  }

  function cardThumbUrl(img) {
    if (img.status === 'done') {
      return '/api/image/' + img.id + '?v=out_thumb&t=' + img.outStamp;
    }
    return img.thumb || '/api/image/' + img.id + '?v=thumb';
  }

  function cardSubHtml(img) {
    const bits = [];
    if (img.rating > 0) {
      bits.push('<span class="card-stars">' + '★'.repeat(img.rating) + '</span>');
    }
    if (img.flag === 'pick') bits.push('<span class="card-flag-pick">PICK</span>');
    if (img.flag === 'reject') bits.push('<span class="card-flag-reject">제외</span>');
    if (img.frame) bits.push('<span class="card-frame-ind">액자</span>');
    return bits.join('');
  }

  function renderGrid() {
    const visible = visibleImages();
    el.grid.textContent = '';
    el.empty.classList.toggle('hidden', state.images.length > 0);
    for (const img of visible) {
      const card = document.createElement('div');
      card.className = 'card' + (state.selected.has(img.id) ? ' selected' : '')
        + (img.flag === 'reject' ? ' flag-reject' : '');
      card.dataset.id = img.id;

      const check = document.createElement('span');
      check.className = 'card-check';
      check.title = '선택 (Shift: 범위, Ctrl: 추가)';
      check.textContent = state.selected.has(img.id) ? '✓' : '';
      check.addEventListener('click', (e) => {
        e.stopPropagation();
        toggleSelect(img.id);
        state.lastAnchor = img.id;
      });

      const del = document.createElement('button');
      del.type = 'button';
      del.className = 'card-del';
      del.textContent = '×';
      del.title = '삭제';
      del.addEventListener('click', (e) => {
        e.stopPropagation();
        deleteImages([img.id]);
      });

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

      const sub = document.createElement('div');
      sub.className = 'card-sub';
      sub.innerHTML = cardSubHtml(img);

      card.appendChild(check);
      card.appendChild(del);
      card.appendChild(thumbWrap);
      card.appendChild(meta);
      card.appendChild(sub);
      card.addEventListener('click', (e) => {
        if (e.shiftKey) {
          rangeSelect(img.id);
        } else if (e.ctrlKey || e.metaKey) {
          toggleSelect(img.id);
          state.lastAnchor = img.id;
        } else {
          openLightbox(img.id);
        }
      });
      el.grid.appendChild(card);
    }
    updateSelbar();
  }

  function updateCard(img) {
    const card = el.grid.querySelector('.card[data-id="' + img.id + '"]');
    if (!card) return;
    card.classList.toggle('selected', state.selected.has(img.id));
    card.classList.toggle('flag-reject', img.flag === 'reject');
    card.querySelector('.card-check').textContent = state.selected.has(img.id) ? '✓' : '';
    const badge = card.querySelector('.badge');
    badge.className = 'badge badge-' + img.status;
    badge.textContent = BADGE[img.status];
    card.querySelector('.card-sub').innerHTML = cardSubHtml(img);
    const t = card.querySelector('.card-thumb img');
    const url = cardThumbUrl(img);
    if (t.getAttribute('src') !== url) t.src = url;
  }

  function toggleSelect(id) {
    if (state.selected.has(id)) state.selected.delete(id);
    else state.selected.add(id);
    const img = byId(id);
    if (img) updateCard(img);
    updateSelbar();
  }

  function rangeSelect(id) {
    const visible = visibleImages().map((i) => i.id);
    const a = visible.indexOf(state.lastAnchor);
    const b = visible.indexOf(id);
    if (a === -1 || b === -1) {
      toggleSelect(id);
      state.lastAnchor = id;
      return;
    }
    const [lo, hi] = a < b ? [a, b] : [b, a];
    for (let i = lo; i <= hi; i++) state.selected.add(visible[i]);
    renderGrid();
  }

  function clearSelection() {
    state.selected.clear();
    state.lastAnchor = null;
    renderGrid();
  }

  function updateSelbar() {
    const n = [...state.selected].filter((id) => byId(id)).length;
    el.selCount.textContent = n ? n + '장 선택' : '';
    el.btnSelectNone.classList.toggle('hidden', n === 0);
    el.btnDelSelected.classList.toggle('hidden', n === 0);
    el.btnSyncSelected.classList.toggle('hidden', n === 0 || !state.clipboard);
  }

  el.btnSelectAll.addEventListener('click', () => {
    for (const img of visibleImages()) state.selected.add(img.id);
    renderGrid();
  });
  el.btnSelectNone.addEventListener('click', clearSelection);
  el.filterFlag.addEventListener('change', () => {
    state.filter.flag = el.filterFlag.value;
    renderGrid();
  });
  el.filterRating.addEventListener('change', () => {
    state.filter.minRating = Number(el.filterRating.value);
    renderGrid();
  });

  // ------------------------------------------------------------------ delete
  async function deleteImages(ids) {
    ids = ids.filter((id) => byId(id));
    if (!ids.length) return;
    if (state.job) { toast('작업이 진행 중입니다'); return; }
    const label = ids.length === 1 ? '이 사진을' : ids.length + '장을';
    if (!window.confirm(label + ' 삭제할까요? 보정 결과도 함께 삭제됩니다.')) return;
    let fails = 0;
    for (const id of ids) {
      try {
        await api('/api/image/' + id, { method: 'DELETE' });
        state.images = state.images.filter((i) => i.id !== id);
        state.selected.delete(id);
        if (state.lightboxId === id) closeLightbox();
      } catch (err) {
        fails++;
      }
    }
    renderGrid();
    toast(fails ? fails + '장 삭제 실패' : '삭제했습니다');
  }

  el.btnDelSelected.addEventListener('click', () => {
    deleteImages([...state.selected]);
  });

  // ------------------------------------------------------------------ rating / flag / frame meta
  async function setMeta(id, patch) {
    const img = byId(id);
    if (!img) return;
    try {
      const entry = await api('/api/image/' + id + '/meta', jsonReq(patch));
      img.rating = entry.rating;
      img.flag = entry.flag;
      img.frame = entry.frame;
    } catch (err) {
      toast('저장 실패: ' + err.message);
      return;
    }
    updateCard(img);
    if (state.lightboxId === id) updateLbMeta(img);
  }

  function updateLbMeta(img) {
    const stars = el.lbStars.querySelectorAll('button');
    stars.forEach((b, i) => b.classList.toggle('on', i < (img.rating || 0)));
    el.lbPick.classList.toggle('on', img.flag === 'pick');
    el.lbReject.classList.toggle('on', img.flag === 'reject');
    el.lbFrame.checked = !!img.frame;
  }

  function buildStars() {
    for (let i = 1; i <= 5; i++) {
      const b = document.createElement('button');
      b.type = 'button';
      b.textContent = '★';
      b.title = '별점 ' + i;
      b.addEventListener('click', () => {
        const img = byId(state.lightboxId);
        if (!img) return;
        setMeta(img.id, { rating: img.rating === i ? 0 : i });
      });
      el.lbStars.appendChild(b);
    }
  }

  el.lbPick.addEventListener('click', () => {
    const img = byId(state.lightboxId);
    if (img) setMeta(img.id, { flag: img.flag === 'pick' ? '' : 'pick' });
  });
  el.lbReject.addEventListener('click', () => {
    const img = byId(state.lightboxId);
    if (img) setMeta(img.id, { flag: img.flag === 'reject' ? '' : 'reject' });
  });

  // ------------------------------------------------------------------ jobs
  function setBusy(busy) {
    el.btnEnhance.disabled = busy;
    el.btnApplyPreset.disabled = busy;
    el.btnSyncSelected.disabled = busy;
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
        if (state.lightboxId === img.id) {
          // The job's new output replaced the adjust base (server cleared the
          // stored slider values + geometry) — the panel must reset with it.
          dropPreview();
          resetAdjustLocal();
          refreshLightbox();
          refreshBefore();
        }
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
    if (state.job || state.adjust.applying) { toast('작업이 진행 중입니다'); return; }
    const ids = targetIds();
    if (!ids.length) { toast('사진을 먼저 추가하세요'); return; }
    const s = enhanceStrength();
    const body = {
      ids,
      options: {
        tone: el.optTone.checked ? s : 0,
        wb: el.optWb.checked ? s : 0,
        denoise: el.optDenoise.checked ? s : 0,
        skin_smooth: el.optSkin.checked ? s * 0.5 : 0,
        skin_tone: el.optSkin.checked ? s * 0.5 : 0,
      },
    };
    try {
      const res = await api('/api/enhance', jsonReq(body));
      startJob(res.job_id, ids, 'enhance');
    } catch (err) {
      toast('자동 보정 시작 실패: ' + err.message);
    }
  });

  el.btnApplyPreset.addEventListener('click', async () => {
    if (state.job || state.adjust.applying) { toast('작업이 진행 중입니다'); return; }
    const presetId = el.presetSelect.value;
    if (!presetId) { toast('프리셋을 선택하세요'); return; }
    const ids = targetIds();
    if (!ids.length) { toast('사진을 먼저 추가하세요'); return; }
    const body = { ids, preset_id: presetId, strength: presetStrength() };
    try {
      const res = await api('/api/preset/apply', jsonReq(body));
      startJob(res.job_id, ids, 'preset');
    } catch (err) {
      toast('프리셋 적용 시작 실패: ' + err.message);
    }
  });

  // ------------------------------------------------------------------ sync (paste to selection)
  el.btnSyncSelected.addEventListener('click', async () => {
    if (!state.clipboard) { toast('먼저 수동 보정에서 [복사]하세요'); return; }
    if (state.job || state.adjust.applying) { toast('작업이 진행 중입니다'); return; }
    const ids = [...state.selected].filter((id) => byId(id));
    if (!ids.length) { toast('사진을 선택하세요'); return; }
    state.adjust.applying = true;
    setBusy(true);
    showProgress(0, ids.length);
    let done = 0, fails = 0;
    for (const id of ids) {
      try {
        await api('/api/adjust/apply', jsonReq({
          id,
          params: state.clipboard.params,
          geom: state.clipboard.geom || {},
        }));
        const img = byId(id);
        if (img) {
          img.status = 'done';
          img.outStamp = Date.now();
          updateCard(img);
        }
      } catch (err) {
        fails++;
      }
      showProgress(++done, ids.length);
    }
    state.adjust.applying = false;
    setBusy(false);
    setTimeout(hideProgress, 900);
    toast(fails ? '동기화 완료 (' + fails + '장 실패)' : ids.length + '장에 보정을 적용했습니다');
  });

  // ------------------------------------------------------------------ export modal / download
  function openExportModal() {
    if (!state.images.length) { toast('다운로드할 사진이 없습니다'); return; }
    const sel = [...state.selected].filter((id) => byId(id));
    const all = visibleImages();
    el.exSelLabel.textContent = '선택한 사진 (' + sel.length + '장)';
    el.exAllLabel.textContent = '전체 (' + all.length + '장)';
    el.exTargetSel.disabled = sel.length === 0;
    if (sel.length) el.exTargetSel.checked = true;
    else el.exTargetAll.checked = true;
    el.exFrame.value = el.frameCheck.checked ? 'all' : 'none';
    el.exportModal.classList.remove('hidden');
  }
  function closeExportModal() {
    el.exportModal.classList.add('hidden');
  }
  el.btnDownload.addEventListener('click', openExportModal);
  el.exClose.addEventListener('click', closeExportModal);
  el.exportModal.addEventListener('click', (e) => {
    if (e.target === el.exportModal) closeExportModal();
  });

  el.exGo.addEventListener('click', async () => {
    const useSel = el.exTargetSel.checked && !el.exTargetSel.disabled;
    const ids = useSel
      ? [...state.selected].filter((id) => byId(id))
      : visibleImages().map((i) => i.id);
    if (!ids.length) { toast('다운로드할 사진이 없습니다'); return; }
    const frameMode = el.exFrame.value;
    const items = ids.map((id) => ({
      id,
      frame: frameMode === 'all' ? true
        : frameMode === 'per' ? !!(byId(id) || {}).frame
        : false,
    }));
    const body = {
      items,
      quality: Number(el.exQuality.value),
      max_side: Number(el.exSize.value),
    };
    // POST + blob: hundreds of ids would overflow a GET request line.
    el.exGo.disabled = true;
    try {
      const res = await fetch('/api/download', jsonReq(body));
      if (!res.ok) throw new Error(res.status + ' ' + res.statusText);
      const blob = await res.blob();
      const url = URL.createObjectURL(blob);
      const a = document.createElement('a');
      a.href = url;
      a.download = 'leica-lab.zip';
      a.click();
      setTimeout(() => URL.revokeObjectURL(url), 10000);
      closeExportModal();
    } catch (err) {
      toast('다운로드 실패: ' + err.message);
    } finally {
      el.exGo.disabled = false;
    }
  });

  // ------------------------------------------------------------------ lightbox
  function afterUrl(img) {
    if (img.frame) return '/api/image/' + img.id + '?v=framed&t=' + img.outStamp;
    if (img.status === 'done') return '/api/image/' + img.id + '?v=out&t=' + img.outStamp;
    return '/api/image/' + img.id + '?v=orig';
  }

  function openLightbox(id) {
    const img = byId(id);
    if (!img) return;
    if (state.crop.active) exitCrop();
    eyedropOff();
    setClip(false);
    resetZoom();
    state.lightboxId = id;
    el.lbName.textContent = img.name;
    el.lbExif.textContent = '';
    updateLbMeta(img);
    setSliderPos(0.5);
    dropPreview();
    dropBeforeUrl();
    resetAdjustLocal();
    refreshLightbox();
    el.imgBefore.src = '/api/image/' + img.id + '?v=orig';
    el.lightbox.classList.remove('hidden');
    loadExif(id);
    // Restore previously applied state (absolute wrt the adjust base).
    api('/api/adjust/' + id)
      .then((r) => {
        if (state.lightboxId !== id || !r) return;
        if (r.params) setAdjustSliders(r.params);
        state.adjust.geom = r.geom || null;
        state.adjust.dirty = false;
        state.adjust.hist = [];
        state.adjust.histIdx = -1;
        pushHist();
        refreshBefore();
      })
      .catch(() => { /* panel simply starts at zero */ });
  }

  async function loadExif(id) {
    try {
      const ex = await api('/api/exif/' + id);
      if (state.lightboxId !== id) return;
      const parts = [ex.camera, ex.lens, ex.focal, ex.aperture, ex.shutter, ex.iso, ex.dt]
        .filter(Boolean);
      el.lbExif.textContent = parts.join(' · ');
    } catch (err) { /* EXIF is optional */ }
  }

  function refreshLightbox() {
    const img = byId(state.lightboxId);
    if (!img) return;
    el.imgAfter.src = afterUrl(img);
    if (img.log) {
      el.lbLog.classList.remove('hidden');
      el.lbLogPre.textContent = JSON.stringify(img.log, null, 2);
    } else {
      el.lbLog.classList.add('hidden');
      el.lbLogPre.textContent = '';
    }
  }

  // Before side: plain original normally; geometry-matched when a crop/rotation
  // exists (otherwise the compare slider shows two different framings).
  async function refreshBefore() {
    const img = byId(state.lightboxId);
    if (!img || state.crop.active) return;
    const g = state.adjust.geom;
    if (geomIsIdentity(g)) {
      dropBeforeUrl();
      el.imgBefore.src = '/api/image/' + img.id + '?v=orig';
      return;
    }
    if (!state.adjust.dirty) {
      dropBeforeUrl();
      el.imgBefore.src = '/api/image/' + img.id + '?v=orig_geom&t=' + img.outStamp;
      return;
    }
    try {
      const res = await fetch('/api/adjust/preview',
        jsonReq({ id: img.id, params: {}, geom: g, source: 'orig' }));
      if (!res.ok) return;
      const blob = await res.blob();
      if (state.lightboxId !== img.id) return;
      dropBeforeUrl();
      state.beforeUrl = URL.createObjectURL(blob);
      el.imgBefore.src = state.beforeUrl;
    } catch (err) { /* keep the previous before image */ }
  }

  function dropBeforeUrl() {
    if (state.beforeUrl) {
      URL.revokeObjectURL(state.beforeUrl);
      state.beforeUrl = null;
    }
  }

  function closeLightbox() {
    if (state.crop.active) exitCrop();
    eyedropOff();
    setClip(false);
    resetZoom();
    state.lightboxId = null;
    dropPreview();
    dropBeforeUrl();
    el.lightbox.classList.add('hidden');
  }

  el.lbClose.addEventListener('click', closeLightbox);
  el.lightbox.addEventListener('click', (e) => {
    if (e.target === el.lightbox) closeLightbox();
  });

  function navLightbox(dir) {
    const visible = visibleImages().map((i) => i.id);
    const idx = visible.indexOf(state.lightboxId);
    if (idx === -1) return;
    const next = visible[idx + dir];
    if (next) openLightbox(next);
  }
  el.lbPrev.addEventListener('click', () => navLightbox(-1));
  el.lbNext.addEventListener('click', () => navLightbox(1));

  el.lbFrame.addEventListener('change', () => {
    const img = byId(state.lightboxId);
    if (!img) return;
    setMeta(img.id, { frame: el.lbFrame.checked }).then(() => {
      // refreshLightbox replaces the after image, so an in-flight/pending
      // preview must be dropped (or it would overwrite the framed view);
      // unframing with unapplied sliders must re-render the preview instead.
      dropPreview();
      refreshLightbox();
      if (!el.lbFrame.checked && hasPendingAdjust()) schedulePreview();
    });
  });

  function hasPendingAdjust() {
    return ADJUST_KEYS.some((k) => state.adjust.params[k])
      || !geomIsIdentity(state.adjust.geom);
  }

  // ------------------------------------------------------------------ before/after divider + zoom + pan
  function setSliderPos(frac) {
    state.sliderPos = Math.min(1, Math.max(0, frac));
    const pct = (state.sliderPos * 100).toFixed(2);
    el.imgBefore.style.clipPath = 'inset(0 ' + (100 - Number(pct)).toFixed(2) + '% 0 0)';
    el.handle.style.left = pct + '%';
  }

  function applyZoom() {
    const z = state.zoom;
    el.zoomWrap.style.transform =
      'translate(' + z.tx + 'px, ' + z.ty + 'px) scale(' + z.s + ')';
    const zoomed = z.s > 1.001;
    el.compare.classList.toggle('zoomed', zoomed);
    el.lbZoom.classList.toggle('hidden', !zoomed);
    el.lbZoom.textContent = Math.round(z.s * 100) + '%';
  }

  function resetZoom() {
    state.zoom = { s: 1, tx: 0, ty: 0 };
    applyZoom();
  }

  function clampPan() {
    const z = state.zoom;
    const cw = el.compare.clientWidth, chh = el.compare.clientHeight;
    const ww = el.zoomWrap.offsetWidth * z.s, wh = el.zoomWrap.offsetHeight * z.s;
    z.tx = Math.min(0, Math.max(cw - ww, z.tx));
    z.ty = Math.min(0, Math.max(chh - wh, z.ty));
    if (ww <= cw) z.tx = (cw - ww) / 2;
    if (wh <= chh) z.ty = 0;
  }

  el.compare.addEventListener('wheel', (e) => {
    if (state.crop.active || !state.lightboxId) return;
    e.preventDefault();
    const z = state.zoom;
    const rect = el.compare.getBoundingClientRect();
    const mx = e.clientX - rect.left, my = e.clientY - rect.top;
    const factor = e.deltaY < 0 ? 1.25 : 0.8;
    const ns = Math.min(8, Math.max(1, z.s * factor));
    if (ns === z.s) return;
    const px = (mx - z.tx) / z.s, py = (my - z.ty) / z.s;
    z.s = ns;
    z.tx = mx - px * ns;
    z.ty = my - py * ns;
    if (ns <= 1.001) { z.s = 1; z.tx = 0; z.ty = 0; }
    else clampPan();
    applyZoom();
  }, { passive: false });

  el.compare.addEventListener('dblclick', (e) => {
    if (state.crop.active) return;
    const z = state.zoom;
    if (z.s > 1.001) { resetZoom(); return; }
    // Zoom to 100% pixels (or at least 2x) around the cursor.
    const iw = el.imgAfter.naturalWidth;
    const c = contentRect();
    const target = Math.max(2, iw && c ? iw / c.w : 2);
    const rect = el.compare.getBoundingClientRect();
    const mx = e.clientX - rect.left, my = e.clientY - rect.top;
    z.s = Math.min(8, target);
    z.tx = mx - mx * z.s;
    z.ty = my - my * z.s;
    clampPan();
    applyZoom();
  });

  // Displayed content rect of the after image, relative to #compare (the imgs
  // are object-fit: contain, so the element box can be larger than the pixels).
  function contentRect() {
    const iw = el.imgAfter.naturalWidth, ih = el.imgAfter.naturalHeight;
    if (!iw || !ih) return null;
    const r = el.imgAfter.getBoundingClientRect();
    const cr = el.compare.getBoundingClientRect();
    const scale = Math.min(r.width / iw, r.height / ih);
    const w = iw * scale, h = ih * scale;
    return {
      x: r.left - cr.left + (r.width - w) / 2,
      y: r.top - cr.top + (r.height - h) / 2,
      w, h,
    };
  }

  let dragging = false;
  let panStart = null;
  function sliderFromEvent(e) {
    const rect = el.compare.getBoundingClientRect();
    if (rect.width > 0) setSliderPos((e.clientX - rect.left) / rect.width);
  }
  el.compare.addEventListener('pointerdown', (e) => {
    if (state.crop.active || state.eyedrop) return;
    if (state.zoom.s > 1.001) {
      panStart = { x: e.clientX, y: e.clientY, tx: state.zoom.tx, ty: state.zoom.ty };
      el.compare.setPointerCapture(e.pointerId);
      return;
    }
    dragging = true;
    el.compare.setPointerCapture(e.pointerId);
    sliderFromEvent(e);
  });
  el.compare.addEventListener('pointermove', (e) => {
    if (panStart) {
      state.zoom.tx = panStart.tx + (e.clientX - panStart.x);
      state.zoom.ty = panStart.ty + (e.clientY - panStart.y);
      clampPan();
      applyZoom();
      return;
    }
    if (dragging) sliderFromEvent(e);
  });
  el.compare.addEventListener('pointerup', () => { dragging = false; panStart = null; });
  el.compare.addEventListener('pointercancel', () => { dragging = false; panStart = null; });

  // ------------------------------------------------------------------ WB eyedropper
  function eyedropOff() {
    state.eyedrop = false;
    el.lbEyedrop.classList.remove('on');
    el.compare.classList.remove('eyedrop');
  }
  el.lbEyedrop.addEventListener('click', () => {
    if (state.crop.active) return;
    state.eyedrop = !state.eyedrop;
    el.lbEyedrop.classList.toggle('on', state.eyedrop);
    el.compare.classList.toggle('eyedrop', state.eyedrop);
    if (state.eyedrop) toast('중립(회색)이어야 하는 지점을 클릭하세요');
  });

  el.compare.addEventListener('click', async (e) => {
    if (!state.eyedrop || !state.lightboxId) return;
    const c = contentRect();
    if (!c) return;
    const cr = el.compare.getBoundingClientRect();
    // Undo the zoom transform to land on content coordinates.
    const z = state.zoom;
    const lx = (e.clientX - cr.left - z.tx) / z.s;
    const ly = (e.clientY - cr.top - z.ty) / z.s;
    const nx = (lx - c.x) / c.w, ny = (ly - c.y) / c.h;
    if (nx < 0 || nx > 1 || ny < 0 || ny > 1) return;
    try {
      const r = await api('/api/adjust/wb_sample', jsonReq({
        id: state.lightboxId, x: nx, y: ny, geom: renderGeom(),
      }));
      setParam('temp', r.temp);
      setParam('tint', r.tint);
      state.adjust.dirty = true;
      pushHist();
      schedulePreview();
      toast('색온도 ' + r.temp + ' · 색조 ' + r.tint);
    } catch (err) {
      toast('스포이드 실패: ' + err.message);
    }
    eyedropOff();
  });

  // ------------------------------------------------------------------ histogram + clipping overlay
  function grabAfterPixels(maxW) {
    const iw = el.imgAfter.naturalWidth, ih = el.imgAfter.naturalHeight;
    if (!iw || !ih) return null;
    const scale = Math.min(1, maxW / iw);
    const w = Math.max(1, Math.round(iw * scale));
    const h = Math.max(1, Math.round(ih * scale));
    const off = document.createElement('canvas');
    off.width = w;
    off.height = h;
    const ctx = off.getContext('2d', { willReadFrequently: true });
    ctx.drawImage(el.imgAfter, 0, 0, w, h);
    try {
      return { data: ctx.getImageData(0, 0, w, h), w, h };
    } catch (err) {
      return null; // tainted canvas cannot happen same-origin, but stay safe
    }
  }

  function updateHisto() {
    const grab = grabAfterPixels(320);
    const ctx = el.histo.getContext('2d');
    const W = el.histo.width, H = el.histo.height;
    ctx.clearRect(0, 0, W, H);
    if (!grab) return;
    const d = grab.data.data;
    const BINS = 64;
    const bins = new Array(BINS).fill(0);
    let shadowClip = 0, highClip = 0, total = 0;
    for (let i = 0; i < d.length; i += 4) {
      const r = d[i], g = d[i + 1], b = d[i + 2];
      const y = 0.299 * r + 0.587 * g + 0.114 * b;
      bins[Math.min(BINS - 1, (y / 256 * BINS) | 0)]++;
      if (r >= 250 && g >= 250 && b >= 250) highClip++;
      else if (r <= 4 && g <= 4 && b <= 4) shadowClip++;
      total++;
    }
    const max = Math.max(...bins) || 1;
    ctx.fillStyle = '#555';
    const bw = W / BINS;
    for (let i = 0; i < BINS; i++) {
      const bh = Math.round((bins[i] / max) * (H - 8));
      ctx.fillRect(i * bw, H - bh, Math.ceil(bw) - 1, bh);
    }
    // Clip indicators: left-bottom = crushed blacks, right-top = blown whites.
    if (shadowClip / total > 0.003) {
      ctx.fillStyle = '#4a78ff';
      ctx.fillRect(2, H - 8, 6, 6);
    }
    if (highClip / total > 0.003) {
      ctx.fillStyle = '#e20612';
      ctx.fillRect(W - 8, 2, 6, 6);
    }
  }

  function setClip(on) {
    state.clip = on;
    el.lbClip.classList.toggle('on', on);
    el.clipOverlay.classList.toggle('hidden', !on);
    if (on) drawClipOverlay();
  }
  el.lbClip.addEventListener('click', () => setClip(!state.clip));

  function drawClipOverlay() {
    const wrap = el.zoomWrap;
    const cw = wrap.clientWidth, chh = wrap.clientHeight;
    if (!cw || !chh) return;
    el.clipOverlay.width = cw;
    el.clipOverlay.height = chh;
    const ctx = el.clipOverlay.getContext('2d');
    ctx.clearRect(0, 0, cw, chh);
    const iw = el.imgAfter.naturalWidth, ih = el.imgAfter.naturalHeight;
    if (!iw || !ih) return;
    // Content rect of the after img inside the wrap (contain fit).
    const r = el.imgAfter.getBoundingClientRect();
    const wr = wrap.getBoundingClientRect();
    const scale = Math.min(r.width / iw, r.height / ih) / (state.zoom.s || 1);
    const w = iw * scale, h = ih * scale;
    const dx = (r.left - wr.left) / (state.zoom.s || 1) + ((r.width / (state.zoom.s || 1)) - w) / 2;
    const dy = (r.top - wr.top) / (state.zoom.s || 1) + ((r.height / (state.zoom.s || 1)) - h) / 2;
    const off = document.createElement('canvas');
    const ow = Math.max(1, Math.round(w)), oh = Math.max(1, Math.round(h));
    off.width = ow;
    off.height = oh;
    const octx = off.getContext('2d', { willReadFrequently: true });
    octx.drawImage(el.imgAfter, 0, 0, ow, oh);
    let src;
    try {
      src = octx.getImageData(0, 0, ow, oh);
    } catch (err) {
      return;
    }
    const marks = octx.createImageData(ow, oh);
    const sd = src.data, md = marks.data;
    for (let i = 0; i < sd.length; i += 4) {
      const rr = sd[i], gg = sd[i + 1], bb = sd[i + 2];
      if (rr >= 250 && gg >= 250 && bb >= 250) {
        md[i] = 226; md[i + 1] = 6; md[i + 2] = 18; md[i + 3] = 255;
      } else if (rr <= 4 && gg <= 4 && bb <= 4) {
        md[i] = 74; md[i + 1] = 120; md[i + 2] = 255; md[i + 3] = 255;
      }
    }
    octx.putImageData(marks, 0, 0);
    ctx.drawImage(off, Math.round(dx), Math.round(dy));
  }

  el.imgAfter.addEventListener('load', () => {
    updateHisto();
    if (state.clip) drawClipOverlay();
    if (state.crop.active) layoutCropBox();
  });

  // ------------------------------------------------------------------ manual adjust panel
  const ADJUST_GROUPS = [
    { title: 'Light', items: [
      { key: 'exposure', label: '노출' },
      { key: 'contrast', label: '대비' },
      { key: 'highlights', label: '하이라이트' },
      { key: 'shadows', label: '섀도우' },
      { key: 'whites', label: '흰색 계열' },
      { key: 'blacks', label: '검정 계열' },
    ] },
    { title: 'Color', items: [
      { key: 'temp', label: '색온도' },
      { key: 'tint', label: '색조' },
      { key: 'vibrance', label: '생동감' },
      { key: 'saturation', label: '채도' },
    ] },
    { title: 'Finish', items: [
      { key: 'sharpen', label: '샤픈', min: 0 },
      { key: 'grain', label: '그레인', min: 0 },
      { key: 'vignette', label: '비네트' },
    ] },
  ];
  const ADJUST_KEYS = ADJUST_GROUPS.flatMap((g) => g.items.map((i) => i.key));

  function zeroParams() {
    const p = {};
    for (const k of ADJUST_KEYS) p[k] = 0;
    return p;
  }

  function buildAdjustPanel() {
    el.adjSliders.textContent = '';
    for (const group of ADJUST_GROUPS) {
      const head = document.createElement('div');
      head.className = 'ap-group';
      head.textContent = group.title;
      el.adjSliders.appendChild(head);
      for (const item of group.items) {
        const row = document.createElement('div');
        row.className = 'ap-row';
        const top = document.createElement('div');
        top.className = 'ap-row-top';
        const name = document.createElement('span');
        name.className = 'ap-name';
        name.textContent = item.label;
        const val = document.createElement('span');
        val.className = 'ap-val';
        val.dataset.key = item.key;
        val.textContent = '0';
        top.appendChild(name);
        top.appendChild(val);
        const range = document.createElement('input');
        range.type = 'range';
        range.min = String(item.min !== undefined ? item.min : -100);
        range.max = '100';
        range.value = '0';
        range.dataset.key = item.key;
        range.addEventListener('input', () => {
          state.adjust.params[item.key] = Number(range.value);
          val.textContent = range.value;
          state.adjust.dirty = true;
          schedulePreview();
        });
        // Committed value (mouse released) = one undo step.
        range.addEventListener('change', () => pushHist());
        row.appendChild(top);
        row.appendChild(range);
        el.adjSliders.appendChild(row);
      }
    }
  }

  // params: stored values from the server, or null for all-zero.
  function setAdjustSliders(params) {
    state.adjust.params = { ...zeroParams(), ...(params || {}) };
    for (const range of el.adjSliders.querySelectorAll('input[type="range"]')) {
      range.value = String(state.adjust.params[range.dataset.key] || 0);
    }
    for (const val of el.adjSliders.querySelectorAll('.ap-val')) {
      val.textContent = String(state.adjust.params[val.dataset.key] || 0);
    }
  }

  function setParam(key, value) {
    state.adjust.params[key] = value;
    const range = el.adjSliders.querySelector('input[data-key="' + key + '"]');
    const val = el.adjSliders.querySelector('.ap-val[data-key="' + key + '"]');
    if (range) range.value = String(value);
    if (val) val.textContent = String(value);
  }

  function resetAdjustLocal() {
    setAdjustSliders(null);
    state.adjust.geom = null;
    state.adjust.dirty = false;
    state.adjust.hist = [];
    state.adjust.histIdx = -1;
    pushHist();
  }

  // ------------------------------------------------------------------ session undo/redo
  function snapshotAdjust() {
    return {
      params: { ...state.adjust.params },
      geom: cloneGeom(state.adjust.geom),
    };
  }

  function sameSnapshot(a, b) {
    return JSON.stringify(a) === JSON.stringify(b);
  }

  function pushHist() {
    const snap = snapshotAdjust();
    const cur = state.adjust.hist[state.adjust.histIdx];
    if (cur && sameSnapshot(cur, snap)) return;
    state.adjust.hist = state.adjust.hist.slice(0, state.adjust.histIdx + 1);
    state.adjust.hist.push(snap);
    if (state.adjust.hist.length > 60) state.adjust.hist.shift();
    state.adjust.histIdx = state.adjust.hist.length - 1;
  }

  function applySnapshot(snap) {
    setAdjustSliders(snap.params);
    state.adjust.geom = cloneGeom(snap.geom);
    state.adjust.dirty = true;
    schedulePreview();
    refreshBefore();
  }

  function undoAdjust() {
    if (state.adjust.histIdx <= 0) { toast('되돌릴 단계가 없습니다'); return; }
    state.adjust.histIdx--;
    applySnapshot(state.adjust.hist[state.adjust.histIdx]);
  }

  function redoAdjust() {
    if (state.adjust.histIdx >= state.adjust.hist.length - 1) return;
    state.adjust.histIdx++;
    applySnapshot(state.adjust.hist[state.adjust.histIdx]);
  }

  // ------------------------------------------------------------------ preview render
  // Cancel the pending/in-flight preview and release its blob URL.
  function dropPreview() {
    clearTimeout(state.adjust.timer);
    state.adjust.timer = null;
    state.adjust.seq++;
    if (state.adjust.url) {
      URL.revokeObjectURL(state.adjust.url);
      state.adjust.url = null;
    }
  }

  function schedulePreview() {
    clearTimeout(state.adjust.timer);
    state.adjust.timer = setTimeout(runPreview, 150);
  }

  async function runPreview() {
    const id = state.lightboxId;
    if (!id) return;
    const seq = ++state.adjust.seq;
    try {
      const res = await fetch('/api/adjust/preview',
        jsonReq({ id, params: state.adjust.params, geom: renderGeom() }));
      if (!res.ok) throw new Error(res.status + ' ' + res.statusText);
      const blob = await res.blob();
      if (seq !== state.adjust.seq || state.lightboxId !== id) return; // stale
      const url = URL.createObjectURL(blob);
      if (state.adjust.url) URL.revokeObjectURL(state.adjust.url);
      state.adjust.url = url;
      el.imgAfter.src = url;
    } catch (err) {
      if (seq === state.adjust.seq) toast('미리보기 실패: ' + err.message);
    }
  }

  el.adjApply.addEventListener('click', async () => {
    const id = state.lightboxId;
    if (!id) return;
    if (state.job) { toast('작업이 진행 중입니다'); return; }
    el.adjApply.disabled = true;
    state.adjust.applying = true;
    try {
      const res = await api('/api/adjust/apply', jsonReq({
        id,
        params: state.adjust.params,
        geom: state.adjust.geom || {},
      }));
      const img = byId(id);
      if (img) {
        img.status = 'done';
        img.log = res.log || null;
        img.outStamp = Date.now();
        updateCard(img);
      }
      state.adjust.dirty = false;
      dropPreview();
      refreshLightbox();
      refreshBefore();
      toast('수동 보정을 적용했습니다');
    } catch (err) {
      toast('적용 실패: ' + err.message);
    } finally {
      state.adjust.applying = false;
      el.adjApply.disabled = false;
    }
  });

  el.adjReset.addEventListener('click', () => {
    // Already-zero sliders with no preview on screen: a true no-op (a preview
    // would just swap the full-res view for a soft 1024px render).
    const wasClean = !hasPendingAdjust();
    setAdjustSliders(null);
    state.adjust.geom = null;
    state.adjust.dirty = true;
    pushHist();
    refreshBefore();
    if (wasClean && !state.adjust.url) return;
    schedulePreview();
  });

  el.adjCopy.addEventListener('click', () => {
    state.clipboard = snapshotAdjust();
    updateSelbar();
    toast('보정값을 복사했습니다 — [붙여넣기] 또는 [보정 동기화]로 적용');
  });

  el.adjPaste.addEventListener('click', () => {
    if (!state.clipboard) { toast('복사한 보정값이 없습니다'); return; }
    applySnapshot(state.clipboard);
    pushHist();
  });

  // ------------------------------------------------------------------ crop / rotate / straighten
  function aspectRatioValue() {
    const v = el.cropAspect.value;
    if (v === 'free') return null;
    if (v === 'orig') {
      const iw = el.imgAfter.naturalWidth, ih = el.imgAfter.naturalHeight;
      return iw && ih ? iw / ih : null;
    }
    const [a, b] = v.split(':').map(Number);
    return a && b ? a / b : null;
  }

  function enterCrop() {
    if (state.crop.active || !state.lightboxId) return;
    eyedropOff();
    setClip(false);
    resetZoom();
    const g = state.adjust.geom || {};
    state.crop.active = true;
    state.crop.rot90 = (g.rot90 | 0) % 4;
    state.crop.angle = Number(g.angle) || 0;
    state.crop.box = g.crop
      ? { x: g.crop[0], y: g.crop[1], w: g.crop[2], h: g.crop[3] }
      : null;
    state.crop.aspect = 'free';
    state.crop.prevGeom = cloneGeom(state.adjust.geom);
    el.cropAspect.value = 'free';
    el.cropAngle.value = String(state.crop.angle);
    el.cropAngleVal.textContent = state.crop.angle + '°';
    el.compare.classList.add('cropping');
    el.cropBar.classList.remove('hidden');
    el.lbCrop.classList.add('on');
    schedulePreview();   // renders the un-cropped rotated canvas
  }

  function exitCrop() {
    state.crop.active = false;
    el.compare.classList.remove('cropping');
    el.cropBar.classList.add('hidden');
    el.cropBox.classList.add('hidden');
    el.lbCrop.classList.remove('on');
  }

  el.lbCrop.addEventListener('click', () => {
    if (state.crop.active) cancelCrop();
    else enterCrop();
  });

  function cancelCrop() {
    exitCrop();
    // Nothing was committed; just re-render the current state.
    schedulePreview();
    refreshBefore();
  }
  el.cropCancel.addEventListener('click', cancelCrop);

  el.cropOk.addEventListener('click', () => {
    const c = state.crop;
    const full = !c.box || (c.box.x <= 0.001 && c.box.y <= 0.001
      && c.box.w >= 0.999 && c.box.h >= 0.999);
    if (c.rot90 === 0 && Math.abs(c.angle) <= 1e-3 && full) {
      state.adjust.geom = null;
    } else {
      state.adjust.geom = {
        rot90: c.rot90,
        angle: c.angle,
        crop: full ? null : [c.box.x, c.box.y, c.box.w, c.box.h],
      };
    }
    state.adjust.dirty = true;
    pushHist();
    exitCrop();
    schedulePreview();
    refreshBefore();
  });

  el.cropReset.addEventListener('click', () => {
    state.crop.rot90 = 0;
    state.crop.angle = 0;
    state.crop.box = null;
    state.crop.aspect = 'free';
    el.cropAspect.value = 'free';
    el.cropAngle.value = '0';
    el.cropAngleVal.textContent = '0°';
    schedulePreview();
  });

  function rot90By(delta) {
    state.crop.rot90 = ((state.crop.rot90 + delta) % 4 + 4) % 4;
    state.crop.box = null;   // canvas dims change; refit after the new preview
    schedulePreview();
  }
  el.cropRl.addEventListener('click', () => rot90By(3));
  el.cropRr.addEventListener('click', () => rot90By(1));

  el.cropAngle.addEventListener('input', () => {
    state.crop.angle = Number(el.cropAngle.value);
    el.cropAngleVal.textContent = state.crop.angle + '°';
    state.crop.box = null;   // re-fit to the inscribed rect for the new angle
    schedulePreview();
  });

  el.cropAspect.addEventListener('change', () => {
    state.crop.aspect = el.cropAspect.value;
    const iw = el.imgAfter.naturalWidth, ih = el.imgAfter.naturalHeight;
    if (!iw || !ih) return;
    const base = state.crop.box || inscribedCrop(iw, ih, state.crop.angle);
    state.crop.box = fitAspect(base, aspectRatioValue(), iw, ih);
    layoutCropBox();
  });

  // Position the crop box overlay over the displayed (uncropped) canvas.
  function layoutCropBox() {
    if (!state.crop.active) return;
    const iw = el.imgAfter.naturalWidth, ih = el.imgAfter.naturalHeight;
    const c = contentRect();
    if (!iw || !ih || !c) return;
    if (!state.crop.box) {
      const base = inscribedCrop(iw, ih, state.crop.angle);
      state.crop.box = fitAspect(base, aspectRatioValue(), iw, ih);
    }
    const b = state.crop.box;
    el.cropBox.style.left = (c.x + b.x * c.w) + 'px';
    el.cropBox.style.top = (c.y + b.y * c.h) + 'px';
    el.cropBox.style.width = (b.w * c.w) + 'px';
    el.cropBox.style.height = (b.h * c.h) + 'px';
    el.cropBox.classList.remove('hidden');
  }

  // Crop box drag/resize (pointer events; math in content-rect pixel space).
  let cropDrag = null;
  el.cropBox.addEventListener('pointerdown', (e) => {
    if (!state.crop.active) return;
    e.preventDefault();
    e.stopPropagation();
    const c = contentRect();
    if (!c) return;
    cropDrag = {
      mode: e.target.dataset.h || 'move',
      sx: e.clientX,
      sy: e.clientY,
      box: { ...state.crop.box },
      c,
    };
    el.cropBox.setPointerCapture(e.pointerId);
  });
  el.cropBox.addEventListener('pointermove', (e) => {
    if (!cropDrag) return;
    const { mode, sx, sy, box, c } = cropDrag;
    const dx = (e.clientX - sx) / c.w;
    const dy = (e.clientY - sy) / c.h;
    const MIN = 0.05;
    let { x, y, w, h } = box;
    if (mode === 'move') {
      x = Math.min(1 - w, Math.max(0, box.x + dx));
      y = Math.min(1 - h, Math.max(0, box.y + dy));
    } else {
      let x2 = x + w, y2 = y + h;
      if (mode.includes('w')) x = Math.min(x2 - MIN, Math.max(0, box.x + dx));
      if (mode.includes('e')) x2 = Math.max(x + MIN, Math.min(1, box.x + box.w + dx));
      if (mode.includes('n')) y = Math.min(y2 - MIN, Math.max(0, box.y + dy));
      if (mode.includes('s')) y2 = Math.max(y + MIN, Math.min(1, box.y + box.h + dy));
      w = x2 - x;
      h = y2 - y;
      const ratio = aspectRatioValue();
      if (ratio) {
        // Enforce in pixel space; anchor the edge(s) being dragged.
        const pw = w * c.w;
        let ph = pw / ratio;
        if (mode === 'n' || mode === 's') {
          ph = h * c.h;
          const pw2 = ph * ratio;
          const cx = x + w / 2;
          w = Math.min(1, pw2 / c.w);
          x = Math.min(1 - w, Math.max(0, cx - w / 2));
        } else {
          h = Math.min(1, ph / c.h);
          if (mode.includes('n')) y = Math.max(0, y2 - h);
          else y = Math.min(1 - h, y);
          h = Math.min(h, 1 - y);
          w = (h * c.h) * ratio / c.w; // re-derive if h got clamped
          if (mode.includes('w')) x = Math.max(0, x2 - w);
        }
      }
    }
    state.crop.box = { x, y, w, h };
    layoutCropBox();
  });
  const endCropDrag = () => { cropDrag = null; };
  el.cropBox.addEventListener('pointerup', endCropDrag);
  el.cropBox.addEventListener('pointercancel', endCropDrag);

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
    const groups = [
      ['내장 필터', state.presets.filter((p) => p.builtin)],
      ['내 프리셋', state.presets.filter((p) => !p.builtin)],
    ];
    for (const [label, list] of groups) {
      if (!list.length) continue;
      const og = document.createElement('optgroup');
      og.label = label;
      for (const p of list) {
        const o = document.createElement('option');
        o.value = p.id;
        o.textContent = p.name;
        og.appendChild(o);
      }
      el.presetSelect.appendChild(og);
    }
    if (state.presets.some((p) => p.id === cur)) el.presetSelect.value = cur;
  }

  function renderPmList() {
    // Built-in looks are fixed recipes — not editable, so not listed here.
    const mine = state.presets.filter((p) => !p.builtin);
    el.pmList.textContent = '';
    el.pmListEmpty.classList.toggle('hidden', mine.length > 0);
    for (const p of mine) {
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
  el.strengthPreset.addEventListener('input', () => {
    el.strengthPresetVal.textContent = el.strengthPreset.value + '%';
  });

  // ------------------------------------------------------------------ keyboard
  function holdBefore(on) {
    if (state.holdBefore === on) return;
    state.holdBefore = on;
    el.compare.classList.toggle('show-before', on);
  }

  document.addEventListener('keydown', (e) => {
    if (e.key === 'Escape') {
      if (state.crop.active) cancelCrop();
      else if (state.eyedrop) eyedropOff();
      else if (isExOpen()) closeExportModal();
      else if (isLbOpen()) closeLightbox();
      else if (isPmOpen()) closePresetModal();
      return;
    }
    const t = e.target;
    if (t && (t.tagName === 'INPUT' || t.tagName === 'TEXTAREA' || t.tagName === 'SELECT')) {
      return; // typing / slider focus: keep native key behavior
    }
    if (!isLbOpen()) {
      if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 'a') {
        e.preventDefault();
        for (const img of visibleImages()) state.selected.add(img.id);
        renderGrid();
      }
      return;
    }
    // ---- lightbox shortcuts ----
    const img = byId(state.lightboxId);
    if (!img) return;
    if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 'z') {
      e.preventDefault();
      if (e.shiftKey) redoAdjust();
      else undoAdjust();
      return;
    }
    if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 'y') {
      e.preventDefault();
      redoAdjust();
      return;
    }
    switch (e.key) {
      case 'ArrowLeft': navLightbox(-1); break;
      case 'ArrowRight': navLightbox(1); break;
      case '\\': if (!e.repeat) holdBefore(true); break;
      case '0': case '1': case '2': case '3': case '4': case '5':
        setMeta(img.id, { rating: Number(e.key) });
        break;
      case 'p': case 'P':
        setMeta(img.id, { flag: img.flag === 'pick' ? '' : 'pick' });
        break;
      case 'x': case 'X':
        setMeta(img.id, { flag: img.flag === 'reject' ? '' : 'reject' });
        break;
      case 'u': case 'U':
        setMeta(img.id, { flag: '' });
        break;
      case 'j': case 'J': setClip(!state.clip); break;
      case 'c': case 'C':
        if (state.crop.active) cancelCrop();
        else enterCrop();
        break;
      case 'w': case 'W': el.lbEyedrop.click(); break;
      case 'Delete':
        deleteImages([img.id]);
        break;
      default: return;
    }
    e.preventDefault();
  });

  document.addEventListener('keyup', (e) => {
    if (e.key === '\\') holdBefore(false);
  });

  // ------------------------------------------------------------------ init
  async function init() {
    el.strengthVal.textContent = el.strength.value + '%';
    el.strengthPresetVal.textContent = el.strengthPreset.value + '%';
    buildAdjustPanel();
    buildStars();
    try {
      const list = await api('/api/images');
      // has_out: previously enhanced photos must come back as 완료 after refresh,
      // or the grid/slider would silently show originals while download ships outputs.
      state.images = list.map((it) => ({
        ...it,
        status: it.has_out ? 'done' : 'idle',
        log: null,
        outStamp: it.has_out ? 1 : 0,
        rating: it.rating || 0,
        flag: it.flag || '',
        frame: !!it.frame,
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
