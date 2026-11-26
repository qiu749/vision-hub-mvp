/**
 * Vision Hub Native HTML5 Canvas ROI & Terminal Slot Studio (Zero build / Zero deps).
 * Supports:
 *  - Display original captured reference image with crisp scaling
 *  - Draw new box (drag on empty space), select, drag to move, drag 4 corner handles to resize
 *  - Edit label & expected wire color (for terminal_wiring)
 *  - Delete selected box (button or Delete/Backspace key)
 *  - Export boxes back in exact original image pixel coordinates [x1, y1, x2, y2]
 */
(function (global) {
  const WIRE_COLORS = [
    { key: 'red', label: '红线 (red)', stroke: '#ef4444' },
    { key: 'yellow', label: '黄线 (yellow)', stroke: '#eab308' },
    { key: 'blue', label: '蓝线 (blue)', stroke: '#3b82f6' },
    { key: 'green', label: '绿线 (green)', stroke: '#10b981' },
    { key: 'white', label: '白线 (white)', stroke: '#e2e8f0' },
    { key: 'black', label: '黑线 (black)', stroke: '#94a3b8' },
    { key: 'other', label: '其他/不限', stroke: '#60a5fa' },
  ];

  function colorStroke(c) {
    const f = WIRE_COLORS.find((x) => x.key === c);
    return f ? f.stroke : '#3b82f6';
  }

  class RoiStudio {
    constructor(containerEl, opts = {}) {
      this.container = containerEl;
      this.sceneType = opts.sceneType || 'terminal_wiring';
      this.imageUrl = opts.imageUrl || '';
      this.boxes = JSON.parse(JSON.stringify(opts.boxes || []));
      this.onChange = opts.onChange || (() => {});
      this.selectedIdx = this.boxes.length ? 0 : -1;
      this.img = new Image();
      this.imgLoaded = false;
      this.natW = 640;
      this.natH = 360;
      this.scale = 1.0;
      this.dragMode = null; // 'draw' | 'move' | 'nw' | 'ne' | 'sw' | 'se'
      this.dragStart = null;
      this.origBox = null;
      this._renderShell();
      this._loadImage();
    }

    _renderShell() {
      const isTerm = this.sceneType === 'terminal_wiring';
      const colorOpts = WIRE_COLORS.map((c) => `<option value="${c.key}">${c.label}</option>`).join('');
      this.container.innerHTML = `
        <div class="roi-wrap">
          <div class="roi-stage">
            <canvas class="roi-canvas"></canvas>
          </div>
          <div class="roi-toolbar">
            <div class="roi-sel-bar" style="display:flex;align-items:center;gap:6px;flex-wrap:wrap;width:100%;">
              <span class="roi-hint" style="font-size:11.5px;color:var(--text-2);flex:1;min-width:140px;">在画面空白处拖拽框选新区域，点击框体移动或拖四角缩放</span>
              <input type="text" class="roi-inp-label" placeholder="标签名" style="width:92px;padding:4px 7px;font-size:11.5px;display:none;" />
              <select class="roi-sel-color" style="width:110px;padding:4px 6px;font-size:11.5px;display:${isTerm ? 'none' : 'none'};">${colorOpts}</select>
              <button type="button" class="btn btn-xs roi-btn-del" style="display:none;color:#fca5a5;">删除框</button>
            </div>
          </div>
        </div>
      `;
      this.canvas = this.container.querySelector('.roi-canvas');
      this.ctx = this.canvas.getContext('2d');
      this.hintEl = this.container.querySelector('.roi-hint');
      this.lblInp = this.container.querySelector('.roi-inp-label');
      this.clrSel = this.container.querySelector('.roi-sel-color');
      this.delBtn = this.container.querySelector('.roi-btn-del');

      this.lblInp.addEventListener('input', () => {
        if (this.selectedIdx >= 0 && this.boxes[this.selectedIdx]) {
          this.boxes[this.selectedIdx].label = this.lblInp.value.trim() || `ROI_${this.selectedIdx + 1}`;
          this.draw();
          this.onChange(this.getBoxes());
        }
      });
      this.clrSel.addEventListener('change', () => {
        if (this.selectedIdx >= 0 && this.boxes[this.selectedIdx]) {
          this.boxes[this.selectedIdx].expected_color = this.clrSel.value;
          this.draw();
          this.onChange(this.getBoxes());
        }
      });
      this.delBtn.addEventListener('click', () => this.deleteSelected());

      this.canvas.addEventListener('mousedown', (e) => this._onDown(e));
      window.addEventListener('mousemove', this._boundMove = (e) => this._onMove(e));
      window.addEventListener('mouseup', this._boundUp = () => this._onUp());
    }

    destroy() {
      if (this._boundMove) window.removeEventListener('mousemove', this._boundMove);
      if (this._boundUp) window.removeEventListener('mouseup', this._boundUp);
      if (this._ro) { try { this._ro.disconnect(); } catch (e) {} this._ro = null; }
    }

    _loadImage() {
      if (!this.imageUrl) {
        this._setupCanvas(640, 360);
        this.draw();
        return;
      }
      this.img.onload = () => {
        this.imgLoaded = true;
        this.natW = this.img.naturalWidth || 640;
        this.natH = this.img.naturalHeight || 360;
        // Scale down to max 720px coordinate system matching backend terminal_wiring/surface_defect max_w=720
        const backendScale = this.natW > 720 ? 720 / this.natW : 1.0;
        this.coordW = Math.round(this.natW * backendScale);
        this.coordH = Math.round(this.natH * backendScale);
        this._setupCanvas(this.coordW, this.coordH);
        this.syncControls();
        this.draw();
      };
      this.img.onerror = () => {
        this._setupCanvas(640, 360);
        this.draw();
      };
      this.img.src = this.imageUrl;
    }

    _setupCanvas(cw, ch) {
      this.coordW = cw;
      this.coordH = ch;
      const stageEl = this.container.querySelector('.roi-stage');
      const availW = (stageEl && stageEl.clientWidth) || this.container.clientWidth || 380;
      const maxDispW = Math.max(260, availW - 6);
      const dispScale = Math.min(1.0, maxDispW / Math.max(1, cw));
      this.scale = dispScale;
      this.canvas.width = Math.round(cw * dispScale);
      this.canvas.height = Math.round(ch * dispScale);
      if (!this._ro && typeof ResizeObserver !== 'undefined' && stageEl) {
        this._ro = new ResizeObserver(() => {
          const nw = Math.max(260, (stageEl.clientWidth || 380) - 6);
          const ns = Math.min(1.0, nw / Math.max(1, this.coordW));
          if (Math.abs(ns - this.scale) > 0.01) {
            this.scale = ns;
            this.canvas.width = Math.round(this.coordW * ns);
            this.canvas.height = Math.round(this.coordH * ns);
            this.draw();
          }
        });
        this._ro.observe(stageEl);
      }
    }

    setBoxes(boxes) {
      this.boxes = JSON.parse(JSON.stringify(boxes || []));
      this.selectedIdx = this.boxes.length ? 0 : -1;
      this.syncControls();
      this.draw();
    }

    getBoxes() {
      return this.boxes.map((b, i) => ({
        id: b.id || `S${i + 1}`,
        label: b.label || `ROI_${i + 1}`,
        bbox: b.bbox.map((v) => Math.round(v)),
        expected_color: b.expected_color || 'other',
      }));
    }

    deleteSelected() {
      if (this.selectedIdx < 0 || this.selectedIdx >= this.boxes.length) return;
      this.boxes.splice(this.selectedIdx, 1);
      this.selectedIdx = this.boxes.length ? Math.min(this.selectedIdx, this.boxes.length - 1) : -1;
      this.syncControls();
      this.draw();
      this.onChange(this.getBoxes());
    }

    syncControls() {
      const sel = this.selectedIdx >= 0 ? this.boxes[this.selectedIdx] : null;
      if (!sel) {
        this.hintEl.textContent = `共 ${this.boxes.length} 个框 · 空白处拖拽画框，点击框体编辑`;
        this.lblInp.style.display = 'none';
        this.clrSel.style.display = 'none';
        this.delBtn.style.display = 'none';
        return;
      }
      this.hintEl.textContent = `选中 #${this.selectedIdx + 1}/${this.boxes.length}`;
      this.lblInp.style.display = 'inline-block';
      this.lblInp.value = sel.label || '';
      if (this.sceneType === 'terminal_wiring') {
        this.clrSel.style.display = 'inline-block';
        this.clrSel.value = sel.expected_color || 'other';
      } else {
        this.clrSel.style.display = 'none';
      }
      this.delBtn.style.display = 'inline-flex';
    }

    _evtPt(e) {
      const rect = this.canvas.getBoundingClientRect();
      const sx = (e.clientX - rect.left) * (this.canvas.width / Math.max(1, rect.width));
      const sy = (e.clientY - rect.top) * (this.canvas.height / Math.max(1, rect.height));
      return {
        x: Math.max(0, Math.min(this.coordW, sx / this.scale)),
        y: Math.max(0, Math.min(this.coordH, sy / this.scale)),
      };
    }

    _hitTest(pt) {
      const tol = 9 / Math.max(0.2, this.scale);
      // Check selected box handles first
      if (this.selectedIdx >= 0 && this.boxes[this.selectedIdx]) {
        const [x1, y1, x2, y2] = this.boxes[this.selectedIdx].bbox;
        const corners = [
          ['nw', x1, y1], ['ne', x2, y1], ['sw', x1, y2], ['se', x2, y2],
        ];
        for (const [name, cx, cy] of corners) {
          if (Math.abs(pt.x - cx) <= tol && Math.abs(pt.y - cy) <= tol) {
            return { idx: this.selectedIdx, mode: name };
          }
        }
      }
      // Check box interiors top-down
      for (let i = this.boxes.length - 1; i >= 0; i--) {
        const [x1, y1, x2, y2] = this.boxes[i].bbox;
        if (pt.x >= x1 && pt.x <= x2 && pt.y >= y1 && pt.y <= y2) {
          return { idx: i, mode: 'move' };
        }
      }
      return { idx: -1, mode: 'draw' };
    }

    _onDown(e) {
      if (e.button !== 0) return;
      const pt = this._evtPt(e);
      const hit = this._hitTest(pt);
      this.dragStart = pt;
      if (hit.mode === 'draw') {
        const idx = this.boxes.length;
        const nb = {
          id: `S${idx + 1}`,
          label: this.sceneType === 'terminal_wiring' ? `Pin${idx + 1}` : `ROI_${idx + 1}`,
          bbox: [pt.x, pt.y, pt.x + 2, pt.y + 2],
          expected_color: 'other',
        };
        this.boxes.push(nb);
        this.selectedIdx = idx;
        this.dragMode = 'se';
        this.origBox = [...nb.bbox];
      } else {
        this.selectedIdx = hit.idx;
        this.dragMode = hit.mode;
        this.origBox = [...this.boxes[hit.idx].bbox];
      }
      this.syncControls();
      this.draw();
    }

    _onMove(e) {
      if (!this.dragMode || this.selectedIdx < 0) return;
      const pt = this._evtPt(e);
      const b = this.boxes[this.selectedIdx];
      let [x1, y1, x2, y2] = this.origBox;
      if (this.dragMode === 'move') {
        const dx = pt.x - this.dragStart.x;
        const dy = pt.y - this.dragStart.y;
        const w = x2 - x1;
        const h = y2 - y1;
        x1 = Math.max(0, Math.min(this.coordW - w, x1 + dx));
        y1 = Math.max(0, Math.min(this.coordH - h, y1 + dy));
        b.bbox = [x1, y1, x1 + w, y1 + h];
      } else {
        if (this.dragMode.includes('n')) y1 = pt.y;
        if (this.dragMode.includes('s')) y2 = pt.y;
        if (this.dragMode.includes('w')) x1 = pt.x;
        if (this.dragMode.includes('e')) x2 = pt.x;
        b.bbox = [Math.min(x1, x2), Math.min(y1, y2), Math.max(x1, x2), Math.max(y1, y2)];
      }
      this.draw();
    }

    _onUp() {
      if (!this.dragMode) return;
      if (this.selectedIdx >= 0 && this.boxes[this.selectedIdx]) {
        const [x1, y1, x2, y2] = this.boxes[this.selectedIdx].bbox;
        if (x2 - x1 < 8 || y2 - y1 < 8) {
          this.boxes.splice(this.selectedIdx, 1);
          this.selectedIdx = this.boxes.length ? this.boxes.length - 1 : -1;
        }
      }
      this.dragMode = null;
      this.syncControls();
      this.draw();
      this.onChange(this.getBoxes());
    }

    draw() {
      const ctx = this.ctx;
      const cw = this.canvas.width;
      const ch = this.canvas.height;
      ctx.clearRect(0, 0, cw, ch);
      ctx.fillStyle = '#04070d';
      ctx.fillRect(0, 0, cw, ch);
      if (this.imgLoaded) {
        ctx.drawImage(this.img, 0, 0, cw, ch);
      }
      const s = this.scale;
      this.boxes.forEach((b, i) => {
        const [x1, y1, x2, y2] = b.bbox;
        const rx = x1 * s, ry = y1 * s, rw = (x2 - x1) * s, rh = (y2 - y1) * s;
        const isSel = i === this.selectedIdx;
        const stroke = this.sceneType === 'terminal_wiring' ? colorStroke(b.expected_color) : '#3b82f6';
        ctx.save();
        ctx.strokeStyle = isSel ? '#ffffff' : stroke;
        ctx.lineWidth = isSel ? 2.4 : 1.8;
        ctx.fillStyle = isSel ? 'rgba(37, 99, 235, 0.18)' : 'rgba(16, 185, 129, 0.10)';
        ctx.fillRect(rx, ry, rw, rh);
        ctx.strokeRect(rx, ry, rw, rh);

        const baseLbl = b.label || b.id;
        const alreadyHasColor = b.expected_color && (baseLbl.includes(b.expected_color) || baseLbl.includes('('));
        const tag = (this.sceneType === 'terminal_wiring' && b.expected_color && b.expected_color !== 'other' && !alreadyHasColor)
          ? `${baseLbl} (${b.expected_color})`
          : baseLbl;
        ctx.font = '600 11px -apple-system, sans-serif';
        const tw = ctx.measureText(tag).width + 10;
        const ty = Math.max(16, ry);
        ctx.fillStyle = stroke;
        ctx.fillRect(rx, ty - 16, tw, 16);
        ctx.fillStyle = '#090d16';
        ctx.fillText(tag, rx + 5, ty - 4);

        if (isSel) {
          const hs = 6;
          ctx.fillStyle = '#ffffff';
          ctx.strokeStyle = '#2563eb';
          ctx.lineWidth = 1.5;
          [[rx, ry], [rx + rw, ry], [rx, ry + rh], [rx + rw, ry + rh]].forEach(([hx, hy]) => {
            ctx.fillRect(hx - hs / 2, hy - hs / 2, hs, hs);
            ctx.strokeRect(hx - hs / 2, hy - hs / 2, hs, hs);
          });
        }
        ctx.restore();
      });
    }
  }

  global.RoiStudio = RoiStudio;
})(window);
