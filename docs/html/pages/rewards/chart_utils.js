function isDarkTheme() {
  return document.documentElement.getAttribute("data-theme") === "dark";
}

function adaptAccentColor(color, dark) {
  if (dark) return color;
  const map = {
    "#38bdf8": "#1d4ed8",
    "#22c55e": "#059669",
    "#4ade80": "#059669",
    "#f59e0b": "#d97706",
  };
  return map[color] || color;
}

function drawCurveChart(canvas, opts) {
  const ctx = canvas.getContext("2d");
  const dpr = window.devicePixelRatio || 1;
  const w = canvas.clientWidth || 600;
  const h = canvas.clientHeight || 260;
  canvas.width = Math.round(w * dpr);
  canvas.height = Math.round(h * dpr);
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

  const dark = isDarkTheme();
  ctx.fillStyle = dark ? "#0b1220" : "#ffffff";
  ctx.fillRect(0, 0, w, h);

  const pad = { l: 54, r: 20, t: 26, b: 36 };
  const pw = w - pad.l - pad.r;
  const ph = h - pad.t - pad.b;

  const { xMin, xMax, yMin, yMax, title, xLabel, series, currentX, vLine } = opts;

  const tx = (x) => pad.l + ((x - xMin) / (xMax - xMin || 1)) * pw;
  const ty = (y) => pad.t + ph - ((y - yMin) / (yMax - yMin || 1)) * ph;

  ctx.strokeStyle = dark ? "#1e293b" : "#e2e8f0";
  ctx.lineWidth = 1;
  ctx.fillStyle = dark ? "#94a3b8" : "#475569";
  ctx.font = "11px sans-serif";

  for (let i = 0; i <= 4; i++) {
    const gy = yMin + (i / 4) * (yMax - yMin);
    const py = ty(gy);
    ctx.beginPath();
    ctx.moveTo(pad.l, py);
    ctx.lineTo(w - pad.r, py);
    ctx.stroke();
    ctx.textAlign = "right";
    ctx.fillText(gy.toFixed(Math.abs(yMax - yMin) >= 10 ? 0 : 2), pad.l - 6, py + 4);
  }

  for (let i = 0; i <= 5; i++) {
    const gx = xMin + (i / 5) * (xMax - xMin);
    const px = tx(gx);
    ctx.beginPath();
    ctx.moveTo(px, pad.t);
    ctx.lineTo(px, h - pad.b);
    ctx.stroke();
    ctx.textAlign = "center";
    ctx.fillText(gx.toFixed(Math.abs(xMax - xMin) >= 10 ? 0 : 2), px, h - pad.b + 16);
  }

  if (yMin < 0 && yMax > 0) {
    ctx.strokeStyle = dark ? "#475569" : "#94a3b8";
    ctx.setLineDash([4, 4]);
    ctx.beginPath();
    ctx.moveTo(pad.l, ty(0));
    ctx.lineTo(w - pad.r, ty(0));
    ctx.stroke();
    ctx.setLineDash([]);
  }

  if (vLine !== undefined && vLine !== null) {
    const vx = tx(vLine.x);
    const vColor = adaptAccentColor(vLine.color || "#f59e0b", dark);
    ctx.strokeStyle = vColor;
    ctx.setLineDash([5, 4]);
    ctx.lineWidth = 1.5;
    ctx.beginPath();
    ctx.moveTo(vx, pad.t);
    ctx.lineTo(vx, h - pad.b);
    ctx.stroke();
    ctx.setLineDash([]);
    if (vLine.label) {
      ctx.fillStyle = vColor;
      ctx.textAlign = "left";
      ctx.fillText(vLine.label, Math.min(vx + 5, w - 130), pad.t + 14);
    }
  }

  for (const s of series) {
    const sColor = adaptAccentColor(s.color || "#38bdf8", dark);
    ctx.strokeStyle = sColor;
    ctx.lineWidth = 2.5;
    ctx.beginPath();
    const steps = 160;
    for (let i = 0; i <= steps; i++) {
      const x = xMin + (i / steps) * (xMax - xMin);
      const y = Math.max(yMin, Math.min(yMax, s.fn(x)));
      const px = tx(x);
      const py = ty(y);
      if (i === 0) ctx.moveTo(px, py);
      else ctx.lineTo(px, py);
    }
    ctx.stroke();

    if (currentX !== undefined && currentX !== null) {
      const cy = s.fn(currentX);
      const cx = tx(currentX);
      const py = ty(Math.max(yMin, Math.min(yMax, cy)));
      ctx.fillStyle = sColor;
      ctx.beginPath();
      ctx.arc(cx, py, 5.5, 0, Math.PI * 2);
      ctx.fill();
      ctx.strokeStyle = dark ? "#0f172a" : "#ffffff";
      ctx.lineWidth = 1.5;
      ctx.stroke();
    }
  }

  ctx.fillStyle = dark ? "#e2e8f0" : "#0f172a";
  ctx.font = "bold 12px sans-serif";
  ctx.textAlign = "left";
  ctx.fillText(title, pad.l, 16);

  ctx.fillStyle = dark ? "#94a3b8" : "#475569";
  ctx.font = "11px sans-serif";
  ctx.textAlign = "center";
  ctx.fillText(xLabel, pad.l + pw / 2, h - 5);
}

/**
 * 2D 측면도 로봇팔 + 그리퍼 + 큐브 + 상자 인터랙티브 시각화
 * world coords (m): x ∈ [-0.08, 0.36], z ∈ [-0.02, 0.28]
 */
function drawRobotArmScene(canvas, state) {
  const ctx = canvas.getContext("2d");
  const dpr = window.devicePixelRatio || 1;
  const w = canvas.clientWidth || 600;
  const h = canvas.clientHeight || 230;
  canvas.width = Math.round(w * dpr);
  canvas.height = Math.round(h * dpr);
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

  const dark = isDarkTheme();
  ctx.fillStyle = dark ? "#0b1220" : "#f8fafc";
  ctx.fillRect(0, 0, w, h);

  const xMin = -0.06, xMax = 0.36;
  const zMin = -0.02, zMax = 0.26;
  const pad = { l: 24, r: 24, t: 28, b: 22 };
  const scale = Math.min((w - pad.l - pad.r) / (xMax - xMin), (h - pad.t - pad.b) / (zMax - zMin));
  const ox = (w - (xMax - xMin) * scale) / 2 - xMin * scale;
  const oz = h - pad.b + zMin * scale;

  const px = (x) => ox + x * scale;
  const pz = (z) => oz - z * scale;

  // Table surface
  ctx.fillStyle = dark ? "#1e293b" : "#e2e8f0";
  ctx.fillRect(0, pz(0), w, h - pz(0));
  ctx.strokeStyle = dark ? "#475569" : "#94a3b8";
  ctx.lineWidth = 2;
  ctx.beginPath();
  ctx.moveTo(0, pz(0));
  ctx.lineTo(w, pz(0));
  ctx.stroke();

  // Optional Black Box (left side: x = 0.09m)
  if (state.showBox) {
    const bx = 0.09;
    const bw = 0.072 * scale;
    const bh = 0.042 * scale;
    ctx.fillStyle = dark ? "#0f172a" : "#1e293b";
    ctx.strokeStyle = dark ? "#94a3b8" : "#475569";
    ctx.lineWidth = 2;
    ctx.fillRect(px(bx) - bw / 2, pz(0.042), bw, bh);
    ctx.strokeRect(px(bx) - bw / 2, pz(0.042), bw, bh);
    ctx.fillStyle = dark ? "#94a3b8" : "#334155";
    ctx.font = "10.5px sans-serif";
    ctx.textAlign = "center";
    ctx.fillText("검은 상자", px(bx), pz(0) + 14);
  }

  // Optional z-threshold line
  if (state.zGuide !== undefined && state.zGuide !== null) {
    const guideColor = dark ? "#f59e0b" : "#d97706";
    ctx.strokeStyle = guideColor;
    ctx.setLineDash([5, 4]);
    ctx.lineWidth = 1.2;
    ctx.beginPath();
    ctx.moveTo(px(0.02), pz(state.zGuide));
    ctx.lineTo(px(0.32), pz(state.zGuide));
    ctx.stroke();
    ctx.setLineDash([]);
    ctx.fillStyle = guideColor;
    ctx.font = "10.5px sans-serif";
    ctx.textAlign = "left";
    ctx.fillText(state.zGuideLabel || "", px(0.15), pz(state.zGuide) - 5);
  }

  // Red Cube
  const cx = state.cubeX;
  const cz = state.cubeZ;
  const cs = 0.028 * scale;
  ctx.fillStyle = state.success ? (dark ? "#22c55e" : "#16a34a") : (dark ? "#ef4444" : "#dc2626");
  ctx.strokeStyle = dark ? "#fecaca" : "#991b1b";
  ctx.lineWidth = 1.5;
  ctx.fillRect(px(cx) - cs / 2, pz(cz) - cs / 2, cs, cs);
  ctx.strokeRect(px(cx) - cs / 2, pz(cz) - cs / 2, cs, cs);

  if (state.threshRadius) {
    ctx.strokeStyle = dark ? "rgba(34, 197, 94, 0.55)" : "rgba(5, 150, 105, 0.65)";
    ctx.setLineDash([4, 3]);
    ctx.beginPath();
    ctx.arc(px(cx), pz(cz), state.threshRadius * scale, 0, Math.PI * 2);
    ctx.stroke();
    ctx.setLineDash([]);
  }

  // 2-Link IK from shoulder base (0.0, 0.08) to wrist (tipX, tipZ + 0.055)
  const baseX = 0.0, baseZ = 0.08;
  const tipX = state.tipX;
  const tipZ = state.tipZ;
  const wristX = tipX;
  const wristZ = tipZ + 0.055; // vertical wrist pointing down

  const L1 = 0.145;
  const L2 = 0.145;
  const dx = wristX - baseX;
  const dz = wristZ - baseZ;
  const dist = Math.min(L1 + L2 - 0.005, Math.max(0.03, Math.hypot(dx, dz)));
  const angToWrist = Math.atan2(dz, dx);
  const cosA = Math.max(-1, Math.min(1, (L1 * L1 + dist * dist - L2 * L2) / (2 * L1 * dist)));
  const a1 = angToWrist + Math.acos(cosA); // elbow-up configuration
  const elbowX = baseX + L1 * Math.cos(a1);
  const elbowZ = baseZ + L1 * Math.sin(a1);

  // Base pedestal
  ctx.fillStyle = dark ? "#334155" : "#64748b";
  ctx.fillRect(px(baseX) - 16, pz(baseZ), 32, pz(0) - pz(baseZ));

  // Arm links
  ctx.strokeStyle = dark ? "#cbd5e1" : "#475569";
  ctx.lineWidth = 8;
  ctx.lineCap = "round";
  ctx.beginPath();
  ctx.moveTo(px(baseX), pz(baseZ));
  ctx.lineTo(px(elbowX), pz(elbowZ));
  ctx.lineTo(px(wristX), pz(wristZ));
  ctx.stroke();

  // Wrist down-stem
  ctx.strokeStyle = dark ? "#38bdf8" : "#1d4ed8";
  ctx.lineWidth = 6;
  ctx.beginPath();
  ctx.moveTo(px(wristX), pz(wristZ));
  ctx.lineTo(px(tipX), pz(tipZ + 0.014));
  ctx.stroke();

  // Gripper jaws (opening based on gripNorm in [0, 1])
  const jawHalf = (0.008 + Math.max(0, Math.min(1, state.gripNorm)) * 0.022) * scale;
  const gyTop = pz(tipZ + 0.014);
  const gyBot = pz(tipZ - 0.010);
  ctx.strokeStyle = dark ? "#60a5fa" : "#2563eb";
  ctx.lineWidth = 4;
  ctx.beginPath();
  ctx.moveTo(px(tipX) - jawHalf, gyTop);
  ctx.lineTo(px(tipX) - jawHalf, gyBot);
  ctx.moveTo(px(tipX) + jawHalf, gyTop);
  ctx.lineTo(px(tipX) + jawHalf, gyBot);
  ctx.moveTo(px(tipX) - jawHalf, gyTop);
  ctx.lineTo(px(tipX) + jawHalf, gyTop);
  ctx.stroke();

  // Joint circles
  for (const [jx, jz] of [[baseX, baseZ], [elbowX, elbowZ], [wristX, wristZ]]) {
    ctx.fillStyle = dark ? "#38bdf8" : "#1d4ed8";
    ctx.beginPath();
    ctx.arc(px(jx), pz(jz), 5.5, 0, Math.PI * 2);
    ctx.fill();
  }

  // Title banner
  ctx.fillStyle = state.success ? (dark ? "#4ade80" : "#047857") : (dark ? "#e2e8f0" : "#0f172a");
  ctx.font = "bold 12px sans-serif";
  ctx.textAlign = "left";
  ctx.fillText(state.label || "로봇 팔 실시간 시뮬레이션 (측면도)", 14, 18);
}
