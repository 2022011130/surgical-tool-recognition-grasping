#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""真机运行时可视化页面（本地 Web，订阅 runtime_broadcast）。

启动：
    python scripts/real/dashboard.py
    # 然后浏览器开 http://<本机器IP>:8899/

真机模式下先跑 demo_grasp（已启动 RuntimeBroadcast），本脚本自动接 WebSocket；
仿真模式下可用 --sim 标志（需要先有一套仿真广播器在跑，不常用）。

页面实时显示：
  - 关节角（6 轴 + 夹爪 mm）
  - 末端 Z（离桌面高度，安全红线 SAFETY_Z_MIN=2cm）
  - 相机画面（降采样 JPEG）
  - 识别结果（当前看到哪些器械、位置/置信度）
  - 安全状态（标定状态、广播器是否活着、订阅数）

依赖：websockets（pip install websockets；healthcheck 已提醒）
"""
import argparse
import os
import socket
import sys
import threading
import time
import webbrowser
from http.server import HTTPServer, BaseHTTPRequestHandler

_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

# 注意：HTML 里用了 {WS_PORT} 占位符，启动时由 main() 注入
HTML_TEMPLATE = r"""<!doctype html>
<html lang="zh">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>PiPER 真机运行时观测</title>
<style>
  :root { --bg:#0f1419; --panel:#1a212b; --text:#e6edf3; --sub:#8b949e;
          --ok:#238636; --warn:#d29922; --err:#da3633; --border:#30363d;
          --blue:#388bfd; }
  * { box-sizing: border-box; }
  body { margin:0; font-family:-apple-system,"Segoe UI",sans-serif;
         background:var(--bg); color:var(--text); font-size:14px; }
  .wrap { display:grid; grid-template-columns:360px 1fr; gap:12px; padding:12px; }
  .panel { background:var(--panel); border:1px solid var(--border);
           border-radius:10px; padding:14px; }
  h2 { font-size:13px; margin:0 0 10px; color:var(--sub); font-weight:600;
       text-transform:uppercase; letter-spacing:.05em; }
  .k { display:flex; justify-content:space-between; padding:4px 0; border-bottom:1px dashed #21262d; }
  .k:last-child { border:none; }
  .k .v { font-family:"JetBrains Mono",Consolas,monospace; font-size:13px;
          color:var(--text); }
  .k .v.warn { color:var(--warn); }
  .k .v.err { color:var(--err); }
  .joint-row { display:flex; gap:6px; align-items:center; }
  .joint-row .name { width:24px; color:var(--sub); }
  .bar { flex:1; height:8px; background:#21262d; border-radius:4px;
         overflow:hidden; position:relative; }
  .bar > i { display:block; height:100%; background:var(--blue);
             transition:width .08s linear; }
  .bar.warn > i { background:var(--warn); }
  .bar.err > i { background:var(--err); }
  .bar > .label { position:absolute; inset:0; text-align:center; font-size:10px;
                  line-height:8px; color:#e6edf3aa; }
  .cam-wrap { position:relative; background:#000; border-radius:8px;
              overflow:hidden; aspect-ratio:4/3; display:flex; align-items:center;
              justify-content:center; color:#6e7681; }
  .cam-wrap img { width:100%; height:100%; object-fit:contain;
                  background:#000; display:block; }
  .cam-wrap .off { position:absolute; top:10px; left:10px; background:var(--err);
                   padding:2px 8px; border-radius:4px; font-size:11px; }
  .perception-empty { color:var(--sub); font-style:italic; }
  .perception-tag { display:inline-block; padding:2px 8px; margin:2px;
                    background:#21262d; border:1px solid var(--border);
                    border-radius:12px; font-size:12px; }
  .perception-tag .name { font-weight:600; }
  .perception-tag .pos { color:var(--sub); font-family:monospace; font-size:11px; }
  .ts { font-size:11px; color:var(--sub); margin-top:8px; }
  .badge { display:inline-block; padding:2px 8px; border-radius:10px;
           font-size:11px; font-weight:600; }
  .badge.ok { background:#0f3a1a; color:#3fb950; }
  .badge.warn { background:#3d2d07; color:#d29922; }
  .badge.err { background:#3d1214; color:#f85149; }
  .header { grid-column:1/-1; display:flex; justify-content:space-between;
            align-items:center; padding:8px 14px; }
  .header h1 { font-size:16px; margin:0; }
  .header .meta { color:var(--sub); font-size:12px; }
  @media (max-width:900px) { .wrap { grid-template-columns:1fr; } }
</style>
</head>
<body>
<div class="header">
  <h1>PiPER 真机运行时观测</h1>
  <div class="meta">
    <span class="badge" id="badge-conn">WebSocket 连接中…</span>
    <span id="badge-cam" class="badge">等待相机帧</span>
    <span id="badge-perc" class="badge">等待识别</span>
  </div>
  <div class="meta" style="margin-left:auto;align-items:center;gap:8px">
    <button onclick="doEstop()" title="软停：抓取循环50ms内停并保持当前位置"
      style="background:#da3633;color:#fff;font-size:24px;font-weight:700;padding:16px 36px;border:none;border-radius:10px;cursor:pointer">■ 急停</button>
    <button onclick="doEstopClear()" title="解除急停（复位软停标志）"
      style="background:#238636;color:#fff;font-size:14px;padding:10px 18px;border:none;border-radius:8px;cursor:pointer">解除</button>
  </div>
</div>
<div id="estop-state" style="text-align:center;padding:6px;color:#8b949e;font-size:13px">急停未触发 · 点击红色按钮软停（ESTOP 文件标志，不占 CAN）</div>

<div class="wrap">
  <!-- 左栏：状态 -->
  <div class="panel">
    <h2>机械臂状态</h2>
    <div class="k"><span>关节反馈</span><span class="v" id="joints-text">—</span></div>
    <div id="joint-bars"></div>
    <div class="k"><span>夹爪开度</span><span class="v" id="gripper">— mm</span></div>
    <div class="k"><span>arm_status</span><span class="v" id="arm-status">—</span></div>
    <div class="k"><span>末端 Z</span>
      <span class="v" id="ee-z">— m</span></div>
    <div class="k"><span>标定门禁</span><span class="v" id="calib">—</span></div>
    <div class="k"><span>广播器订阅数</span><span class="v" id="subs">—</span></div>
  </div>

  <!-- 右栏：画面 + 识别 -->
  <div>
    <div class="panel" style="margin-bottom:12px">
      <h2>实时画面（降采样 JPEG）</h2>
      <div class="cam-wrap">
        <img id="cam" alt="相机画面" style="display:none">
        <div class="off" id="cam-off">等待相机帧…</div>
      </div>
    </div>

    <div class="panel">
      <h2>识别结果</h2>
      <div id="perception" class="perception-empty">尚未识别到器械</div>
    </div>
  </div>
</div>

<script>
// ---- 关节限位用于画条（与 piper_driver.PHYS_LIMITS 同步） ----
const LIMITS = [[-154,154],[0,195],[-175,0],[-100,112],[-75,75],[-170,170]];
const JOINT_NAMES = ['J1','J2','J3','J4','J5','J6'];
const LIMIT_TOL = 3.0;

function barHtml(i, val) {
  if (val == null) return `<div class="joint-row"><span class="name">${JOINT_NAMES[i]}</span><div class="bar"><i></i><span class="label">—</span></div></div>`;
  const [lo, hi] = LIMITS[i];
  const pct = Math.max(0, Math.min(100, ((val - lo) / (hi - lo)) * 100));
  let cls = '', warn = null;
  if (val < lo + LIMIT_TOL || val > hi - LIMIT_TOL) cls = 'err';
  else if (val < lo + LIMIT_TOL + 5 || val > hi - LIMIT_TOL - 5) cls = 'warn';
  return `<div class="joint-row"><span class="name">${JOINT_NAMES[i]}</span><div class="bar ${cls}"><i style="width:${pct.toFixed(1)}%"></i><span class="label">${val.toFixed(1)}°</span></div></div>`;
}

function updateBars(joints) {
  document.getElementById('joint-bars').innerHTML =
    LIMITS.map((_, i) => barHtml(i, joints ? joints[i] : null)).join('');
  document.getElementById('joints-text').textContent =
    joints ? joints.map(v => v.toFixed(1)).join('°, ') + '°' : '—';
}

function setBadge(id, text, cls) {
  const el = document.getElementById(id);
  el.textContent = text;
  el.className = 'badge ' + cls;
}

// ---- 连接 WebSocket ----
// 注意：WS 端口由 dashboard.py 启动时注入，不能用 location.host（那是 HTTP 端口 8899）
// RuntimeBroadcast 跑在 demo_grasp 进程的 8765（可由 --ws-port 参数改）
const WS_PORT = __WS_PORT__;
let ws = null, _retry = 1000;
function connectWS() {
  const url = 'ws://' + location.hostname + ':' + WS_PORT + '/';
  setBadge('badge-conn', '连接中…（等待数据源进程）', 'warn');
  ws = new WebSocket(url);
  ws.onopen = () => { _retry = 1000; setBadge('badge-conn', 'WebSocket 已连接', 'ok'); };
  ws.onclose = () => {
    setBadge('badge-conn', 'WebSocket 断开（自动重连中…）', 'err');
    setBadge('badge-cam', '相机无信号', 'err');
    setTimeout(connectWS, _retry);
    _retry = Math.min(_retry * 2, 8000);
  };
  ws.onerror = () => {};
  ws.onmessage = handleMsg;
}
function handleMsg(ev) {
  let d; try { d = JSON.parse(ev.data); } catch { return; }
  if (d.kind === 'state') {
    updateBars(d.joints_deg);
    document.getElementById('gripper').textContent =
      d.gripper_mm != null ? d.gripper_mm.toFixed(1) + ' mm' : '—';
    const es = document.getElementById('arm-status');
    es.textContent = d.arm_status != null ? `arm_status=${d.arm_status}` : '—';
    es.className = 'v' + (d.arm_status && d.arm_status !== 0 ? ' err' : '');
    if (d.info && d.info.ee_z_m != null) {
      const el = document.getElementById('ee-z');
      const v = d.info.ee_z_m;
      el.textContent = v.toFixed(3) + ' m';
      el.className = 'v' + (v < 0.02 ? ' err' : '');
    }
    if (d.info && d.info.subscribers != null) {
      document.getElementById('subs').textContent = d.info.subscribers;
    }
    if (d.info && d.info.calib_status != null) {
      const el = document.getElementById('calib');
      el.textContent = d.info.calib_status;
      el.className = 'v' + (d.info.calib_status === 'done' ? '' : ' warn');
    }
  } else if (d.kind === 'camera') {
    if (d.jpeg) {
      const img = document.getElementById('cam');
      img.src = 'data:image/jpeg;base64,' + d.jpeg;
      img.style.display = 'block';
      document.getElementById('cam-off').style.display = 'none';
      setBadge('badge-cam', `相机 ${d.w}×${d.h}`, 'ok');
    }
  } else if (d.kind === 'perception') {
    // detect_tools() 返回 {类别名: {pos, yaw, conf, ...}}
    // data 是 {类别名: {...}}, 所以直接用 key 当类别名，不要读 p.class
    const data = d.data || {};
    const keys = Object.keys(data);
    const box = document.getElementById('perception');
    if (!keys.length) {
      box.className = 'perception-empty';
      box.textContent = '尚未识别到器械';
      setBadge('badge-perc', '未识别', 'warn');
    } else {
      box.className = '';
      box.innerHTML = keys.map(k => {
        const p = data[k] || {};
        const pos = p.pos ? p.pos.map(x => x.toFixed(3)).join(',') : '—';
        const conf = p.conf != null ? (p.conf * 100).toFixed(0) + '%' : '';
        return `<span class="perception-tag"><span class="name">${k}</span>
          <span class="pos">(${pos}) ${conf}</span></span>`;
      }).join(' ');
      setBadge('badge-perc', `${keys.length} 个器械`, 'ok');
    }
  }
}
connectWS();

// ---- 急停：写 ESTOP 文件标志（抓取循环 50ms 轮询软停，不占 CAN，不冲突） ----
function _estopUi(text, color){
  const el = document.getElementById('estop-state');
  el.textContent = text; el.style.color = color;
}
function doEstop(){
  fetch('/estop', {method:'POST'}).then(r=>r.text()).then(()=>{
    _estopUi('■ 已急停！臂软停并保持当前位置。排查后点「解除」复位。', '#da3633');
  }).catch(()=>_estopUi('急停请求发送失败（dashboard 连接异常），请直接断 24V 电源！', '#da3633'));
}
function doEstopClear(){
  fetch('/estop_clear', {method:'POST'}).then(()=>{
    _estopUi('急停已解除。', '#238636');
  });
}
</script>
</body>
</html>
"""


def _host_ipv4():
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("8.8.8.8", 80))
        ip = s.getsockname()[0]
        s.close()
        return ip
    except Exception:
        return "127.0.0.1"


# 启动时渲染好的完整 HTML（含注入的 WS 端口）；由 main() 赋值
_RENDERED_HTML = ""


class PageHandler(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path in ("/", "/index.html"):
            # 用模块级变量 _RENDERED_HTML（由 main() 启动时渲染好）
            body = _RENDERED_HTML.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        else:
            self.send_response(404)
            self.end_headers()

    def do_POST(self):
        # 急停走 ESTOP 文件标志（IPC，不占 CAN）。抓取/监控程序 50ms 轮询到即软停。
        from core import estop as estop_flag
        if self.path == "/estop":
            estop_flag.request("dashboard 控制台急停")
            body = b"estop"
        elif self.path == "/estop_clear":
            estop_flag.clear()
            body = b"clear"
        else:
            self.send_response(404); self.end_headers(); return
        self.send_response(200)
        self.send_header("Content-Type", "text/plain; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, fmt, *args):    # 静默，免得刷屏
        pass


def main(argv=None):
    global _RENDERED_HTML
    ap = argparse.ArgumentParser(description="真机运行时观测页面（本地 Web）")
    ap.add_argument("--port", type=int, default=8899,
                    help="HTTP 端口（默认 8899）")
    ap.add_argument("--ws-port", type=int, default=8765,
                    help="RuntimeBroadcast WebSocket 端口（默认 8765）")
    ap.add_argument("--no-open", action="store_true",
                    help="不自动开浏览器")
    args = ap.parse_args(argv)

    # 注入 WS 端口到 HTML 模板（前端不能从 HTTP URL 自动推断，因为 HTTP 和 WS 跑在不同端口）
    # 不能用 str.format：HTML 里的 CSS/JS 有大量花括号，会把 { } 当占位符
    _RENDERED_HTML = HTML_TEMPLATE.replace("__WS_PORT__", str(args.ws_port))

    # 启动 HTTP
    server = HTTPServer(("0.0.0.0", args.port), PageHandler)
    host = _host_ipv4()
    url = f"http://{host}:{args.port}/"
    print(f"[dashboard] HTTP 已启动  {url}")
    print(f"[dashboard] 期望订阅 WebSocket  ws://{host}:{args.ws_port}/")
    print("[dashboard] 真机模式先启动 demo_grasp（BROADCAST_STATE=1 默认开）。"
          "Ctrl+C 退出。")

    # 后台线程跑 HTTP（主线程留给可能的 WebSocket handler，如果以后要集成）
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    if not args.no_open:
        webbrowser.open(url)
    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        print("\n[dashboard] 退出")
        server.shutdown()


if __name__ == "__main__":
    sys.exit(main())
