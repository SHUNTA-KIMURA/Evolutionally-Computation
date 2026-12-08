"""Local-only UI; no account, third-party scripts or upload."""
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from io import BytesIO
from html import escape
import json
import secrets
import threading
from urllib.parse import parse_qs, urlsplit

from .session import Session


HTML = r'''<!doctype html><html lang="ja"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>三角近似の比較</title><style>
body{font-family:system-ui,sans-serif;background:#f5f3ed;color:#202b2b;max-width:900px;margin:auto;padding:24px}
h1{font-size:24px} .note{color:#536363;line-height:1.7}img{object-fit:contain;image-rendering:auto;background:white}
#target{width:160px;height:130px} .pair{display:grid;grid-template-columns:1fr 1fr;gap:16px;margin:24px 0}
.card{background:white;border:2px solid #ddd;border-radius:16px;padding:12px;cursor:pointer;color:inherit}
.card img{width:100%;height:260px}.card:focus,.card:hover{border-color:#006a65}
button{font:inherit;padding:14px;border-radius:10px;border:1px solid #aaa;cursor:pointer}
.actions{display:flex;gap:12px;justify-content:center}progress{width:100%;accent-color:#006a65}
#error{color:#a32626}#done{padding:30px;background:white;border-radius:16px}
@media(max-width:560px){body{padding:12px}.pair{gap:8px}.card img{height:175px}.card{padding:6px}}
</style><h1>三角近似の比較</h1>
<p class="note">元画像の特徴を残しつつ、見た目が好ましいと感じる方を選んでください。正解はありません。</p>
<div><img id="target" alt="元画像"><p id="status" aria-live="polite"></p><progress id="progress"></progress></div>
<div id="work"><div class="pair">
<button class="card" data-choice="left"><img id="left" alt="候補A"><br>Aを選ぶ <small>←</small></button>
<button class="card" data-choice="right"><img id="right" alt="候補B"><br>Bを選ぶ <small>→</small></button></div>
<div class="actions"><button data-choice="tie">同程度</button><button data-choice="skip">判断できない</button></div>
<p class="note">回答は1問ごとに保存されます。途中で閉じて、同じセッションを再開できます。</p></div>
<div id="done" hidden>回答はすべて保存されました。ご協力ありがとうございました。</div><p id="error" role="alert"></p>
<p class="note" style="font-size:12px;overflow-wrap:anywhere">__CREDIT__</p><script>
let state, busy=true; const token=__TOKEN__;
async function refresh(){
 const r=await fetch('/api/state',{cache:'no-store'}); if(!r.ok)throw Error('読み込みに失敗しました');state=await r.json();
 document.querySelector('#status').textContent=`${state.answered} / ${state.budget} 問 回答済み`;
 const p=document.querySelector('#progress');p.max=state.budget;p.value=state.answered;
 document.querySelector('#work').hidden=state.done;document.querySelector('#done').hidden=!state.done;
 const slots=state.done?['target']:['target','left','right'];
 await Promise.all(slots.map(slot=>new Promise((resolve,reject)=>{const im=document.getElementById(slot);im.onload=resolve;im.onerror=()=>reject(Error('画像を読み込めません。再読み込みしてください。'));im.src=`/image/${slot}?v=${state.version}`;})));
 busy=false;document.querySelectorAll('button').forEach(b=>b.disabled=false);
}
async function answer(choice){
 if(busy||!state||state.done)return;busy=true;document.querySelectorAll('button').forEach(b=>b.disabled=true);
 try{const r=await fetch('/api/answer',{method:'POST',headers:{'Content-Type':'application/json','X-Session-Token':token},
 body:JSON.stringify({version:state.version,choice})});const data=await r.json();if(!r.ok)throw Error(data.error);await refresh();}
 catch(e){document.querySelector('#error').textContent=e.message+' 必要なら再読み込みしてください。';}
}
document.querySelectorAll('[data-choice]').forEach(b=>b.onclick=()=>answer(b.dataset.choice));
document.addEventListener('keydown',e=>{if(e.repeat)return;if(e.key==='ArrowLeft'){e.preventDefault();answer('left');}if(e.key==='ArrowRight'){e.preventDefault();answer('right');}});
document.querySelectorAll('button').forEach(b=>b.disabled=true);
refresh().catch(e=>document.querySelector('#error').textContent=e.message);
</script></html>'''


def make_server(directory, port=8766):
    session = Session(directory)
    lock = threading.Lock()
    token = secrets.token_urlsafe(32)

    class Handler(BaseHTTPRequestHandler):
        def send(self, code, content, content_type='application/json'):
            if isinstance(content, dict):
                content = json.dumps(content, ensure_ascii=False).encode()
            elif isinstance(content, str):
                content = content.encode()
            self.send_response(code)
            self.send_header('Content-Type', content_type)
            self.send_header('Content-Length', str(len(content)))
            self.send_header('Cache-Control', 'no-store')
            self.send_header('X-Content-Type-Options', 'nosniff')
            self.end_headers()
            self.wfile.write(content)

        def do_GET(self):
            url = urlsplit(self.path)
            try:
                with lock:
                    if url.path == '/':
                        page = HTML.replace('__TOKEN__', json.dumps(token)).replace('__CREDIT__', escape(session.state.get('credit', '')))
                        return self.send(200, page, 'text/html; charset=utf-8')
                    if url.path == '/api/state':
                        return self.send(200, session.public())
                    if url.path.startswith('/image/'):
                        version = int(parse_qs(url.query)['v'][0])
                        image = session.image(url.path.split('/')[-1], version)
                        buffer = BytesIO()
                        image.save(buffer, format='PNG')
                        return self.send(200, buffer.getvalue(), 'image/png')
                self.send(404, dict(error='Not found'))
            except (ValueError, KeyError, IndexError) as e:
                self.send(400, dict(error=str(e)))

        def do_POST(self):
            if self.path != '/api/answer':
                return self.send(404, dict(error='Not found'))
            if self.headers.get('X-Session-Token') != token:
                return self.send(403, dict(error='Invalid session token'))
            try:
                length = int(self.headers.get('Content-Length', '0'))
                if not 0 < length <= 2048:
                    raise ValueError('Invalid request size')
                data = json.loads(self.rfile.read(length))
                if not isinstance(data, dict):
                    raise ValueError('Invalid answer')
                with lock:
                    self.send(200, session.answer(data.get('version'), data.get('choice')))
            except (ValueError, TypeError) as e:
                self.send(400, dict(error=str(e)))

        def log_message(self, *args):
            pass

    return ThreadingHTTPServer(('127.0.0.1', port), Handler)


def serve(directory, port=8766):
    server = make_server(directory, port)
    print(f'Open http://127.0.0.1:{server.server_port} (Ctrl-C to stop; answers are saved)', flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
