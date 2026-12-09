"""Blind three-way final survey; the private answer key stays outside docs/."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import secrets
import uuid

from PIL import Image

from .core import atomic_json, render, target_hash
from .portable import _data_url


INSTRUCTION = '一番元画像の特徴を残しつつ、見た目が好ましいものを選んでください。'
LABELS = {'geometry': '幾何学模様', 'cat': '猫', 'wave': '北斎'}

HTML = r'''<!doctype html><html lang="ja"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>三角近似の最終評価</title><style>
*{box-sizing:border-box}body{font-family:system-ui,sans-serif;margin:0;background:#f5f3ed;color:#202b2b;line-height:1.7}
main{max-width:1100px;margin:auto;padding:24px}h1{font-size:26px;margin:0 0 12px}.instruction{font-weight:700;font-size:20px}
.note{color:#536363}.target{margin:20px 0;text-align:center}.target img{max-width:100%;width:280px;height:210px;object-fit:contain}
.candidates{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:14px}
button{font:inherit;cursor:pointer;border:1px solid #8f9e9c;border-radius:12px;padding:13px 20px;background:white;color:inherit}
button:disabled{opacity:.5;cursor:default}.card{padding:12px;border:3px solid #d8dedb;text-align:center}
.card img{width:100%;height:230px;object-fit:contain;background:white}.card.selected{border-color:#006a65;background:#e6f4ef}
.card:focus-visible{outline:3px solid #006a65;outline-offset:3px}.card strong{display:block;font-size:20px}
.actions{display:flex;gap:14px;justify-content:center;flex-wrap:wrap;margin:25px 0}.primary{background:#006a65;color:white;border-color:#006a65}
progress{width:100%;accent-color:#006a65}#done{background:white;padding:24px;border-radius:16px}textarea{font:16px/1.8 system-ui;width:100%;min-height:240px;padding:16px;border:1px solid #9aa9a4;border-radius:10px}
#credit{font-size:12px;overflow-wrap:anywhere}#notice{color:#8b4a13}.enlarged{grid-template-columns:1fr}.enlarged .card img{height:360px}
@media(max-width:700px){main{padding:16px}.instruction{font-size:18px}.candidates{gap:6px}.card{padding:5px}.card img{height:clamp(100px,27vw,180px)}.target img{height:160px;width:220px}h1{font-size:23px}.enlarged .card img{height:300px}}
</style><main><h1>三角近似の最終評価</h1>
<p class="instruction">__INSTRUCTION__</p>
<p class="note">元画像と3つの候補を見比べ、最も当てはまる1つを選んでください。正解はありません。3画像・各1問、合計3問です。</p>
<p id="notice" role="status"></p><section id="work">
<p id="status" aria-live="polite"></p><progress id="progress" max="3" value="0"></progress>
<div class="target"><strong id="question"></strong><br><img id="target" alt="元画像"></div>
<div class="candidates" id="candidates" role="group" aria-label="比較する3つの候補"></div>
<div class="actions"><button id="zoom">大きく並べて見る</button><button id="back">前の画像へ</button><button class="primary" id="next" disabled>この候補を選んで次へ</button></div>
<p class="note">候補を選ぶと枠が緑色になります。確認してから次へ進んでください。途中経過は同じブラウザに保存します。</p>
<p class="note" id="credit"></p></section>
<section id="done" hidden><h2>回答ありがとうございました</h2>
<p>「返信文をコピー」を押して、依頼者へのメッセージに貼り付けて送ってください。角括弧内の回答コードも含めて返信してください。</p>
<label for="reply">あなたが選んだ回答</label><textarea id="reply" readonly spellcheck="false"></textarea>
<div class="actions"><button class="primary" id="copy">返信文をコピー</button><button id="review">回答を見直す</button></div><p id="copy-status" aria-live="polite"></p></section>
<script>
const survey=__PAYLOAD__;
function shuffle(values){const result=[...values];for(let i=result.length-1;i>0;i--){const j=Math.floor(crypto.getRandomValues(new Uint32Array(1))[0]/4294967296*(i+1));[result[i],result[j]]=[result[j],result[i]];}return result;}
let respondentId;try{respondentId=localStorage.getItem('triangle-respondent-id');}catch(e){}
if(!respondentId||!/^[0-9a-f]{8}-[0-9a-f]{4}-4[0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}$/i.test(respondentId)){
 const bytes=crypto.getRandomValues(new Uint8Array(16));bytes[6]=(bytes[6]&15)|64;bytes[8]=(bytes[8]&63)|128;
 const hex=Array.from(bytes,b=>b.toString(16).padStart(2,'0')).join('');
 respondentId=hex.slice(0,8)+'-'+hex.slice(8,12)+'-'+hex.slice(12,16)+'-'+hex.slice(16,20)+'-'+hex.slice(20);
 try{localStorage.setItem('triangle-respondent-id',respondentId);}catch(e){}
}
const key='triangle-final-'+survey.id;let state;
try{state=JSON.parse(localStorage.getItem(key)||'null');}catch(e){}
function valid(s){return s&&Array.isArray(s.order)&&s.order.length===survey.questions.length&&new Set(s.order).size===s.order.length&&survey.questions.every(q=>s.order.includes(q.id)&&Array.isArray(s.layouts?.[q.id])&&s.layouts[q.id].length===3&&new Set(s.layouts[q.id]).size===3&&q.candidates.every(c=>s.layouts[q.id].includes(c.code)))&&s.choices&&Object.entries(s.choices).every(([id,code])=>survey.questions.find(q=>q.id===id)?.candidates.some(c=>c.code===code))&&Number.isInteger(s.position)&&s.position>=0&&s.position<=survey.questions.length;}
if(!valid(state)){state={order:shuffle(survey.questions.map(q=>q.id)),layouts:{},choices:{},position:0};for(const q of survey.questions)state.layouts[q.id]=shuffle(q.candidates.map(c=>c.code));}
function save(){try{localStorage.setItem(key,JSON.stringify(state));}catch(e){document.querySelector('#notice').textContent='途中保存ができません。このページを閉じずに回答し、最後に返信文をコピーしてください。';}}
function replyText(){const lines=['三角近似の最終評価','評価セット：'+survey.id,'回答ID：'+respondentId];for(const q of survey.questions){const code=state.choices[q.id];const letter='ABC'[state.layouts[q.id].indexOf(code)];lines.push(q.label+'：'+letter+'［'+code+'］');}return lines.join('\n');}
function show(){
 const done=state.position===survey.questions.length;
 document.querySelector('#work').hidden=done;document.querySelector('#done').hidden=!done;
 if(done){document.querySelector('#reply').value=replyText();return;}
 const q=survey.questions.find(q=>q.id===state.order[state.position]);
 document.querySelector('#question').textContent=q.label+'の元画像';document.querySelector('#target').src=q.target;
 document.querySelector('#status').textContent=(state.position+1)+' / '+survey.questions.length+' 問：'+q.label;
 document.querySelector('#progress').value=Object.keys(state.choices).length;
 document.querySelector('#credit').textContent=q.credit;
 const container=document.querySelector('#candidates');container.replaceChildren();
 state.layouts[q.id].forEach((code,index)=>{const c=q.candidates.find(c=>c.code===code);const letter='ABC'[index];
  const button=document.createElement('button');button.className='card'+(state.choices[q.id]===code?' selected':'');button.dataset.code=code;
  button.setAttribute('aria-label','候補'+letter+'を選ぶ');button.setAttribute('aria-pressed',String(state.choices[q.id]===code));
  const image=document.createElement('img');image.src=c.image;image.alt='候補'+letter;
  const title=document.createElement('strong');title.textContent='候補'+letter;button.append(image,title);
  button.onclick=()=>{state.choices[q.id]=code;save();show();};container.appendChild(button);
 });
 document.querySelector('#next').disabled=!state.choices[q.id];document.querySelector('#back').disabled=state.position===0;
 document.querySelector('#next').textContent=state.position===survey.questions.length-1?'この候補を選んで回答を完了':'この候補を選んで次へ';
}
document.querySelector('#next').onclick=()=>{const id=state.order[state.position];if(!state.choices[id])return;state.position++;save();show();window.scrollTo(0,0);};
document.querySelector('#back').onclick=()=>{if(state.position>0){state.position--;save();show();window.scrollTo(0,0);}};
document.querySelector('#review').onclick=()=>{state.position=0;save();show();window.scrollTo(0,0);};
document.querySelector('#zoom').onclick=()=>{const enlarged=document.querySelector('#candidates').classList.toggle('enlarged');document.querySelector('#zoom').textContent=enlarged?'3つを横に並べる':'大きく並べて見る';};
document.querySelector('#copy').onclick=async()=>{const text=document.querySelector('#reply').value;try{await navigator.clipboard.writeText(text);document.querySelector('#copy-status').textContent='コピーしました。メッセージに貼り付けて送ってください。';}catch(e){document.querySelector('#reply').select();document.querySelector('#copy-status').textContent='文章を選択しました。コピーしてメッセージに貼り付けてください。';}};
save();show();
</script></main></html>'''


def build(experiment, prepared, manifest_path, output, seed=6):
    experiment, prepared = Path(experiment), Path(prepared)
    manifest_path, output = Path(manifest_path), Path(output)
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text())
        if manifest['seed'] != seed:
            raise ValueError('Existing manifest has a different seed; create a new evaluation set')
    else:
        questions, codes = [], set()
        for name, label in LABELS.items():
            session = json.loads((prepared / name / 'iec/session.json').read_text())
            if session['current'] is not None or len(session['answers']) != session['budget']:
                raise ValueError(f'IEC is not complete: {name}')
            target_path = experiment / name / 'pooled/target.png'
            target = Image.open(target_path).convert('RGB')
            candidates = []
            sources = [('ga', experiment / name / f'ga_seed{seed}'),
                       ('iec', prepared / name / 'iec/iec'),
                       ('rlhf', experiment / name / f'rlhf_seed{seed}')]
            for method, directory in sources:
                item = json.loads((directory / 'best.json').read_text())
                if item['target_sha256'] != target_hash(target):
                    raise ValueError(f'Target mismatch: {directory}')
                path = directory / 'best.png'
                with Image.open(path) as image:
                    if image.convert('RGB').tobytes() != render(item['genome'], target).tobytes():
                        raise ValueError(f'Stale rendered candidate: {path}')
                while True:
                    code = ''.join(secrets.choice('ABCDEFGHJKLMNPQRSTUVWXYZ23456789') for _ in range(4))
                    if code not in codes:
                        codes.add(code)
                        break
                candidates.append(dict(code=code, method=method, path=str(path.resolve()),
                                       sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
            questions.append(dict(id=name, label=label, target_path=str(target_path.resolve()),
                                  target_hash=target_hash(target), credit=session.get('credit', ''), candidates=candidates))
        manifest = dict(schema='triangle-final-1', survey_id=secrets.token_hex(8), seed=seed,
                        instruction=INSTRUCTION, questions=questions,
                        selection='Fixed seed 6 was the representative seed before final evaluation; no ranking by final votes.')
        manifest_path.parent.mkdir(parents=True, exist_ok=True)
        atomic_json(manifest_path, manifest)
    public = dict(id=manifest['survey_id'], questions=[])
    for q in manifest['questions']:
        target = Image.open(q['target_path']).convert('RGB')
        if target_hash(target) != q['target_hash']:
            raise ValueError('Target changed since evaluation manifest was created')
        candidates = []
        for item in q['candidates']:
            path = Path(item['path'])
            if hashlib.sha256(path.read_bytes()).hexdigest() != item['sha256']:
                raise ValueError('Candidate changed; create a new evaluation set')
            candidates.append(dict(code=item['code'], image=_data_url(Image.open(path).convert('RGB'))))
        # Even source order is shuffled; no method identifiers enter the public payload.
        secrets.SystemRandom().shuffle(candidates)
        public['questions'].append(dict(id=q['id'], label=q['label'], target=_data_url(target),
                                         credit=q['credit'], candidates=candidates))
    payload = json.dumps(public, ensure_ascii=False).replace('<', '\\u003c')
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(HTML.replace('__INSTRUCTION__', INSTRUCTION).replace('__PAYLOAD__', payload), encoding='utf-8')
    print(f'Built blind final evaluation: {output}; private answer key: {manifest_path}')
    return manifest


def decode_reply(manifest, text):
    if not re.search(r'^評価セット[：:]\s*' + re.escape(manifest['survey_id']) + r'\s*$', text, re.M):
        raise ValueError('Reply belongs to another evaluation set')
    found = re.search(r'^回答ID[：:]\s*([0-9a-f-]{36})\s*$', text, re.M | re.I)
    if not found:
        raise ValueError('Missing anonymous respondent ID')
    try:
        respondent = uuid.UUID(found[1])
    except ValueError:
        raise ValueError('Invalid respondent ID') from None
    if respondent.version != 4:
        raise ValueError('Invalid respondent ID')
    result = []
    for q in manifest['questions']:
        pattern = '^' + re.escape(q['label']) + r'[：:]\s*([ABC])\s*[［\[]([A-Z2-9]{4})[］\]]\s*$'
        match = re.search(pattern, text, re.M)
        if not match:
            raise ValueError(f'Missing or invalid selection: {q["label"]}')
        candidate = next((c for c in q['candidates'] if c['code'] == match[2]), None)
        if candidate is None:
            raise ValueError(f'Unknown answer code: {q["label"]}')
        result.append(dict(target=q['id'], displayed_choice=match[1], code=match[2], method=candidate['method']))
    return dict(survey_id=manifest['survey_id'], respondent_id=str(respondent), answers=result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    preparing = sub.add_parser('build')
    preparing.add_argument('--experiment', default='results/triangle_experiment_20261210')
    preparing.add_argument('--prepared', default='results/triangle_ready')
    preparing.add_argument('--manifest', default='results/triangle_final_evaluation_20261210/manifest.json')
    preparing.add_argument('--output', default='docs/final/index.html')
    preparing.add_argument('--seed', type=int, default=6)
    decoding = sub.add_parser('decode')
    decoding.add_argument('--manifest', required=True)
    decoding.add_argument('--reply', required=True)
    decoding.add_argument('--output', required=True)
    args = parser.parse_args()
    try:
        if args.command == 'build':
            build(args.experiment, args.prepared, args.manifest, args.output, args.seed)
        else:
            output = Path(args.output)
            if output.exists():
                raise ValueError('Output already exists; existing responses will not be overwritten')
            decoded = decode_reply(json.loads(Path(args.manifest).read_text()), Path(args.reply).read_text())
            output.parent.mkdir(parents=True, exist_ok=True)
            atomic_json(output, decoded)
    except (ValueError, FileNotFoundError) as exc:
        parser.error(str(exc))


if __name__ == '__main__':
    main()
