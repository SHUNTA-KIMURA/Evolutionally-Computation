"""Self-contained offline questionnaires for friends; explicit JSON return/import."""
import base64
import hashlib
from io import BytesIO
from html import escape
import json
import re
import uuid
from pathlib import Path
from urllib.parse import urlsplit

import numpy as np

from .core import atomic_json, render
from .server import HTML
from .session import Session


def _data_url(image):
    buffer = BytesIO()
    image.save(buffer, format='PNG')
    return 'data:image/png;base64,' + base64.b64encode(buffer.getvalue()).decode()


BRIDGE = r'''
const portable=__PAYLOAD__;
const respondentKey='triangle-respondent-id';
let respondentId;
try{respondentId=localStorage.getItem(respondentKey);}catch(e){}
if(!respondentId||!/^[0-9a-f]{8}-[0-9a-f]{4}-4[0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}$/i.test(respondentId)){
 const bytes=crypto.getRandomValues(new Uint8Array(16));bytes[6]=(bytes[6]&15)|64;bytes[8]=(bytes[8]&63)|128;
 const hex=Array.from(bytes,b=>b.toString(16).padStart(2,'0')).join('');
 respondentId=hex.slice(0,8)+'-'+hex.slice(8,12)+'-'+hex.slice(12,16)+'-'+hex.slice(16,20)+'-'+hex.slice(20);
 try{localStorage.setItem(respondentKey,respondentId);}catch(e){}
}
const storageKey='triangle-survey-'+portable.id;
let saved=[];
try { saved=JSON.parse(localStorage.getItem(storageKey)||'[]'); } catch(e) {}
if(!Array.isArray(saved)||saved.length>portable.pairs.length)saved=[];
function localState(){return {mode:portable.mode,answered:saved.length,budget:portable.pairs.length,
 generation:0,version:saved.length,done:saved.length===portable.pairs.length};}
window.fetch=async function(path,options){
 if(path==='/api/state')return new Response(JSON.stringify(localState()));
 if(path==='/api/answer'){
  const a=JSON.parse(options.body);
  if(a.version!==saved.length||saved.length>=portable.pairs.length||!['left','right','tie','skip'].includes(a.choice))
   return new Response(JSON.stringify({error:'回答の状態が一致しません'}),{status:400});
  saved.push({index:saved.length,choice:a.choice,timestamp:new Date().toISOString()});
  try{localStorage.setItem(storageKey,JSON.stringify(saved));}catch(e){
   document.querySelector('#error').textContent='このブラウザでは途中保存ができません。ページを閉じずに回答し、最後に回答ファイルを保存してください。';}
  document.querySelector('#download').disabled=saved.length!==portable.pairs.length;
  return new Response(JSON.stringify(localState()));
 }
 throw Error('Unsupported offline request');
};
window.addEventListener('DOMContentLoaded',()=>{
 const download=document.createElement('button');download.id='download';download.textContent='回答ファイルを保存';
 download.disabled=saved.length!==portable.pairs.length;
 download.onclick=()=>{
  const blob=new Blob([JSON.stringify({survey_id:portable.id,respondent_id:respondentId,answers:saved},null,2)],{type:'application/json'});
  const url=URL.createObjectURL(blob),a=document.createElement('a');a.href=url;
  a.download=portable.filename.replace(/\.json$/,'')+'_'+respondentId+'.json';a.click();setTimeout(()=>URL.revokeObjectURL(url),1000);
 };
 document.querySelector('#done').textContent=portable.upload_url
  ?'回答ありがとうございました。以下の手順で回答を提出してください。'
  :'回答が終わりました。「回答ファイルを保存」を押し、保存したJSONファイルを依頼者に返してください。';
 document.querySelector('#done').appendChild(document.createElement('br'));document.querySelector('#done').appendChild(download);
 const identity=document.createElement('p');identity.textContent='匿名回答ID: '+respondentId;
 identity.className='note';document.querySelector('#done').appendChild(identity);
 if(portable.upload_url){
  const instructions=document.createElement('p');
  instructions.textContent='1. 上のボタンで回答JSONを保存してください。2. 下のリンクを開き、保存したJSONをアップロードしてください。';
  const upload=document.createElement('a');upload.href=portable.upload_url;
  upload.target='_blank';upload.rel='noopener noreferrer';
  upload.textContent=(portable.label||'この画像')+'の回答をGoogle Driveにアップロード';
  document.querySelector('#done').prepend(instructions);
  document.querySelector('#done').appendChild(document.createElement('br'));
  document.querySelector('#done').appendChild(upload);
 }
});
'''


def export_survey(directory, output, upload_url=None, label=None, overwrite=False):
    session = Session(directory)
    s = session.state
    if s['mode'] not in ('collect', 'evaluate') or s['answers']:
        raise ValueError('Export requires a fresh collect or evaluate session')
    output = Path(output)
    if output.exists() and not overwrite:
        raise ValueError('Survey output already exists')
    if upload_url and (urlsplit(upload_url).scheme != 'https' or not urlsplit(upload_url).netloc):
        raise ValueError('Upload destination must be an HTTPS URL')
    blueprint_path = session.directory / 'survey.json'
    if blueprint_path.exists():
        blueprint = json.loads(blueprint_path.read_text())
    else:
        rng = np.random.default_rng()
        rng.bit_generator.state = s['rng']
        pairs = [s['current']]
        for pair in s['pairs'][1:]:
            pair = list(pair)
            if rng.random() < .5:
                pair.reverse()
            pairs.append(pair)
        identity = dict(target=s['target_sha256'], participant=s['participant'],
                        mode=s['mode'], pool=s['pool'], pairs=pairs)
        identity_hash = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
        blueprint = dict(id=identity_hash, pairs=pairs)
        atomic_json(blueprint_path, blueprint)
    if upload_url is not None:
        blueprint['upload_url'] = upload_url
    if label is not None:
        blueprint['label'] = label
    images = [_data_url(render(g, session.target)) for g in s['pool']]
    slug = re.sub(r'[^a-zA-Z0-9_-]+', '_', output.stem).strip('_').lower() or 'triangle'
    slug = {'wave': 'hokusai'}.get(slug, slug)
    payload = dict(id=blueprint['id'], pairs=blueprint['pairs'], images=images,
                   filename=f'{slug}_answers_{blueprint["id"][:8]}.json',
                   target=_data_url(session.target), mode=s['mode'],
                   upload_url=blueprint.get('upload_url', ''), label=blueprint.get('label', ''))
    bridge = BRIDGE.replace('__PAYLOAD__', json.dumps(payload).replace('<', '\\u003c'))
    html = HTML.replace('<script>', '<script>' + bridge, 1).replace('__TOKEN__', '"offline"')
    html = html.replace('__CREDIT__', escape(s.get('credit', '')))
    html = html.replace('im.src=`/image/${slot}?v=${state.version}`;',
                        "im.src=slot==='target'?portable.target:portable.images[portable.pairs[state.version][slot==='left'?0:1]];")
    # No claims about on-disk persistence: exported HTML keeps progress in browser storage.
    html = html.replace('回答は1問ごとに保存されます。途中で閉じて、同じセッションを再開できます。',
                        '途中経過はこのブラウザに保存します。最後に回答ファイルを保存して依頼者に返してください。')
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(html, encoding='utf-8')
    atomic_json(blueprint_path, blueprint)
    print(f'Saved offline survey: {output} ({len(blueprint["pairs"])} questions)')


def import_answers(directory, source):
    session = Session(directory)
    blueprint = json.loads((session.directory / 'survey.json').read_text())
    data = json.loads(Path(source).read_text())
    answers = data.get('answers')
    if data.get('survey_id') != blueprint['id'] or not isinstance(answers, list):
        raise ValueError('Answer file belongs to another survey')
    if len(answers) != len(blueprint['pairs']):
        raise ValueError('Complete the questionnaire before importing')
    # Validate every record before changing anything on disk.
    for i, a in enumerate(answers):
        if not isinstance(a, dict) or type(a.get('index')) is not int or a['index'] != i or a.get('choice') not in ('left', 'right', 'tie', 'skip'):
            raise ValueError(f'Invalid answer at index {i}')
        if not isinstance(a.get('timestamp'), str):
            raise ValueError('Missing response timestamp')
    respondent = data.get('respondent_id')
    if respondent is not None:
        try:
            parsed = uuid.UUID(respondent)
        except (ValueError, AttributeError, TypeError):
            raise ValueError('Invalid respondent ID') from None
        if parsed.version != 4 or str(parsed) != respondent:
            raise ValueError('Invalid respondent ID')
        # Keep the shared questionnaire pristine; each response gets its own session.
        destination = session.directory / 'respondents' / respondent
        if destination.exists():
            raise ValueError('This respondent has already been imported; existing answers are preserved')
        destination.mkdir(parents=True)
        state = dict(session.state, participant=respondent, answers=[], version=0,
                     current=blueprint['pairs'][0])
        atomic_json(destination / 'session.json', state)
        session.target.save(destination / 'target.png')
        atomic_json(destination / 'survey.json', blueprint)
        atomic_json(destination / 'response.json', data)
        session = Session(destination)
    elif session.state['answers']:
        raise ValueError('Session already has answers; duplicate import is not allowed')
    for i, a in enumerate(answers):
        session.state['current'] = blueprint['pairs'][i]
        session.answer(i, a['choice'], persist=False)
        session.state['answers'][-1]['responded_at'] = a['timestamp']
    session.save()
    print(f'Imported {len(answers)} answers into {session.directory}')
    return session.directory
