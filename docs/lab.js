const el = id => document.getElementById(id);
const tests = model.tests.map(([text,expected]) => ({text,expected,...classify(text)}));
const misses = tests.filter(t => t.ranked[0].label !== t.expected);
let current;
function draw() {
  const threshold = el('threshold').value / 100;
  el('value').textContent = el('threshold').value + '%';
  const routed = tests.filter(t => !route(t,threshold).length);
  const stats = [[tests.length-misses.length+'/'+tests.length,'Correct predictions'],
    [routed.length,'Auto-routed'],[tests.length-routed.length,'Staff reviews'],
    [routed.filter(t=>misses.includes(t)).length,'Wrong auto-routes']];
  el('stats').innerHTML = stats.map(([n,title])=>'<div><strong>'+n+'</strong>'+title+'</div>').join('');
  el('errors').replaceChildren();
  for (const t of misses) {
    const p=document.createElement('p');
    p.textContent='“'+t.text+'” — Expected '+t.expected+', predicted '+t.ranked[0].label+
      (routed.includes(t)?'. Routed incorrectly.':'. Sent to staff.');
    el('errors').append(p);
  }
  if (!current) return;
  const reasons = route(current,threshold);
  el('badge').textContent = reasons.length?'Review required':'Auto-route demo';
  el('badge').style.background = reasons.length?'#ffdaad':'#cef495';
  el('team').textContent = current.matches?model.teams[current.ranked[0].label]:'Unassigned';
  el('why').textContent = reasons.join(' · ') || 'The score and lead both pass the rules.';
  el('scores').innerHTML = current.ranked.map(({label,score})=>{
    const pct=(score*100).toFixed(1)+'%';
    return '<div class="row"><span>'+label+'</span><span>'+pct+'</span></div>'+
      '<div class="track"><div class="fill" style="width:'+pct+'"></div></div>';
  }).join('');
}
function analyse() {
  if (!el('msg').value.trim()) return el('msg').focus();
  current=classify(el('msg').value);
  draw();
}
el('msg').oninput=()=>{
  current=null;
  el('team').textContent='Ready to analyse';
  for (const id of ['why','scores','badge']) el(id).replaceChildren();
};
for (const text of ['Move my booking','Where is my refund?','My key snapped','Can we stay this Saturday?','Terrible service','Any rooms available?']) {
  const button=document.createElement('button');
  button.textContent=text;
  button.onclick=()=>{el('msg').value=text;analyse()};
  el('examples').append(button);
}
el('run').onclick=analyse;
el('threshold').oninput=draw;
el('reset').onclick=()=>{el('threshold').value=55;draw()};
analyse();
