const root = element.querySelector('#ss');
if (!root || root.dataset.started) return;
root.dataset.started = 'true';
const $ = id => root.querySelector('#ss-' + id);
const playback = root.classList.contains('ss-playback');
const pad = n => String(n).padStart(2,'0');
const splitNames = { train:'Training', validation:'Validation', test:'Held-out test' };
const labels = {available:'Available', occupied:'Occupied', with_belongings:'With belongings'};
const positions = ['Left', 'Center', 'Right'];
const views = [['chair_only','Chair only'], ['chair_and_table','Chair and table']];
let index = 54, session = 0, frame, predictions, mode = 'compare', version = 0, locked = false;

function lock() {
  locked = true;
  version++;
  frame = predictions = null;
  root.replaceChildren();
  location.replace('/logout');
}
function showMode(next) {
  mode = next;
  for (const name of ['scene','compare']) $(name).setAttribute('aria-pressed', String(mode === name));
  render();
}
function panel([view, title]) {
  const items = predictions?.[view];
  const count = items?.filter(p => p.label === 'available').length ?? '–';
  const pins = (items || []).map((p,i) =>
    `<span aria-hidden="true" class="ss-pin ss-${p.label}" style="left:${[18,51,82][i]}%">${i+1}</span>`).join('');
  const seats = (items || []).map((p,i) => {
    const score = p.confidence == null ? '' : `<small>${(100*p.confidence).toFixed(1)}%</small>`;
    const wrong = p.label !== frame.truth[i];
    const differs = predictions.chair_only[i].label !== predictions.chair_and_table[i].label;
    const falseAvailable = wrong && p.label === 'available';
    const flag = wrong ? `<span class="ss-flag ${falseAvailable?'ss-false':'ss-mismatch'}">${falseAvailable?'False available':'Label mismatch'}</span>` : '';
    return `<div class="ss-seat ss-${p.label}${differs?' ss-diff':''}"${differs?' aria-label="Models differ"':''}>
        <span class="ss-number">${i+1}</span><span class="ss-place">${positions[i]}</span>
        <strong>${labels[p.label]}</strong>${score}
        ${flag}
      </div>`;
  }).join('');
  return `<article>
    <div class="ss-head"><h3>${title}</h3><span><b>${count}</b> / 3 available</span></div>
    ${playback ? '' : `<div class="ss-photo"><img alt="${title} predictions on the clear study area" src="${frame.scene}">${pins}</div>`}
    <div class="ss-list">${seats || '<div class="ss-wait">Waiting for predictions</div>'}</div>
  </article>`;
}
function render() {
  if (!frame || locked) return;
  $('board').className = mode;
  $('board').innerHTML = mode === 'compare' ? views.map(panel).join('') :
    `<img class="ss-original" alt="Clear desk and chairs without prediction overlays" src="${frame.scene}">`;
}
function displayFrame(data) {
  frame = data;
  $('split').textContent = splitNames[data.split];
  $('truth').innerHTML = '<b>Annotated labels</b>' + data.truth.map((label, i) =>
    `<span class="ss-${label}"><i></i>${i+1} · ${labels[label]}</span>`).join('');
  if (playback) {
    const crop = data.approved;
    $('preview').innerHTML = crop ?
      `<figure class="ss-preview"><img src="${crop.src}" alt="Pixelated chair and table input for seat ${crop.seat}">
       <figcaption>Seat ${crop.seat} · ${positions[crop.seat-1]}<small>Chair and table · Pixelated model input</small></figcaption></figure>` :
      '<p class="ss-withheld">Saved labels only · Image withheld for privacy</p>';
    render();
    return;
  }
  $('crops').innerHTML = views.map(([view, title]) =>
    `<section><h3>${title}</h3><div class="ss-triplet">` + data.crops[view].map((src,i) =>
      `<figure><img width="224" height="224" src="${src}" alt="${title}, seat ${i+1} input">
       <figcaption>Seat ${i+1} · ${positions[i]}</figcaption></figure>`).join('') + '</div></section>').join('');
  $('inputs').hidden = false;
  render();
}
async function showStrip(s) {
  $('strip').innerHTML = Array.from({length:10},(_,i) =>
    `<button data-slot="${i}" aria-label="Photo ${i+1}" aria-pressed="${index%10===i}"><span>${pad(i+1)}</span></button>`).join('');
  if (playback) return;
  try {
    const photos = await server.fetch_strip(s);
    if (s !== session || locked) return;
    photos.forEach((src,i) => {
      const img = document.createElement('img');
      img.src = src;
      img.alt = '';
      $('strip').children[i].prepend(img);
    });
  } catch {
    // Numbered buttons remain usable if a thumbnail cannot be read.
  }
}
async function select(next) {
  if (locked) return;
  const request = ++version;
  index = playback ? 50 + ((next % 10) + 10) % 10 : (next + 60) % 60;
  if (playback) $('preview').replaceChildren();
  const s = Math.floor(index / 10) + 1;
  if (session !== s) {
    session = s;
    showStrip(s);
  }
  frame = predictions = null;
  $('board').replaceChildren();
  $('truth').replaceChildren();
  if (!playback) {
    $('inputs').hidden = true;
    $('crops').replaceChildren();
  }
  $('title').textContent = `Session ${pad(s)} / Photo ${pad(index%10+1)}`;
  $('split').textContent = '';
  for (const b of $('sessions').children) b.setAttribute('aria-pressed', String(+b.dataset.session === s));
  for (const b of $('strip').children) b.setAttribute('aria-pressed',String(+b.dataset.slot === index%10));
  const strip = $('strip');
  const child = strip.children[index%10];
  strip.scrollLeft = child.offsetLeft - strip.offsetLeft - (strip.clientWidth-child.offsetWidth)/2;
  $('status').textContent = 'Loading local photo…';
  try {
    const data = await server.fetch_frame(index);
    if (version !== request) return;
    displayFrame(data);
    $('status').textContent = data.split === 'test' ? 'Reading frozen predictions…' :
      'Running the frozen models on saved crops. The first load can take a moment…';
    const result = await server.fetch_predictions(index);
    if (version !== request) return;
    predictions = result;
    const differences = result.chair_only.filter((p,i)=> p.label !== result.chair_and_table[i].label).length;
    const note = data.split === 'test' ? 'Saved Session 06 predictions · Confidence was not recorded.' :
      'Live predictions on saved crops · Percentages are model confidence.';
    $('status').innerHTML = `<span>${note}</span><strong class="${differences?'ss-split':''}">${differences ? 'Models differ on '+differences+(differences===1?' seat':' seats') : 'Models agree on all seats'}</strong>`;
    render();
  } catch {
    if (version !== request) return;
    $('status').textContent = frame ? 'Predictions unavailable. Check the model files and local environment, then select the photo again.' :
      'Photo unavailable. Check the private dataset and sign in again if the session expired.';
    if (frame && !playback) showMode('scene');
  }
}
$('sessions').innerHTML = Array.from({length:6},(_,i) =>
  `<button data-session="${i+1}"><b>${pad(i+1)}</b> ${i<4?'Training':i===4?'Validation':'Held-out test'}</button>`).join('');
$('sessions').onclick = e => {
  const b = e.target.closest('button');
  if (b) select((Number(b.dataset.session)-1)*10);
};
$('strip').onclick = e => {
  const b = e.target.closest('button');
  if (b) select((session-1)*10+Number(b.dataset.slot));
};
$('prev').onclick = () => select(index-1);
$('next').onclick = () => select(index+1);
$('lock').onclick = lock;
$('compare').onclick = () => showMode('compare');
$('scene').onclick = () => showMode('scene');
if (playback) {
  $('sessions').replaceChildren();
  $('sessions').hidden = true;
  root.querySelector('.ss-mode').remove();
  root.querySelector('.ss-tag').textContent = 'Saved playback';
  root.querySelector('.ss-foot span').textContent = 'Session 06 · Saved predictions only';
  $('inputs').remove();
  const preview = document.createElement('div');
  preview.id = 'ss-preview';
  $('board').before(preview);
}
window.addEventListener('keydown', e => {
  if (!root.isConnected || locked || e.ctrlKey || e.metaKey || e.altKey) return;
  if (e.key === 'Escape') lock();
  if (e.key === 'ArrowLeft' || e.key === 'ArrowRight') {
    e.preventDefault();
    select(index + (e.key === 'ArrowLeft' ? -1 : 1));
  }
});
window.addEventListener('pageshow', e => {if (e.persisted) location.reload();});
select(index);
