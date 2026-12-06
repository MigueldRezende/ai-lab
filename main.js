/* App shell: switches between Lessons, Data Lab and the RL Black Box, and redraws charts on resize or theme change. */
const area = () => (location.hash === '#data' ? 'data' : location.hash === '#rl' ? 'rl' : 'lessons');
let shownArea = null;
function showArea() {
  const a = area();
  if (shownArea === 'lessons' && a !== 'lessons' && S.T?.running) pauseTraining();
  if (shownArea === 'data' && a !== 'data' && DL.T?.running) dPause();
  shownArea = a;
  $('lessonsView').hidden = a !== 'lessons';
  $('dataView').hidden = a !== 'data';
  $('rlView').hidden = a !== 'rl';
  $('progress').hidden = a !== 'lessons';
  $('tagline').textContent = a === 'data' ? 'Bring your own data, train on it, and see if the model holds up elsewhere.' : a === 'rl' ? 'Pit RL algorithms and training curricula against each other on levels they have never seen.' : 'Build models, train them, and find out which one wins.';
  document.querySelectorAll('.area').forEach((el) => el.setAttribute('aria-current', el.dataset.area === a ? 'page' : 'false'));
  if (a === 'data') initDataLab().then(dataRedraw);
  else if (a === 'rl') { initRLBox(); rbRenderAll(); }
  else lessonsRedraw();
}
function redrawAll() { readColors(); const a = area(); if (a === 'data') dataRedraw(); else if (a === 'rl') rbRedraw(); else lessonsRedraw(); }

window.addEventListener('hashchange', showArea);
let resizeQueued = false;
new ResizeObserver(() => { if (resizeQueued) return; resizeQueued = true; requestAnimationFrame(() => { resizeQueued = false; redrawAll(); }); }).observe(document.querySelector('.wrap'));
matchMedia('(prefers-color-scheme: dark)').addEventListener('change', redrawAll);
new MutationObserver(redrawAll).observe(document.documentElement, { attributes: true, attributeFilter: ['data-theme'] });
document.fonts?.ready.then(redrawAll);

readColors();
initLessons();
showArea();
