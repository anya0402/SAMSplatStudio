// window.SAMSplat: talks to the SuperSplat editor iframe by postMessage (protocol: channel 'samsplat').
(() => {
  const FRAME = 'samsplat-editor-frame';
  const LONG = ['loadScene', 'importFurniture', 'exportScene'];
  const frame = () => document.getElementById(FRAME);
  const pending = {};  // request id -> {resolve, reject, timer}
  let counter = 0, ready = false, resolveReady, readyPromise, sceneId = null, lastStatus = null;
  let lost = false;  // the editor reloaded after a scene was loaded, so that scene is gone

  function reset() {  // called at start and whenever the iframe reloads
    if (sceneId) { lost = true; console.warn('SAMSplat: the editor reloaded; its scene is gone.'); }
    ready = false; sceneId = null; lastStatus = null;
    readyPromise = new Promise(r => { resolveReady = r; });
  }
  function markReady() { ready = true; resolveReady(); }
  // The editor reports which scene it holds. Trust that too: a slow room download (big file over an
  // SSH tunnel) can outlast the loadScene timeout while the editor still finishes loading.
  function setStatus(s) { lastStatus = s; if (s && s.sceneId) { sceneId = s.sceneId; lost = false; } }

  window.addEventListener('message', e => {
    const f = frame(), m = e.data;
    if (e.origin !== location.origin || !f || e.source !== f.contentWindow) return;
    if (!m || m.channel !== 'samsplat') return;
    if (m.type === 'ready') markReady();
    else if (m.type === 'status') setStatus(m.payload);
    else if (pending[m.id]) {
      const p = pending[m.id];
      delete pending[m.id];
      clearTimeout(p.timer);
      if (m.ok) p.resolve(m.payload || {});
      else p.reject(new Error(m.error?.message || 'Editor request failed'));
    }
  });

  function send(type, payload, ms) {
    return new Promise((resolve, reject) => {
      const f = frame();
      if (!f) return reject(new Error('The editor frame is not on the page.'));
      const id = 'r' + (++counter);
      const timer = setTimeout(() => {
        delete pending[id];
        reject(new Error(`The editor did not answer '${type}' within ${ms / 1000} s.`));
      }, ms);
      pending[id] = { resolve, reject, timer };
      f.contentWindow.postMessage({ channel: 'samsplat', id, type, payload }, location.origin);
    });
  }

  async function request(type, payload = {}) {
    if (!ready) await Promise.race([readyPromise, new Promise(r => setTimeout(r, 30000))]);
    if (!ready) throw new Error('The editor is not ready. Is /editor/ built and loading?');
    if (type !== 'loadScene' && type !== 'getStatus') {
      // Not sure which scene the editor has? Ask it before giving up.
      if (!sceneId) setStatus(await send('getStatus', {}, 30000).catch(() => lastStatus));
      if (!sceneId) throw new Error(lost
        ? 'The editor reloaded and lost the scene (often the browser ran out of GPU memory). Click Load scene again.'
        : 'The editor has no scene yet. If the room is still loading, wait until it appears; otherwise click Load scene.');
      payload = { ...payload, sceneId };
    }
    if (type === 'exportScene') payload.uploadUrl = `/api/scenes/${sceneId}/export`;
    const result = await send(type, payload, LONG.includes(type) ? 15 * 60000 : 30000);  // big files over a tunnel are slow
    if (type === 'loadScene') { sceneId = payload.sceneId; lost = false; }
    if (type !== 'getStatus') setStatus(await send('getStatus', {}, 30000).catch(() => lastStatus));
    return result;
  }

  reset();
  let watched = null;  // the iframe element we listen to (Gradio may also re-create it)
  setInterval(() => {  // Gradio creates the iframe after this script runs, so find it here
    const f = frame();
    if (f && f !== watched) { watched = f; f.addEventListener('load', reset); }
    if (f && !ready) send('ping', {}, 3000).then(markReady, () => {});
  }, 1000);

  window.SAMSplat = {
    request,
    status: () => lastStatus,
    isReady: () => ready,
    lostScene: () => lost,
    // For Gradio js handlers: never throws, resolves to a JSON string {ok, result} or {ok, error}
    run: async (type, payload) => {
      try { return JSON.stringify({ ok: true, result: await request(type, payload) }); }
      catch (e) { return JSON.stringify({ ok: false, error: e.message }); }
    },
  };
})();
