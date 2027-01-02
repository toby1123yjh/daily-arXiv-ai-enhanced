// A paper keeps its identity across daily lists, ranking changes and arXiv revisions.
const PaperViews = (() => {
  const key = `paper-views:${new URL('.', location.href).pathname}`;
  const normalize = id => String(id || '').trim().replace(/v\d+$/i, '');
  let ids = new Set();
  let persistent = true;

  function reload() {
    if (!persistent) return;
    try {
      const saved = JSON.parse(localStorage.getItem(key) || '[]');
      ids = new Set(Array.isArray(saved) ? saved : []);
    } catch {
      // Storage may be blocked. Keep tracking within this tab.
      persistent = false;
    }
  }

  function set(id, viewed = true) {
    const paperId = normalize(id);
    if (!paperId) return;
    reload();
    if (ids.has(paperId) === viewed) return;
    if (viewed) ids.add(paperId);
    else ids.delete(paperId);
    if (persistent) {
      try {
        localStorage.setItem(key, JSON.stringify([...ids]));
      } catch {
        persistent = false;
      }
    }
  }

  reload();
  window.addEventListener('storage', event => {
    if (event.key === key || event.key === null) {
      reload();
      window.dispatchEvent(new Event('paper-views-changed'));
    }
  });
  window.addEventListener('pageshow', event => {
    if (event.persisted) {
      reload();
      window.dispatchEvent(new Event('paper-views-changed'));
    }
  });
  return { has: id => ids.has(normalize(id)), set };
})();
