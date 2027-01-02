// A paper keeps its identity across daily lists, ranking changes and arXiv revisions.
const PaperViews = (() => {
  const key = `paper-views:${new URL('.', location.href).pathname}`;
  const normalize = id => String(id || '').trim().replace(/v\d+$/i, '');
  const has = id => ids.has(normalize(id));
  let ids = new Set();
  let persistent = true;
  let filter = 'all';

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

  function updateStatus(button, seen) {
    if (button.getAttribute('aria-pressed') === String(seen)) return;
    button.setAttribute('aria-pressed', String(seen));
    button.textContent = seen ? '已读' : '未读';
    button.title = seen ? '标为未读' : '标为已读';
  }

  function bindStatus(button, id, onChange) {
    updateStatus(button, has(id));
    button.onclick = event => {
      event.stopPropagation();
      set(id, !has(id));
      updateStatus(button, has(id));
      if (onChange) onChange();
    };
  }

  function opened(id) {
    set(id);
    const button = document.getElementById('modalViewStatus');
    button.dataset.paperId = id;
    bindStatus(button, id);
  }

  function initFilter(refresh) {
    const buttons = document.querySelectorAll('#viewFilter [data-view]');
    buttons.forEach(button => {
      button.addEventListener('click', () => {
        filter = button.dataset.view;
        buttons.forEach(other => {
          other.classList.toggle('active', other === button);
          other.setAttribute('aria-pressed', String(other === button));
        });
        refresh();
      });
    });
    window.addEventListener('paper-views-changed', refresh);
  }

  function filterCards(container, papers) {
    const cards = container.querySelectorAll('.paper-card');
    let seenCount = 0;
    const visiblePapers = papers.filter((paper, i) => {
      const seen = has(paper.id);
      if (seen) seenCount++;
      const visible = filter === 'all' || filter === (seen ? 'seen' : 'unseen');
      const card = cards[i];
      card.hidden = !visible;
      card.classList.toggle('is-seen', seen);
      updateStatus(card.querySelector('.view-status'), seen);
      return visible;
    });
    document.getElementById('seenCount').textContent = seenCount;
    document.getElementById('unseenCount').textContent = papers.length - seenCount;
    const empty = container.querySelector('.view-empty');
    empty.hidden = visiblePapers.length > 0;
    if (!empty.hidden) {
      empty.textContent = !papers.length ? '没有符合筛选条件的论文。'
        : filter === 'unseen' ? '当前列表里的论文都已读。' : '当前列表里还没有已读论文。';
    }
    return visiblePapers;
  }

  function sync() {
    reload();
    const button = document.getElementById('modalViewStatus');
    if (button?.dataset.paperId) updateStatus(button, has(button.dataset.paperId));
    window.dispatchEvent(new Event('paper-views-changed'));
  }

  reload();
  window.addEventListener('storage', event => {
    if (event.key === key || event.key === null) sync();
  });
  window.addEventListener('pageshow', event => {
    if (event.persisted) sync();
  });
  return { has, opened, bindStatus, updateStatus, initFilter, filterCards };
})();
