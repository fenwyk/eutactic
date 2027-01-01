(function () {
  var THEME_KEY = 'eutactic-docs-theme';

  function applyTheme(mode) {
    document.documentElement.setAttribute('data-theme', mode);
    var btn = document.getElementById('theme-toggle-btn');
    if (btn) {
      btn.setAttribute('aria-label', mode === 'dark' ? 'Switch to light theme' : 'Switch to dark theme');
      btn.textContent = mode === 'dark' ? 'Light' : 'Dark';
    }
  }

  function announce(msg) {
    var live = document.getElementById('site-live-region');
    if (!live) return;
    live.textContent = '';
    setTimeout(function () { live.textContent = msg; }, 20);
  }

  var saved = null;
  try { saved = localStorage.getItem(THEME_KEY); } catch (_) {}
  var initial = saved || (window.matchMedia && window.matchMedia('(prefers-color-scheme: light)').matches ? 'light' : 'dark');
  applyTheme(initial);

  document.addEventListener('DOMContentLoaded', function () {
    applyTheme(document.documentElement.getAttribute('data-theme') || initial);

    var themeBtn = document.getElementById('theme-toggle-btn');
    if (themeBtn) {
      themeBtn.addEventListener('click', function () {
        var next = document.documentElement.getAttribute('data-theme') === 'dark' ? 'light' : 'dark';
        applyTheme(next);
        try { localStorage.setItem(THEME_KEY, next); } catch (_) {}
        announce('Switched to ' + next + ' theme.');
      });
    }

    // Mobile docs sidebar toggle with ARIA expanded state and Escape dismissal
    var menuBtn = document.getElementById('mobile-menu-btn');
    var sidebar = document.getElementById('docs-sidebar');
    function setSidebarOpen(open) {
      if (!menuBtn || !sidebar) return;
      sidebar.classList.toggle('open', open);
      menuBtn.setAttribute('aria-expanded', open ? 'true' : 'false');
      if (open) {
        var firstLink = sidebar.querySelector('a');
        if (firstLink) firstLink.focus();
      }
    }
    if (menuBtn && sidebar) {
      menuBtn.setAttribute('aria-expanded', 'false');
      menuBtn.addEventListener('click', function () {
        setSidebarOpen(!sidebar.classList.contains('open'));
      });
    }

    // Landing page interactive hero showcase switcher (WAI-ARIA Tabs pattern)
    var tabs = Array.prototype.slice.call(document.querySelectorAll('.showcase-tab'));
    var heroImg = document.getElementById('showcase-img');
    var heroTitle = document.getElementById('showcase-title');
    var heroMeta = document.getElementById('showcase-meta');
    var heroLink = document.getElementById('showcase-launch');
    var heroPanel = document.getElementById('showcase-panel');
    function activateTab(tab, moveFocus) {
      tabs.forEach(function (t) {
        var isCurrent = t === tab;
        t.classList.toggle('active', isCurrent);
        t.setAttribute('aria-selected', isCurrent ? 'true' : 'false');
        t.setAttribute('tabindex', isCurrent ? '0' : '-1');
      });
      if (heroPanel && tab.id) heroPanel.setAttribute('aria-labelledby', tab.id);
      if (heroImg) {
        heroImg.src = tab.getAttribute('data-src') || '';
        heroImg.alt = tab.getAttribute('data-alt') || '';
      }
      if (heroTitle) heroTitle.textContent = tab.getAttribute('data-title') || '';
      if (heroMeta) heroMeta.textContent = tab.getAttribute('data-meta') || '';
      if (heroLink) heroLink.href = tab.getAttribute('data-href') || './app/';
      if (moveFocus) tab.focus();
    }
    if (tabs.length && heroImg) {
      tabs.forEach(function (tab, idx) {
        tab.addEventListener('click', function () {
          activateTab(tab, false);
        });
        tab.addEventListener('keydown', function (e) {
          var nextIdx = null;
          if (e.key === 'ArrowRight') nextIdx = (idx + 1) % tabs.length;
          else if (e.key === 'ArrowLeft') nextIdx = (idx - 1 + tabs.length) % tabs.length;
          else if (e.key === 'Home') nextIdx = 0;
          else if (e.key === 'End') nextIdx = tabs.length - 1;
          if (nextIdx !== null) {
            e.preventDefault();
            activateTab(tabs[nextIdx], true);
          }
        });
      });
    }

    // Copy buttons on fenced code blocks and data-copy elements with screen-reader live feedback
    document.querySelectorAll('.copy-btn').forEach(function (btn) {
      btn.addEventListener('click', function () {
        var explicit = btn.getAttribute('data-copy');
        var text = explicit;
        if (!text) {
          var block = btn.closest('.code-block');
          var code = block && block.querySelector('pre code');
          if (!code) return;
          text = code.innerText;
        }
        navigator.clipboard.writeText(text).then(function () {
          var prev = btn.textContent;
          btn.textContent = 'Copied';
          announce(explicit ? 'Address copied to clipboard.' : 'Code snippet copied to clipboard.');
          setTimeout(function () { btn.textContent = prev; }, 1400);
        }).catch(function () {});
      });
    });

    // Right-hand TOC scroll-spy
    var tocLinks = Array.prototype.slice.call(document.querySelectorAll('.toc-list a'));
    if (tocLinks.length) {
      var headings = tocLinks
        .map(function (a) {
          var id = (a.getAttribute('href') || '').replace(/^#/, '');
          return { link: a, el: document.getElementById(id) };
        })
        .filter(function (x) { return !!x.el; });

      function updateToc() {
        var y = window.scrollY + 110;
        var active = headings[0];
        for (var i = 0; i < headings.length; i++) {
          if (headings[i].el.offsetTop <= y) active = headings[i];
        }
        tocLinks.forEach(function (a) {
          a.classList.remove('active');
          a.removeAttribute('aria-current');
        });
        if (active) {
          active.link.classList.add('active');
          active.link.setAttribute('aria-current', 'location');
        }
      }
      window.addEventListener('scroll', updateToc, { passive: true });
      updateToc();
    }

    // Instant client-side docs search (Cmd/Ctrl+K or Search button) with focus trap & restoration
    var searchBtn = document.getElementById('search-open-btn');
    var backdrop = document.getElementById('search-backdrop');
    var input = document.getElementById('search-input');
    var resultsEl = document.getElementById('search-results');
    var statusEl = document.getElementById('search-status');
    var indexCache = null;
    var previouslyFocused = null;
    var activeResultIdx = -1;

    function loadIndex() {
      if (indexCache) return Promise.resolve(indexCache);
      var base = document.documentElement.getAttribute('data-base') || './';
      return fetch(base + 'search-index.json')
        .then(function (r) { return r.json(); })
        .then(function (data) { indexCache = data; return data; })
        .catch(function () { return []; });
    }

    function escapeHtml(str) {
      return String(str)
        .replace(/&/g, '&amp;')
        .replace(/</g, '&lt;')
        .replace(/>/g, '&gt;')
        .replace(/"/g, '&quot;');
    }

    function setActiveResult(nextIdx) {
      if (!resultsEl) return;
      var items = Array.prototype.slice.call(resultsEl.querySelectorAll('.search-item'));
      if (!items.length) {
        activeResultIdx = -1;
        return;
      }
      activeResultIdx = Math.max(0, Math.min(items.length - 1, nextIdx));
      items.forEach(function (el, i) {
        el.classList.toggle('active', i === activeResultIdx);
      });
      items[activeResultIdx].scrollIntoView({ block: 'nearest' });
    }

    function renderSearch(q) {
      if (!resultsEl) return;
      var query = (q || '').trim().toLowerCase();
      loadIndex().then(function (items) {
        var base = document.documentElement.getAttribute('data-base') || './';
        var matches = items.filter(function (it) {
          if (!query) return true;
          return (it.title + ' ' + it.section + ' ' + it.excerpt).toLowerCase().indexOf(query) !== -1;
        }).slice(0, 14);
        activeResultIdx = -1;
        if (!matches.length) {
          resultsEl.innerHTML = '<div class="search-empty">No matching documentation sections.</div>';
          if (statusEl) statusEl.textContent = 'No matching documentation sections.';
          return;
        }
        resultsEl.innerHTML = matches.map(function (it) {
          return '<a class="search-item" href="' + escapeHtml(base + it.href) + '">'
            + '<strong>' + escapeHtml(it.title) + '</strong>'
            + '<span>' + escapeHtml(it.section + ' — ' + it.excerpt) + '</span>'
            + '</a>';
        }).join('');
        if (statusEl) {
          statusEl.textContent = matches.length + ' matching documentation ' + (matches.length === 1 ? 'section.' : 'sections.');
        }
      });
    }

    function isSearchOpen() {
      return !!(backdrop && backdrop.classList.contains('open'));
    }

    function openSearch() {
      if (!backdrop) return;
      previouslyFocused = document.activeElement;
      backdrop.classList.add('open');
      backdrop.setAttribute('aria-hidden', 'false');
      if (input) {
        input.value = '';
        input.focus();
      }
      renderSearch('');
    }
    function closeSearch() {
      if (!backdrop || !isSearchOpen()) return;
      backdrop.classList.remove('open');
      backdrop.setAttribute('aria-hidden', 'true');
      if (previouslyFocused && typeof previouslyFocused.focus === 'function') {
        previouslyFocused.focus();
      } else if (searchBtn) {
        searchBtn.focus();
      }
      previouslyFocused = null;
    }

    if (searchBtn) searchBtn.addEventListener('click', openSearch);
    if (backdrop) {
      backdrop.addEventListener('click', function (e) {
        if (e.target === backdrop) closeSearch();
      });
      backdrop.addEventListener('keydown', function (e) {
        if (!isSearchOpen()) return;
        if (e.key === 'Tab') {
          var focusables = Array.prototype.slice.call(
            backdrop.querySelectorAll('input, a[href], button:not([disabled]), [tabindex]:not([tabindex="-1"])')
          );
          if (!focusables.length) return;
          var first = focusables[0];
          var last = focusables[focusables.length - 1];
          if (e.shiftKey && document.activeElement === first) {
            e.preventDefault();
            last.focus();
          } else if (!e.shiftKey && document.activeElement === last) {
            e.preventDefault();
            first.focus();
          }
        } else if (e.key === 'ArrowDown') {
          e.preventDefault();
          setActiveResult(activeResultIdx + 1);
        } else if (e.key === 'ArrowUp') {
          e.preventDefault();
          setActiveResult(activeResultIdx <= 0 ? 0 : activeResultIdx - 1);
        } else if (e.key === 'Enter' && document.activeElement === input && activeResultIdx >= 0) {
          var activeLink = resultsEl && resultsEl.querySelectorAll('.search-item')[activeResultIdx];
          if (activeLink) {
            e.preventDefault();
            window.location.href = activeLink.href;
          }
        }
      });
    }
    if (input) {
      input.addEventListener('input', function () { renderSearch(input.value); });
    }
    document.addEventListener('keydown', function (e) {
      if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === 'k') {
        e.preventDefault();
        openSearch();
      } else if (e.key === 'Escape') {
        if (isSearchOpen()) {
          closeSearch();
        } else if (sidebar && sidebar.classList.contains('open')) {
          setSidebarOpen(false);
          if (menuBtn) menuBtn.focus();
        }
      }
    });
  });
})();
