/* Interviews Guide: turns question markdown into interactive cards.
 * Expected markdown per question (see STYLE_GUIDE):
 *   #### Q06.3 — Title
 *   `Level: Staff` · `Type: Math` · `Time: ~10 min`
 *   **Ask:** ...   **Listen for:** list   <details> Model answer   **Follow-ups:** list   **Red flags:** list
 */
(function () {
  "use strict";

  var STORE = "kgqa:";
  var LEVELS = ["foundations", "senior", "staff", "principal"];
  var LEVEL_LABEL = { foundations: "Foundations", senior: "Senior", staff: "Staff", principal: "Principal" };

  function load(key, fallback) {
    try {
      var v = localStorage.getItem(STORE + key);
      return v === null ? fallback : JSON.parse(v);
    } catch (e) {
      return fallback;
    }
  }

  function save(key, value) {
    try {
      localStorage.setItem(STORE + key, JSON.stringify(value));
    } catch (e) {
      /* storage may be unavailable (private mode); progress is then per-visit only */
    }
  }

  function pageSlug() {
    var parts = location.pathname.split("/").filter(Boolean);
    var last = parts.pop() || "";
    return last.replace(/\.html$/, "") || "index";
  }

  function el(tag, cls, text) {
    var node = document.createElement(tag);
    if (cls) node.className = cls;
    if (text !== undefined) node.textContent = text;
    return node;
  }

  function levelOf(text) {
    var m = /Level:\s*(\w+)/i.exec(text || "");
    if (!m) return "senior";
    var l = m[1].toLowerCase();
    if (l === "depth") return "senior";
    return LEVELS.indexOf(l) >= 0 ? l : "senior";
  }

  /* ---------- Chapter pages ---------- */

  function buildCards(root) {
    var heads = Array.prototype.filter.call(root.querySelectorAll("h4"), function (h) {
      return /^Q\d+\.\d+/.test(h.textContent.trim());
    });
    var cards = [];

    heads.forEach(function (h) {
      var members = [h];
      var n = h.nextElementSibling;
      while (n && !/^H[1-4]$/.test(n.tagName)) {
        members.push(n);
        n = n.nextElementSibling;
      }
      var card = el("div", "qa-card");
      h.parentNode.insertBefore(card, h);
      members.forEach(function (m) { card.appendChild(m); });

      // Heading: number pill + title + practised toggle
      var link = h.querySelector("a.headerlink");
      var raw = h.textContent.replace(link ? link.textContent : "", "").trim();
      var m = /^(Q\d+\.\d+)\s*[—–-]\s*(.*)$/.exec(raw);
      h.textContent = "";
      h.appendChild(el("span", "qa-num", m ? m[1] : ""));
      h.appendChild(el("span", "qa-title", m ? m[2] : raw));
      if (link) h.appendChild(link);
      var check = el("button", "qa-check", "Mark practised");
      check.type = "button";
      h.appendChild(check);

      // Meta badges
      var level = "senior";
      var metaP = null;
      card.querySelectorAll(":scope > p").forEach(function (p) {
        if (!metaP && /Level:/.test(p.textContent) && p.querySelector("code")) metaP = p;
      });
      if (metaP) {
        level = levelOf(metaP.textContent);
        var meta = el("div", "qa-meta");
        metaP.querySelectorAll("code").forEach(function (c) {
          var t = c.textContent.trim();
          var isLevel = /^Level:/i.test(t);
          meta.appendChild(el("span", "qa-badge" + (isLevel ? " qa-badge-level" : ""), isLevel ? LEVEL_LABEL[level] : t));
        });
        metaP.replaceWith(meta);
      }
      card.setAttribute("data-level", level);

      // Ask, labels and lists
      card.querySelectorAll(":scope > p").forEach(function (p) {
        var s = p.firstElementChild;
        if (!s || s.tagName !== "STRONG" || p.firstChild !== s) return;
        var label = s.textContent.trim().replace(/:$/, "").toLowerCase();
        var next = p.nextElementSibling;
        var isList = next && (next.tagName === "UL" || next.tagName === "OL");
        if (label === "ask") {
          p.classList.add("qa-ask");
        } else if (label === "listen for") {
          p.classList.add("qa-label", "qa-hint");
          if (isList) next.classList.add("qa-list-listen", "qa-hint");
        } else if (label === "follow-ups") {
          p.classList.add("qa-label", "qa-hint");
          if (isList) next.classList.add("qa-hint");
        } else if (label === "red flags") {
          p.classList.add("qa-label", "qa-label-redflags", "qa-hint");
          if (isList) next.classList.add("qa-list-redflags", "qa-hint");
        }
      });

      var answer = card.querySelector(":scope > details");
      if (answer) {
        answer.classList.add("qa-answer");
        answer.addEventListener("toggle", function () {
          if (answer.open) card.classList.add("qa-revealed");
        });
      }

      cards.push({ card: card, id: h.id, level: level, check: check, answer: answer });
    });
    return cards;
  }

  function buildToolbar(root, cards) {
    var slug = pageSlug();
    var done = load("done:" + slug, []);
    save("total:" + slug, cards.length);

    var bar = el("div", "qa-toolbar");

    // Level filter
    var filterGroup = el("div", "qa-group");
    filterGroup.appendChild(el("span", "qa-group-label", "Level"));
    var counts = { all: cards.length };
    LEVELS.forEach(function (l) {
      counts[l] = cards.filter(function (c) { return c.level === l; }).length;
    });
    var filterBtns = [];
    ["all"].concat(LEVELS).forEach(function (l) {
      if (l !== "all" && !counts[l]) return;
      var b = el("button", "qa-btn", l === "all" ? "All" : LEVEL_LABEL[l]);
      b.type = "button";
      b.setAttribute("data-filter", l);
      b.appendChild(el("span", "qa-count", String(counts[l])));
      filterGroup.appendChild(b);
      filterBtns.push(b);
    });

    // Answer controls
    var answerGroup = el("div", "qa-group");
    answerGroup.appendChild(el("span", "qa-group-label", "Answers"));
    var expand = el("button", "qa-btn", "Expand all");
    var collapse = el("button", "qa-btn", "Collapse all");
    var practice = el("button", "qa-btn", "Practice mode");
    practice.title = "Hide hints, follow-ups and red flags until you reveal the answer";
    var random = el("button", "qa-btn", "Random question");
    random.title = "Keyboard shortcut: r";
    [expand, collapse, practice, random].forEach(function (b) {
      b.type = "button";
      answerGroup.appendChild(b);
    });

    // Progress
    var progress = el("div", "qa-progress");
    var progressText = el("span", "qa-progress-text");
    var track = el("span", "qa-bar");
    var fill = el("span");
    track.appendChild(fill);
    progress.appendChild(track);
    progress.appendChild(progressText);

    bar.appendChild(filterGroup);
    bar.appendChild(answerGroup);
    bar.appendChild(progress);

    var anchor = root.querySelector("h2#question-bank");
    if (anchor) anchor.insertAdjacentElement("afterend", bar);
    else cards[0].card.insertAdjacentElement("beforebegin", bar);

    function refreshProgress() {
      var n = cards.filter(function (c) { return done.indexOf(c.id) >= 0; }).length;
      progressText.textContent = n + " / " + cards.length + " practised";
      fill.style.width = (100 * n / cards.length) + "%";
    }

    cards.forEach(function (c) {
      var isDone = done.indexOf(c.id) >= 0;
      c.card.classList.toggle("qa-done", isDone);
      c.check.textContent = isDone ? "Practised" : "Mark practised";
      c.check.addEventListener("click", function (e) {
        e.preventDefault();
        var i = done.indexOf(c.id);
        if (i >= 0) done.splice(i, 1); else done.push(c.id);
        var now = i < 0;
        c.card.classList.toggle("qa-done", now);
        c.check.textContent = now ? "Practised" : "Mark practised";
        save("done:" + slug, done);
        refreshProgress();
      });
    });
    refreshProgress();

    // Filtering, including level sub-headings that become empty
    var levelHeads = Array.prototype.filter.call(root.querySelectorAll("h3"), function (h) {
      return h.closest(".md-typeset") && h.nextElementSibling && h.nextElementSibling.classList.contains("qa-card");
    });
    function applyFilter(level) {
      filterBtns.forEach(function (b) { b.classList.toggle("qa-active", b.getAttribute("data-filter") === level); });
      cards.forEach(function (c) { c.card.classList.toggle("qa-hidden", level !== "all" && c.level !== level); });
      levelHeads.forEach(function (h) {
        var n = h.nextElementSibling;
        var visible = false;
        while (n && n.classList && n.classList.contains("qa-card")) {
          if (!n.classList.contains("qa-hidden")) visible = true;
          n = n.nextElementSibling;
        }
        h.style.display = visible ? "" : "none";
      });
      save("filter", level);
    }
    filterBtns.forEach(function (b) {
      b.addEventListener("click", function () { applyFilter(b.getAttribute("data-filter")); });
    });
    var savedFilter = load("filter", "all");
    applyFilter(counts[savedFilter] ? savedFilter : "all");

    expand.addEventListener("click", function () {
      cards.forEach(function (c) { if (c.answer && !c.card.classList.contains("qa-hidden")) c.answer.open = true; });
    });
    collapse.addEventListener("click", function () {
      cards.forEach(function (c) { if (c.answer) c.answer.open = false; c.card.classList.remove("qa-revealed"); });
    });

    function setPractice(on) {
      document.body.classList.toggle("qa-practice", on);
      practice.classList.toggle("qa-active", on);
      if (on) cards.forEach(function (c) {
        if (c.answer) c.answer.open = false;
        c.card.classList.remove("qa-revealed");
      });
      save("practice", on);
    }
    practice.addEventListener("click", function () {
      setPractice(!document.body.classList.contains("qa-practice"));
    });
    setPractice(load("practice", false));

    function pickRandom() {
      var pool = cards.filter(function (c) { return !c.card.classList.contains("qa-hidden"); });
      var fresh = pool.filter(function (c) { return done.indexOf(c.id) < 0; });
      if (fresh.length) pool = fresh;
      if (!pool.length) return;
      var c = pool[Math.floor(Math.random() * pool.length)];
      if (c.answer) c.answer.open = false;
      c.card.classList.remove("qa-revealed");
      c.card.scrollIntoView({ behavior: "smooth", block: "start" });
      c.card.classList.remove("qa-flash");
      void c.card.offsetWidth;
      c.card.classList.add("qa-flash");
    }
    random.addEventListener("click", pickRandom);
    document.addEventListener("keydown", function (e) {
      if (e.key !== "r" || e.metaKey || e.ctrlKey || e.altKey) return;
      var t = e.target;
      if (t && (t.isContentEditable || /^(INPUT|TEXTAREA|SELECT)$/.test(t.tagName))) return;
      pickRandom();
    });
  }

  /* ---------- Home page ---------- */

  function buildHome(root, meta) {
    document.body.classList.add("qa-home");

    var totalDone = 0;
    root.querySelectorAll("ul").forEach(function (ul) {
      var items = Array.prototype.slice.call(ul.children);
      if (!items.length) return;
      var allChapters = items.every(function (li) {
        var a = li.querySelector("a");
        return a && li.firstElementChild === a && /(chapters|appendices)\//.test(a.getAttribute("href") || "");
      });
      if (!allChapters) return;
      ul.classList.add("qa-grid");
      items.forEach(function (li) {
        var a = li.firstElementChild;
        var t = a.nextSibling;
        if (t && t.nodeType === 3) t.textContent = t.textContent.replace(/^\s*[—–-]\s*/, "");
        var slug = (a.getAttribute("href") || "").split("/").filter(Boolean).pop().replace(/\.(md|html)$/, "");
        var done = load("done:" + slug, []).length;
        var total = load("total:" + slug, 0);
        totalDone += done;
        if (done) li.appendChild(el("span", "qa-chapter-progress", done + (total ? " / " + total : "") + " practised"));
      });
    });

    var stats = el("div", "qa-stats");
    [
      [meta.getAttribute("data-questions"), "levelled questions"],
      [meta.getAttribute("data-chapters"), "chapters"],
      [meta.getAttribute("data-exercises"), "exercises and cases"],
      [String(totalDone), "practised by you"]
    ].forEach(function (s) {
      if (!s[0]) return;
      var box = el("div", "qa-stat");
      box.appendChild(el("b", null, s[0]));
      box.appendChild(el("span", null, s[1]));
      stats.appendChild(box);
    });
    var target = meta.parentNode && meta.parentNode.tagName === "P" && meta.parentNode.textContent.trim() === "" ? meta.parentNode : meta;
    target.replaceWith(stats);
  }

  function init() {
    var root = document.querySelector(".md-content .md-typeset");
    if (!root || root.getAttribute("data-qa-init")) return;
    root.setAttribute("data-qa-init", "1");
    document.body.classList.remove("qa-home", "qa-practice");

    var meta = root.querySelector("#qa-meta");
    if (meta) {
      buildHome(root, meta);
      return;
    }
    var cards = buildCards(root);
    if (cards.length) buildToolbar(root, cards);
  }

  if (window.document$ && typeof window.document$.subscribe === "function") {
    window.document$.subscribe(init);
  } else if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", init);
  } else {
    init();
  }
})();
