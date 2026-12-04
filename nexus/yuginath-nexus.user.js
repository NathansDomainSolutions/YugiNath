// ==UserScript==
// @name         YugiNath bot for Dueling Nexus
// @namespace    https://github.com/NathansDomainSolutions/YugiNath
// @version      0.1.2
// @description  Lets the YugiNath model play this Dueling Nexus account's duels. Off until you switch it on.
// @match        https://duelingnexus.com/duel/*
// @grant        none
// @run-at       document-idle
// ==/UserScript==
// Generated from nexus/bridge.js by nexus/build_userscript.py: edit those, not this.

(function () {
  "use strict";
  const ON = () => localStorage.getItem("yuginathBot") === "1";
  window.YUGINATH_SERVER = localStorage.getItem("yuginathServer") || "http://127.0.0.1:3001";

  function button() {
    const b = document.createElement("button");
    b.style.cssText = "position:fixed;right:8px;bottom:8px;z-index:99999;padding:6px 10px;" +
      "font:bold 12px sans-serif;border:0;border-radius:6px;cursor:pointer;color:#fff";
    const paint = () => {
      const s = window.YugiNath;
      b.textContent = ON() ? `YugiNath: ON${s && s.decisions ? " · " + s.decisions + " moves" : ""}` : "YugiNath: OFF";
      b.style.background = ON() ? "#7b1fa2" : "#555";
    };
    b.onclick = () => {
      localStorage.setItem("yuginathBot", ON() ? "0" : "1");
      if (ON()) start(); else if (window.YugiNath) window.YugiNath.enabled = false;
      paint();
    };
    setInterval(paint, 2000);
    paint();
    document.body.appendChild(b);
  }

  function start() {
    if (window.YugiNath && window.YugiNath.installed) { window.YugiNath.enabled = true; return; }
    if (typeof Game === "undefined" || !Game.sendMessage) return setTimeout(start, 500);
    bridge();
  }

  function bridge() {
// YugiNath bridge for Dueling Nexus.
//
// Runs inside a Dueling Nexus duel tab (https://duelingnexus.com/duel/...) logged
// in as the bot's account. Every time the duel asks the bot to decide something,
// it reads the board from Dueling Nexus's own client (Game.fields), asks the
// YugiNath model server (scripts/neos_ai_server.sh, ygo-agent's ygoinf API) for
// a move, and answers through Dueling Nexus's own connection. Nothing else is
// sent anywhere: no login token leaves the page.
//
// Load it with the userscript (nexus/yuginath-nexus.user.js) or paste it into
// the tab's console. window.YugiNath.status() shows what it's doing;
// window.YugiNath.enabled = false hands control back to you.
(function () {
  "use strict";
  if (window.YugiNath && window.YugiNath.installed) return;

  const SERVER = window.YUGINATH_SERVER || "http://127.0.0.1:3001";

  const S = {
    installed: true,
    enabled: true,
    duelId: null,
    segments: [],        // model duels this game used (a failed step starts a new one)
    gameNo: 0,
    newDuelPending: true,
    index: 0,
    prev: 0,
    firstPlayer: null,
    turnPlayer: 0,
    decisions: 0,
    fallbacks: 0,
    lastWinRate: null,
    opponentReveals: {},
    openChain: null,
    log: [],
  };
  window.YugiNath = S;

  function log(...args) {
    const line = args.map((a) => (typeof a === "string" ? a : JSON.stringify(a))).join(" ");
    console.log("[YugiNath]", line);
    S.log.push(new Date().toISOString().slice(11, 19) + " " + line);
    if (S.log.length > 300) S.log.shift();
  }
  S.status = () => ({
    enabled: S.enabled, server: SERVER, duelId: S.duelId, decisions: S.decisions,
    fallbacks: S.fallbacks, winRate: S.lastWinRate, recent: S.log.slice(-15),
  });

  // ---------------------------------------------------------------- encodings
  const LOC = { 1: "deck", 2: "hand", 4: "mzone", 8: "szone", 16: "grave", 32: "removed", 64: "extra" };
  const LOC_CODE = { mzone: 4, szone: 8 };
  const POS = { 1: "faceup_attack", 2: "facedown_attack", 4: "faceup_defense", 8: "facedown_defense",
    5: "faceup", 10: "facedown", 3: "attack", 12: "defense" };
  const ATTR = { 0: "none", 1: "earth", 2: "water", 4: "fire", 8: "wind", 16: "light", 32: "dark", 64: "divine" };
  const RACES = ["warrior", "spellcaster", "fairy", "fiend", "zombie", "machine", "aqua", "pyro", "rock",
    "windbeast", "plant", "insect", "thunder", "dragon", "beast", "beast_warrior", "dinosaur", "fish",
    "sea_serpent", "reptile", "psycho", "devine", "creator_god", "wyrm", "cyberse", "illusion"];
  const TYPES = { 1: "monster", 2: "spell", 4: "trap", 16: "normal", 32: "effect", 64: "fusion", 128: "ritual",
    256: "trap_monster", 512: "spirit", 1024: "union", 2048: "dual", 4096: "tuner", 8192: "synchro",
    16384: "token", 65536: "quick_play", 131072: "continuous", 262144: "equip", 524288: "field",
    1048576: "counter", 2097152: "flip", 4194304: "toon", 8388608: "xyz", 16777216: "pendulum",
    33554432: "special", 67108864: "link" };
  const PHASE = { 1: "draw", 2: "standby", 4: "main1", 8: "battle_start", 16: "battle_step", 32: "damage",
    64: "damage_calculation", 128: "battle", 256: "main2", 512: "end" };
  const TYPE_XYZ = 0x800000, TYPE_LINK = 0x4000000, OVERLAY = 128;

  const ctrl = (p) => (p === 0 ? "me" : "opponent");
  const raceName = (r) => { for (let i = 0; i < RACES.length; i++) if (r & (1 << i)) return RACES[i]; return "none"; };
  const typeNames = (t) => Object.keys(TYPES).filter((b) => t & Number(b)).map((b) => TYPES[b]);
  const locName = (l) => LOC[l & 0x7f] || "hand";

  // A card's place, as ygoinf's CardLocation (overlay materials sit in the mzone).
  function cardLocation(c) {
    const overlay = (c.location & OVERLAY) !== 0;
    return {
      controller: ctrl(c.controller),
      location: overlay ? "mzone" : locName(c.location),
      sequence: c.sequence || 0,
      overlay_sequence: overlay ? (c.subSequence ?? c.position ?? 0) : -1,
    };
  }
  // DN alternate artworks have their own ids (Super Polymerization 48130398 = 48130397);
  // the model only knows the base card. Alt arts alias a base id less than 20 away.
  function baseCode(code) {
    code = (code || 0) >>> 0;
    const d = code && Engine.getCardData(code);
    return d && d.alias && Math.abs(code - d.alias) < 20 ? d.alias >>> 0 : code;
  }
  const cardInfo = (c) => ({ code: baseCode(c.code), controller: ctrl(c.controller),
    location: locName(c.location), sequence: c.sequence || 0 });

  function cardJSON(c, controller, location, sequence, overlaySeq) {
    const data = c.code ? Engine.getCardData(c.code) : null;
    const live = c.dataReceived;
    const type = (live ? c.type : data && data.type) || 0;
    let level = live ? c.level : (data ? data.level & 0xff : 0);
    if (type & TYPE_XYZ) level = live ? c.rank : level;
    if (type & TYPE_LINK) level = live ? c.linkRating : level;
    const counters = c.counters ? Object.values(c.counters) : [];
    return {
      code: baseCode(c.code),
      location, sequence, controller: ctrl(controller),
      owner: c.owner === 0 || c.owner === 1 ? c.owner : undefined,
      position: overlaySeq >= 0 ? "faceup" : (POS[c.position & 0xf] || "none"),
      overlay_sequence: overlaySeq,
      attribute: ATTR[(live ? c.attribute : data && data.attribute) || 0] || "none",
      race: raceName((live ? c.race : data && data.race) || 0),
      level: Math.max(0, Math.min(level || 0, 255)),
      counter: counters.length ? Number(counters[0]) || 0 : 0,
      negated: !!c.isDisabled,
      attack: Math.max(0, (live ? c.attack : data && data.attack) || 0),
      defense: Math.max(0, (live ? c.defence : data && data.defence) || 0),
      types: typeNames(type),
    };
  }

  function myDeckList(section) {
    const deck = (window.Decks || []).find((d) => d.id === Game.selectedDeck);
    let cards = deck ? deck[section] : [];
    // DN gives "98684220,98684220,..." (no brackets): JSON.parse threw on it, so the
    // bot was never told its own deck. Accept both forms.
    if (typeof cards === "string") {
      try { cards = JSON.parse(cards); } catch (e) { cards = cards.split(",").filter((s) => s.trim()); }
      if (!Array.isArray(cards)) cards = [cards];
    }
    return (cards || []).map(Number).filter(Boolean).map(baseCode);
  }

  // The whole board, as ygoinf's Input.cards. The bot's own deck is listed from
  // its decklist minus every card of its it can already see elsewhere, like Neos did.
  function boardCards() {
    const out = [];
    const mineSeen = [];
    for (const p of [0, 1]) {
      for (const loc of [1, 2, 4, 8, 16, 32, 64]) {
        if (p === 0 && loc === 1) continue;
        const zone = (Game.fields[p].cards[loc] || []);
        zone.forEach((c, i) => {
          if (!c) return;
          const seq = c.sequence ?? i;
          const card = cardJSON(c, p, LOC[loc], seq, -1);
          out.push(card);
          if ((card.owner ?? p) === 0 && card.code) mineSeen.push(card.code);
          (c.overlays || []).forEach((o, k) => {
            if (!o) return;
            const material = cardJSON(o, p, "mzone", seq, k);
            out.push(material);
            if ((material.owner ?? p) === 0 && material.code) mineSeen.push(material.code);
          });
        });
      }
    }
    const deck = myDeckList("main_deck");
    for (const code of mineSeen) {
      const k = deck.indexOf(code);
      if (k >= 0) deck.splice(k, 1);
    }
    const deckCards = deck.map((code) => cardJSON({ code, position: 10 }, 0, "deck", 0, -1));
    return deckCards.concat(out).slice(0, 160);
  }

  function globalState() {
    return {
      my_lp: Game.lifePoints[0], op_lp: Game.lifePoints[1], turn: Math.max(1, Game.turn || 1),
      phase: PHASE[Game.phase] || "main1", is_first: S.firstPlayer === 0, is_my_turn: S.turnPlayer === 0,
    };
  }

  // ---------------------------------------------------------------- model calls
  async function newDuel() {
    const r = await fetch(SERVER + "/v0/duels", { method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ game: location.pathname + "#" + S.gameNo }) });
    const j = await r.json();
    S.duelId = j.duelId; S.index = j.index; S.prev = 0;
    S.segments.push(j.duelId);
    log("model duel", S.duelId);
  }

  async function predict(actionData) {
    if (!S.duelId) await newDuel();
    const body = { input: { global: globalState(), cards: boardCards(), action_msg: { data: actionData } },
      prev_action_idx: S.prev, index: S.index,
      search_state: { my_deck_size: Game.fields[0].cards[1]?.length,
        my_extra: myDeckList("extra_deck"), opponent_reveals: S.opponentReveals,
        open_chain: S.openChain } };
    let j;
    const controller = new AbortController();
    const timeout = setTimeout(() => controller.abort(), 3500);
    try {
      let r = await fetch(`${SERVER}/search?duelId=${encodeURIComponent(S.duelId)}`, { method: "POST",
        headers: { "Content-Type": "application/json" }, body: JSON.stringify(body), signal: controller.signal });
      if (r.status === 404) {
        r = await fetch(`${SERVER}/v0/duels/${S.duelId}/predict`, { method: "POST",
          headers: { "Content-Type": "application/json" }, body: JSON.stringify(body), signal: controller.signal });
      }
      j = await r.json();
    } catch (e) {
      j = { error: String(e) };
    } finally {
      clearTimeout(timeout);
    }
    if (!j || j.error || !j.predict_results) {
      // ygoinf can't carry on a duel after a failed step, so start a fresh one
      // next time. The bot loses its memory of this game, not the game.
      S.duelId = null;
      throw new Error((j && j.error) || "no prediction");
    }
    S.index = j.index;
    const preds = j.predict_results.action_preds;
    let best = 0;
    preds.forEach((p, i) => { if (p.prob > preds[best].prob) best = i; });
    if (Number.isInteger(j.action_index) && preds[j.action_index]?.prob >= 0) best = j.action_index;
    S.prev = best;
    if (j.predict_results.win_rate >= 0) S.lastWinRate = Math.round(j.predict_results.win_rate * 100) / 100;
    S.decisions++;
    return preds[best];
  }

  // ---------------------------------------------------------------- answers
  const send = (m) => Game.sendMessage(m);
  const respond = (n) => send({ type: "GameSendResponse", response: n });
  const action = (a, i) => send({ type: "GameSendAction", action: a, index: i || 0 });
  const selection = (idx) => send({ type: "GameSendSelection", indexes: idx });

  function placesOf(m) {
    const places = [];
    const old = Game.selectableFieldFilter;
    Game.selectableFieldFilter = m.filter;
    try {
      for (const p of [0, 1]) {
        for (let s = 0; s < 7; s++) if (Game.isFieldSelectable(p, 4, s)) places.push({ player: p, location: 4, sequence: s });
        for (let s = 0; s < 8; s++) if (Game.isFieldSelectable(p, 8, s)) places.push({ player: p, location: 8, sequence: s });
      }
    } finally { Game.selectableFieldFilter = old; }
    return places;
  }

  const firstBits = (mask, n) => { const out = []; for (let b = 0; b < 32 && out.length < n; b++) if (mask & (1 << b)) out.push(1 << b); return out; };

  // What to answer when the model can't: always legal, never clever.
  const FALLBACK = {
    GameSelectIdleCommand: (m) => m.canEndPhase ? action(7) : m.canBattlePhase ? action(6) : action(0, 0),
    GameSelectBattleCommand: (m) => m.canEndPhase ? action(3) : m.canMainPhase2 ? action(2) : action(1, 0),
    GameSelectChain: (m) => respond(m.cards.some((c) => c.isForced) ? 0 : -1),
    GameSelectEffectYesNo: () => respond(1),
    GameSelectYesNo: () => respond(1),
    GameSelectPosition: (m) => respond(firstBits(m.positions, 1)[0] || 1),
    GameSelectOption: () => respond(0),
    GameSelectPlace: (m) => send({ type: "GameSendZones", zones: placesOf(m).slice(0, Math.max(1, m.count)) }),
    GameSelectCard: (m) => selection([...Array(Math.max(1, m.min)).keys()]),
    GameSelectTribute: (m) => selection([...Array(Math.max(1, m.min)).keys()]),
    GameSelectUnselect: (m) => (m.isSubmittable || m.isCancellable) ? respond(-1) : selection([0]),
    GameSelectSum: (m) => {
      // Smallest prefix of cards whose levels reach the sum.
      let total = (m.mustSelectCards || []).reduce((a, c) => a + (c.sumValue & 0xffff), 0);
      const idx = [];
      for (let i = 0; i < m.cards.length && total < m.sumValue; i++) { idx.push(i); total += m.cards[i].sumValue & 0xffff; }
      selection((m.mustSelectCards || []).map(() => 0).concat(idx));
    },
    GameSelectCounter: (m) => {
      let left = m.counterCount; const used = m.cards.map(() => 0);
      m.cards.forEach((c, i) => { const n = Math.min(left, c.effect || left); used[i] = n; left -= n; });
      send({ type: "GameSendCounters", counters: used });
    },
    GameSortCards: () => respond(-1),
    GameAnnounceAttrib: (m) => respond(firstBits(m.availableAttributes, m.count).reduce((a, b) => a | b, 0)),
    GameAnnounceRace: (m) => respond(firstBits(m.availableRaces, m.count).reduce((a, b) => a | b, 0)),
    GameAnnounceNumber: () => respond(0),
    GameAnnounceCard: (m) => {
      Game.declarableType = m.declarableType; Game.declarableOpcodes = m.opcodes;
      const card = Object.values(Engine.database.cards).find((c) => Game.isDeclarable(c));
      respond(card ? card.id : 0);
    },
  };

  // Dueling Nexus drops ygopro's per-attacker "can attack directly" byte, and the
  // model trained with it: without it, every attack looked like it needed a
  // target, even into an empty board for game. Infer it from the board (no
  // opponent monsters; misses only direct-attack card effects).
  function canAttackDirectly(c) {
    if (c.canDirectAttack !== undefined) return !!c.canDirectAttack;
    return !(Game.fields[1].cards[4] || []).some((x) => x && (x.code || x.position));
  }

  const DECIDE = {
    async GameSelectIdleCommand(m) {
      const cmds = [];
      [["summonableCards", "summon", 0], ["specialSummonableCards", "sp_summon", 1],
        ["repositionableCards", "reposition", 2], ["monsterSetableCards", "mset", 3],
        ["spellSetableCards", "set", 4], ["activableCards", "activate", 5]].forEach(([key, type, act]) => {
        (m[key] || []).forEach((c, i) => cmds.push({ cmd_type: type,
          data: { card_info: cardInfo(c), effect_description: c.effect || 0, response: (i << 16) | act } }));
      });
      if (m.canBattlePhase) cmds.push({ cmd_type: "to_bp" });
      if (m.canEndPhase) cmds.push({ cmd_type: "to_ep" });
      const r = (await predict({ msg_type: "select_idlecmd", idle_cmds: cmds })).response;
      if (r === 6 || r === 7) action(r); else action(r & 0xffff, r >> 16);
    },

    async GameSelectBattleCommand(m) {
      const cmds = [];
      (m.activableCards || []).forEach((c, i) => cmds.push({ cmd_type: "activate",
        data: { card_info: cardInfo(c), effect_description: c.effect || 0, direct_attackable: false, response: (i << 16) | 0 } }));
      (m.attackingCards || []).forEach((c, i) => cmds.push({ cmd_type: "attack",
        data: { card_info: cardInfo(c), effect_description: 0,
          direct_attackable: canAttackDirectly(c), response: (i << 16) | 1 } }));
      if (m.canMainPhase2) cmds.push({ cmd_type: "to_m2" });
      if (m.canEndPhase) cmds.push({ cmd_type: "to_ep" });
      const r = (await predict({ msg_type: "select_battlecmd", battle_cmds: cmds })).response;
      if (r === 2 || r === 3) action(r); else action(r & 0xffff, r >> 16);
    },

    async GameSelectChain(m) {
      const forced = m.cards.some((c) => c.isForced);
      // Ask the model at every window with a legal activation, as the training env does
      // (ygopro.h only auto-passes when size == 0). Copying DN's "Chaining: Auto" rule
      // (pass when specialCount == 0) hid hand traps and quick effects from the bot.
      if (m.cards.length === 0) return respond(-1);
      const chains = m.cards.map((c, i) => ({ code: baseCode(c.code), location: cardLocation(c),
        effect_description: c.effect || 0, response: i }));
      respond((await predict({ msg_type: "select_chain", forced, chains })).response);
    },

    async GameSelectEffectYesNo(m) {
      const c = m.card || m;
      respond((await predict({ msg_type: "select_effectyn", code: baseCode(c.code), location: cardLocation(c),
        effect_description: m.effect ?? m.description ?? 0 })).response);
    },

    async GameSelectYesNo(m) {
      respond((await predict({ msg_type: "select_yesno", effect_description: m.effect ?? m.description ?? 0 })).response);
    },

    async GameSelectPosition(m) {
      const positions = [1, 2, 4, 8].filter((b) => m.positions & b).map((b) => POS[b]);
      if (positions.length === 1) return respond(firstBits(m.positions, 1)[0]);
      respond((await predict({ msg_type: "select_position", code: baseCode(m.cardCode), positions })).response);
    },

    async GameSelectOption(m) {
      const options = m.options.map((o, i) => ({ code: (typeof o === "object" ? o.effect : o) || 0, response: i }));
      respond((await predict({ msg_type: "select_option", options })).response);
    },

    async GameSelectPlace(m) {
      const zones = placesOf(m);
      if ((m.count || 1) !== 1 || zones.length === 0) throw new Error("multi-place");
      const places = zones.map((z) => ({ controller: ctrl(z.player), location: z.location === 4 ? "mzone" : "szone", sequence: z.sequence }));
      const msgType = m.isDisfield ? "select_disfield" : "select_place";
      await predict({ msg_type: msgType, count: 1, places });
      send({ type: "GameSendZones", zones: [zones[S.prev] || zones[0]] });
    },

    async GameSelectCard(m, tribute) {
      const selected = [], picks = [];
      for (;;) {
        const data = { msg_type: tribute ? "select_tribute" : "select_card", cancelable: !!m.isCancellable,
          min: m.min, max: m.max, selected: [...selected],
          cards: m.cards.map((c, i) => tribute
            ? { location: cardLocation(c), level: c.sumValue || 1, response: i }
            : { location: cardLocation(c), response: i }) };
        const r = (await predict(data)).response;
        if (r !== -1) {
          selected.push(S.prev); picks.push(r);
          const c = m.cards[r] || {};
          log("picked", ctrl(c.controller), locName(c.location), c.code || "?", "hint", Game.selectionHint || 0);
        }
        if (r === -1 || selected.length >= m.max || selected.length >= m.cards.length) break;
      }
      selection(picks);
    },
    async GameSelectTribute(m) { return DECIDE.GameSelectCard(m, true); },

    async GameSelectUnselect(m) {
      const data = { msg_type: "select_unselect_card", finishable: !!m.isSubmittable, cancelable: !!m.isCancellable,
        min: m.min, max: m.max,
        selected_cards: (m.selectedCards || []).map((c, i) => ({ location: cardLocation(c), response: i })),
        selectable_cards: m.selectableCards.map((c, i) => ({ location: cardLocation(c), response: i })) };
      const r = (await predict(data)).response;
      if (r === -1) respond(-1); else selection([r]);
    },

    async GameSelectSum(m) {
      const must = m.mustSelectCards || [];
      const asCard = (c, i) => ({ location: cardLocation(c), level1: c.sumValue & 0xffff, level2: c.sumValue >>> 16, response: i });
      const selected = [], picks = [];
      for (;;) {
        const p = await predict({ msg_type: "select_sum", overflow: !!(m.overflow ?? m.mode), level_sum: m.sumValue,
          min: m.selectMin, max: m.selectMax, cards: m.cards.map(asCard), must_cards: must.map(asCard), selected: [...selected] });
        selected.push(S.prev); picks.push(p.response);
        if (p.can_finish || selected.length >= m.cards.length) break;
      }
      selection(must.map(() => 0).concat(picks));
    },

    async GameAnnounceAttrib(m) {
      if (m.count !== 1) throw new Error("multi-attribute");
      const attributes = firstBits(m.availableAttributes, 7).map((b) => ({ attribute: ATTR[b], response: b }));
      respond((await predict({ msg_type: "announce_attrib", count: 1, attributes })).response);
    },

    async GameAnnounceNumber(m) {
      const numbers = m.numbers.map((n, i) => ({ number: n, response: i }));
      respond((await predict({ msg_type: "announce_number", count: 1, numbers })).response);
    },
  };

  async function decide(type, m) {
    if (!S.enabled) return S.original[type] && S.original[type](m);
    S.lastAsk = { type, m, at: Date.now() };
    if (S.retry && S.retry.type === type) {
      // The server rejected our last answer to this kind of prompt and asked again:
      // don't let the model repeat it. 1st retry: the always-legal fallback; after
      // that, cancel if allowed.
      const n = S.retry.count;
      S.retry = null;
      log(type, "answering a retried prompt with", n <= 1 ? "fallback" : "cancel");
      try { if (n <= 1) FALLBACK[type](m); else respond(-1); } catch (e) { log(type, "retry answer failed", String(e)); }
      return;
    }
    try {
      if (!DECIDE[type]) throw new Error("not supported by the model");
      await DECIDE[type](m);
    } catch (e) {
      S.fallbacks++;
      log(type, "fallback:", String(e && e.message || e));
      try { FALLBACK[type](m); } catch (e2) { log(type, "fallback failed", String(e2)); }
    }
  }

  // ---------------------------------------------------------------- hooks
  S.original = {};
  const types = Object.keys(FALLBACK);
  for (const type of types) {
    const name = "on" + type;
    S.original[type] = Game[name] && Game[name].bind(Game);
    const handler = function (m) {
      if (!S.enabled) return S.original[type] ? S.original[type](m) : false;
      setTimeout(() => decide(type, m), 0);  // never throw into Dueling Nexus's loop
      return false;                          // falsy: keep processing the queue
    };
    Game[name] = handler;
    if (Game.messageHandlers) Game.messageHandlers[type] = handler;
  }

  // Tell the server who won, so it saves the game for learning.
  function reportResult(winner) {
    const last = S.prev, segs = S.segments.slice();
    S.duelId = null; S.segments = [];
    segs.forEach((id, i) => fetch(`${SERVER}/v0/duels/${id}/result`, { method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ winner, last_action_idx: i === segs.length - 1 ? last : null }) })
      .then((r) => r.json()).then((j) => log("result sent", j)).catch((e) => log("result not sent", String(e))));
  }

  // Track turns and duels, and answer the pre-duel prompts.
  const prevOnMessage = Game.onSocketMessage;
  Game.onSocketMessage = function (m) {
    try {
      if (S.enabled) {
        // DuelStarted comes once per duel; GameStart also comes again when the
        // connection drops and Dueling Nexus replays the board, mid-game.
        // A reconnect replays DuelStarted too, so only a finished game (GameWin)
        // or the first duel in this tab may start a new model duel; otherwise the
        // model forgets the game, whose turn it is and who went first.
        if (m.type === "DuelStarted" && !S.inDuel) S.newDuelPending = true;
        if (m.type === "GameStart" && S.newDuelPending) {
          S.inDuel = true;
          S.newDuelPending = false; S.gameNo++; S.duelId = null; S.segments = [];
          S.opponentReveals = {};
          S.openChain = [];
          S.firstPlayer = null; S.turnPlayer = 0; log("duel started");
        } else if (m.type === "GameStart") {
          // Reconnects can omit links activated before this client joined.
          S.openChain = null;
        }
        if (m.type === "GameNewTurn") {
          if (S.firstPlayer === null) S.firstPlayer = m.player;
          S.turnPlayer = m.player;
          S.openChain = [];
        }
        if (m.type === "GameChaining" && S.openChain !== null) {
          const c = m.card || m;
          const link = {order: S.openChain.length + 1};
          S.openChain.push(link);
          const fields = {controller: c.controller, location: c.location, sequence: c.sequence,
            effect_description: m.effect ?? m.description ?? c.effect};
          for (const [key, value] of Object.entries(fields)) {
            if (Number.isInteger(value)) link[key] = value;
          }
          link.code = baseCode(c.code) || null;
        }
        if (["GameChained", "GameChainSolving", "GameChainSolved"].includes(m.type) &&
            S.openChain?.length === 0) {
          // A missing activation message still means the open window is unsafe.
          S.openChain = null;
        }
        if (m.type === "GameChainEnd" || m.type === "GameChainEnded") {
          S.openChain = [];
        }
        if (m.type === "GameConfirmCards" && Array.isArray(m.cards)) {
          const confirmed = {};
          for (const c of m.cards) {
            if (!c || (c.owner ?? c.controller) !== 1) continue;
            const code = baseCode(c.code);
            if (code) confirmed[code] = (confirmed[code] || 0) + 1;
          }
          for (const [code, count] of Object.entries(confirmed)) {
            S.opponentReveals[code] = Math.max(count, S.opponentReveals[code] || 0);
          }
        }
        if (m.type === "GameWin") {
          log(m.player === 0 ? "bot WON" : m.player === 1 ? "bot lost" : "draw");
          reportResult(m.player);
          S.newDuelPending = true;
          S.inDuel = false;
        }
        // GameRetry = "an invalid action occurred on the server": our last answer was
        // illegal. DN only shows an alert, and if nothing answers again the duel
        // freezes (2026-11-30, Unchained game). Re-answer the same prompt safely; if
        // the server re-sends the prompt first, decide() sees S.retry and does it.
        if (m.type === "GameRetry" && S.lastAsk) {
          const ask = S.lastAsk;
          S.retries = (S.retries || 0) + 1;
          S.retry = { type: ask.type, count: (S.retry && S.retry.type === ask.type ? S.retry.count : 0) + 1 };
          log("server rejected our", ask.type, "answer (retry", S.retry.count + ")");
          setTimeout(() => {
            if (S.lastAsk === ask && S.retry) decide(ask.type, ask.m);  // no new prompt came: answer the old one again
            try { Game.hideAlertWindow && Game.hideAlertWindow(); } catch (e) { /* cosmetic only */ }
          }, 1500);
        }
        if (m.type === "RequestRpsMove" && !m.alreadySelected) setTimeout(() => Game.sendRpsMove(1 + Math.floor(Math.random() * 3)), 300);
        if (m.type === "RequestStartingPlayer") setTimeout(() => Game.sendStartingPlayer(true), 300);
      }
    } catch (e) { log("tracking error", String(e)); }
    return prevOnMessage.call(Game, m);
  };

  // No animations: browsers pause them in tabs that aren't on screen, and
  // Dueling Nexus waits for each one before handling the next message, so a
  // hidden bot tab would freeze mid-duel. The watchdog finishes any that stall.
  Game.animationSpeedMultiplier = 0;
  if (window.jQuery) jQuery.fx.off = true;
  // A stall = the same message stuck at the front of the queue. (Comparing the
  // queue length missed the opening-draw freeze: new messages kept arriving.)
  let stalled = 0, lastHead = null;
  setInterval(() => {
    if (!S.enabled) return;
    const q = Game.messageQueue || [];
    const head = q.length ? q[0] : null;
    stalled = (head && Game.isTaskActive && head === lastHead) ? stalled + 1 : 0;
    lastHead = head;
    if (stalled >= 2) {
      try { if (window.jQuery) jQuery(":animated").finish(); } catch (e) { /* ignore */ }
      // Only force the queue mid-duel after a long stall (~20 s): at duel start
      // Dueling Nexus legitimately waits several seconds while it builds the
      // board, and forcing a message then crashed the page (TypeError in
      // onGameUpdateData, 2026-12-01). Never let an error reach DN's loop.
      const turn = Game.turn || 0;
      if (stalled >= 13 && S.inDuel && turn > 0) {
        stalled = 0;
        try { Game.isTaskActive = false; Game.parseNextMessage(); log("unstuck the message queue"); }
        catch (e) { log("unstick failed", String(e)); }
      }
    }
  }, 1500);
  // Dueling Nexus retries a dropped socket exactly once (2 s later) and then
  // gives up with "Could not reconnect", forfeiting the duel (2026-12-01 vs
  // Haven). Keep retrying for ~2 minutes instead.
  if (!Game.__ynReconnect) {
    Game.__ynReconnect = true;
    let retries = 0;
    const prevError = Game.onSocketError, prevOpen = Game.onSocketOpen;
    Game.onSocketOpen = function () { retries = 0; return prevOpen.apply(this, arguments); };
    Game.onSocketError = function () {
      if (Game.isReconnecting && retries < 40) {
        retries++;
        log("socket error while reconnecting; retry", retries);
        setTimeout(() => { try { Game.createSocket(); } catch (e) { log("retry failed", String(e)); } },
                   Math.min(1000 * retries, 5000));
        return;
      }
      return prevError.apply(this, arguments);
    };
  }
  log("installed; model server", SERVER);
})();

  }

  button();
  if (ON()) start();
})();
