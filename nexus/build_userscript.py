"""Build nexus/yuginath-nexus.user.js from nexus/bridge.js.

The userscript only takes over in a browser where you've switched it on with the
"YugiNath" button on a duel page, so it can live in the bot's browser profile
without ever playing for you in yours.

    python3 nexus/build_userscript.py
"""

from pathlib import Path

HERE = Path(__file__).parent
HEADER = """// ==UserScript==
// @name         YugiNath bot for Dueling Nexus
// @namespace    https://github.com/NathansDomainSolutions/YugiNath
// @version      0.1.1
// @description  Lets the YugiNath model play this Dueling Nexus account's duels. Off until you switch it on.
// @match        https://duelingnexus.com/duel/*
// @grant        none
// @run-at       document-idle
// ==/UserScript==
// Generated from nexus/bridge.js by nexus/build_userscript.py: edit those, not this.
"""

LOADER = r"""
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
/*BRIDGE*/
  }

  button();
  if (ON()) start();
})();
"""


def main() -> None:
    bridge = (HERE / "bridge.js").read_text()
    out = HEADER + LOADER.replace("/*BRIDGE*/", bridge)
    (HERE / "yuginath-nexus.user.js").write_text(out)
    print(f"wrote {HERE / 'yuginath-nexus.user.js'}")


if __name__ == "__main__":
    main()
