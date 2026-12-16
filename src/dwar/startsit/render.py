"""The lineup card as one self-contained HTML page."""

from __future__ import annotations

import html

import numpy as np
import polars as pl

from dwar.startsit.card import FLEX_OK, close_calls

CSS = """
:root{color-scheme:light dark;--bg:light-dark(#ffffff,#0d1512);--ink:light-dark(#10201b,#e8f1ec);--mut:light-dark(#53645d,#9fb2a9);
--line:light-dark(#dfe7e3,#25332d);--g:#00463c;--lime:#e6f5c8;--hot:#ff6f59;--soft:light-dark(#f3f7f5,#15211c)}
:root[data-theme=light]{color-scheme:light}:root[data-theme=dark]{color-scheme:dark}
*{box-sizing:border-box;min-width:0}
body{margin:0;background:var(--bg);color:var(--ink);font:16px/1.5 Inter,system-ui,sans-serif;overflow-x:clip}
header{background:var(--g);color:#fff;padding:28px 16px 24px}
.w{max-width:1100px;margin:0 auto;padding:0 16px}
h1{font:700 clamp(28px,5vw,46px)/1.05 'Inter Tight',Inter,sans-serif;margin:0 0 8px}
h2{font:700 22px/1.2 'Inter Tight',Inter,sans-serif;margin:32px 0 10px}
.sub{color:var(--lime);margin:0}
.figs{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:12px;margin-top:20px}
.fig{border-top:2px solid var(--lime);padding-top:8px}.fig b{display:block;font:700 30px/1.1 'Inter Tight',sans-serif}.fig span{color:var(--lime);font-size:14px}
table{width:100%;border-collapse:collapse;font-size:15px}
th{text-align:left;font-weight:600;color:var(--mut);font-size:13px;border-bottom:1px solid var(--line);padding:6px 8px}
td{border-bottom:1px solid var(--line);padding:8px;vertical-align:top}
td.n{text-align:right;font-variant-numeric:tabular-nums;white-space:nowrap}th.n{text-align:right}
.slot{font-weight:700;color:var(--g)}:root[data-theme=dark] .slot{color:var(--lime)}
@media(prefers-color-scheme:dark){:root:not([data-theme=light]) .slot{color:var(--lime)}}
.tag{display:inline-block;font-size:12px;padding:1px 7px;border-radius:9px;background:var(--soft);color:var(--mut);margin-left:6px}
.tag.hot{background:var(--hot);color:#fff}
.note{color:var(--hot);font-size:13px}
.calls div{display:grid;grid-template-columns:minmax(0,2.2fr) minmax(0,1fr) 52px;gap:10px;align-items:center;padding:6px 0;border-bottom:1px solid var(--line)}
.bar{height:10px;background:var(--soft);border-radius:5px;overflow:hidden}.bar i{display:block;height:100%;background:var(--g)}
.bar i.close{background:var(--hot)}
.mut{color:var(--mut);font-size:14px}
.scroll{overflow-x:auto}
footer{margin:36px 0 40px;color:var(--mut);font-size:14px}
@media(max-width:600px){table{font-size:13px}.stack thead{display:none}.stack tr{display:grid;padding-block:10px}.stack td{display:flow-root;border:0;padding:3px 0;padding-inline-start:8em;text-align:start}.stack td::before{content:attr(data-l);float:inline-start;width:7.5em;margin-inline-start:-8em;white-space:normal;color:var(--mut)}.stack td:empty{display:none}}
"""
STACK_JS = ("<script>new MutationObserver(()=>{for(const c of document.querySelectorAll('.stack td:not([data-l])'))"
            "{let i=0,p=c;while(p=p.previousElementSibling)i+=p.colSpan;c.dataset.l=c.closest('table').rows[0].cells[i]"
            "?.textContent||''}}).observe(document,{childList:true,subtree:true})</script>")


def e(x) -> str:
    return html.escape("" if x is None else str(x))


def f1(x) -> str:
    return "" if x is None or x != x else f"{max(x, 0.0):.1f}"


def game_label(r: dict, games: dict) -> tuple[str, str]:
    g = games.get(r.get("team"))
    if not g:
        return "", ""
    at = "vs" if (r.get("home") or 0) > 0 else "at"
    return f"{at} {g['opp']}", g["day"]


def render(res: dict, games: dict, title_league: str, as_of: str, fit_note: str) -> str:
    me = res["card"]["me"]
    t = me["table"]
    sim = me["sim"]
    q = np.quantile(sim, [0.1, 0.9], axis=0)
    pick = res.get("win_pick") or me["pick"]
    slots = res["slots"]
    opp_name = res["owners"].get(res["opp"], "") if res.get("opp") else ""
    rows_t = t.to_dicts()

    def player_row(i: int, slot: str | None) -> str:
        r = rows_t[i]
        game, day = game_label(r, games)
        dtag = f'<span class="tag{" hot" if day in ("Thursday", "Saturday") else ""}">{e(day)}</span>' if day else ""
        note = f'<div class="note">{e(r.get("note"))}</div>' if r.get("note") else ""
        return (f"<tr>{f'<td class=slot>{e(slot)}</td>' if slot is not None else ''}"
                f"<td><b>{e(r['name'])}</b> <span class=mut>{e(r['position'])} {e(r.get('team') or '')}</span>{note}</td>"
                f"<td>{e(game)}{dtag}</td>"
                f"<td class=n><b>{f1(me['mean'][i])}</b></td>"
                f"<td class=n>{(f1(q[0, i]) + '–' + f1(q[1, i])) if me['mean'][i] > 0 else ''}</td>"
                f"<td class=n>{f1(r.get('dwar_weekly'))}</td><td class=n>{f1(r.get('sleeper_cal'))}</td></tr>")

    head = ("<tr>{}<th>Player</th><th>Game</th><th class=n>Projected</th><th class=n>10–90% range</th>"
            "<th class=n>DWAR</th><th class=n>Sleeper</th></tr>")
    lineup = "".join(player_row(i, s) for s, i in zip(slots, pick) if i >= 0)
    bench_idx = [i for i in map(int, np.argsort(-me["mean"])) if i not in pick]
    bench = "".join(player_row(i, rows_t[i]["slot"] if rows_t[i]["slot"] != "active" else "BN") for i in bench_idx
                    if me["mean"][i] > 0 or rows_t[i].get("note"))
    # close calls
    calls = sorted(close_calls(res), key=lambda c: -c["p_alt"])
    calls_html = "".join(
        f"<div><span>{e(c['alt'])} outscores <b>{e(c['starter'])}</b> <span class=mut>({e(c['slot'])})</span></span>"
        f"<span class=bar><i class=\"{'close' if c['p_alt'] >= 0.45 else ''}\" style=\"width:{100 * c['p_alt']:.0f}%\"></i></span>"
        f"<span class=n>{100 * c['p_alt']:.0f}%</span></div>" for c in calls)
    # figures
    figs = []
    if res.get("opp"):
        my = float(np.mean(res["my_total"])); op = float(np.mean(res["opp_total"]))
        figs = [(f"{100 * res['p_win_max']:.0f}%", f"chance to beat {opp_name}"), (f"{my:.1f}", "your projected points"),
                (f"{op:.1f}", f"{opp_name} projected")]
    figs_html = "".join(f"<div class=fig><b>{e(a)}</b><span>{e(b)}</span></div>" for a, b in figs)
    swap = ""
    if res.get("opp") and res["win_pick"] != me["pick"]:
        changed = [(slots[s], rows_t[a]["name"], rows_t[b]["name"]) for s, (a, b) in
                   enumerate(zip(me["pick"], res["win_pick"])) if a != b]
        swap = ("<p><b>Win-max change:</b> " + "; ".join(f"{e(n)} in for {e(o)} ({e(s)})" for s, o, n in changed)
                + f" raises your chance from {100 * res['p_win_mean']:.0f}% to {100 * res['p_win_max']:.0f}% "
                  "(the highest-projected lineup is shown with these swaps applied).</p>")
    elif res.get("opp"):
        swap = ("<p class=mut>The highest-projected lineup is also the one most likely to win; no upside or safety "
                "swap helps by more than 0.2 points of win chance.</p>")
    # opponent
    opp_html = ""
    if res.get("opp"):
        op = res["card"]["opp"]; ot = op["table"].to_dicts()
        oq = np.quantile(op["sim"], [0.1, 0.9], axis=0)
        opp_html = "".join(
            f"<tr><td class=slot>{e(s)}</td><td><b>{e(ot[i]['name'])}</b> <span class=mut>{e(ot[i]['position'])} "
            f"{e(ot[i].get('team') or '')}</span></td><td>{e(' '.join(game_label(ot[i], games)))}</td>"
            f"<td class=n><b>{f1(op['mean'][i])}</b></td><td class=n>{f1(oq[0, i])}–{f1(oq[1, i])}</td></tr>"
            for s, i in zip(slots, op["pick"]) if i >= 0)
    # free agents who would start
    weakest = {}
    for s, i in zip(slots, pick):
        for p in FLEX_OK.get(s, (s,)):
            weakest[p] = min(weakest.get(p, np.inf), me["mean"][i])
    fa = res["free_agents"].filter(pl.col("blend") > pl.col("pos").replace_strict(
        {p: float(v) for p, v in weakest.items()}, default=np.inf, return_dtype=pl.Float64)).head(5).to_dicts()
    fa_html = "".join(
        f"<tr><td><b>{e(r['player_display_name'])}</b> <span class=mut>{e(r['pos'])} {e(r['team'])}</span></td>"
        f"<td>{e(' '.join(game_label(r, games)))}</td><td class=n><b>{f1(r['blend'])}</b></td>"
        f"<td class=n>{f1(r.get('dwar_weekly'))}</td><td class=n>{f1(r.get('sleeper_cal'))}</td></tr>" for r in fa)
    fa_block = (f"<h2>Free agents who would start</h2><div class=scroll><table class=stack><thead><tr><th>Player</th><th>Game</th>"
                f"<th class=n>Projected</th><th class=n>DWAR</th><th class=n>Sleeper</th></tr></thead><tbody>{fa_html}</tbody></table></div>"
                if fa_html else "<h2>Free agents</h2><p class=mut>No free agent projects above your weakest starter at his position.</p>")
    title = (f"Week {res['week']}: {100 * res['p_win_max']:.0f}% to beat {opp_name}" if res.get("opp")
             else f"Week {res['week']} lineup")
    out_note = ""
    return f"""<!DOCTYPE html><html lang=en><head><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1">
<title>{e(title_league)} lineup card</title>
<meta name="claude:search" content="Weekly fantasy football start/sit card for one Sleeper team: recommended lineup by slot with projected points and ranges, close calls between starters and bench, the matchup win chance, the opponent's lineup and free agents worth starting. A lineup sheet or start-sit helper.">
<link rel=preconnect href=https://fonts.googleapis.com><link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;600&family=Inter+Tight:wght@700&display=swap" rel=stylesheet>
<style>{CSS}</style>{STACK_JS}</head><body>
<header><div class=w><h1>{e(title)}</h1><p class=sub>{e(title_league)} · byfu34 · as of {e(as_of)}</p><div class=figs>{figs_html}</div></div></header>
<main class=w>
<h2>Start these</h2>{swap}
<div class=scroll><table class=stack><thead>{head.format('<th>Slot</th>')}</thead><tbody>{lineup}</tbody></table></div>
<h2>Close calls</h2><p class=mut>Chance the best bench option for each slot outscores the starter there. Orange bars (45%+) are coin flips.</p>
<div class=calls>{calls_html}</div>
<h2>Bench</h2><div class=scroll><table class=stack><thead>{head.format('<th>Slot</th>')}</thead><tbody>{bench}</tbody></table></div>
{fa_block}
{f'<h2>{e(opp_name)} likely lineup</h2><div class=scroll><table class=stack><thead><tr><th>Slot</th><th>Player</th><th>Game</th><th class=n>Projected</th><th class=n>10–90% range</th></tr></thead><tbody>{opp_html}</tbody></table></div>' if opp_html else ''}
<footer>
<p><b>How to read it.</b> Projected = blend of DWAR's weekly number and Sleeper's projection (put on our scale), with weights from the 2018–2022 history test. DWAR = the board fit's expected points per game times this week's signals: matchup and home field (QB, RB), Vegas implied team total (RB, WR, TE), recent target and snap share (WR, TE) and teammates out. Ranges come from the weekly distribution tested in stage 1 (90% ranges covered 89–92% of outcomes). Every player is assumed active unless shown otherwise: check who is active before kickoff. If someone is out, ask for a refresh.</p>
<p>{e(fit_note)}</p>
<p>Teammates counted as out for the teammate-out lifts: NFL players Sleeper lists as Out, IR, PUP, suspended or not with a team, plus any you name. Simulated weeks link players in the same NFL game, using correlations measured on 2018-22 starters: a QB and his own receivers move together (+0.31), opposing QBs (+0.22), a QB and the other side's receivers (+0.11), and running backs lean slightly against each other. A stack makes your total swing more, which helps an underdog. The best-chance lineup accounts for this.</p>
{out_note}
</footer></main></body></html>"""
