// Pure replay. Gold is read in judge(), never in run(). The source export
// contains all rows for offline inspection, including unopened evidence.
const Witness = (() => {
  function run(row, mode, limit, page, naive = false) {
    const order = row.orders[naive && row.orders.id ? "id" : mode];
    const end = Math.min(order.length, limit);
    const keys = [], matches = [], evidence = [];
    let pages = 0, unknown = false;
    for (let start=0; start<end; start+=page) {
      pages++;
      for (const key of order.slice(start, Math.min(start+page,end))) {
        keys.push(key);
        if (row.unknown.includes(key)) unknown = true;
        if (!Object.prototype.hasOwnProperty.call(row.values,key)) continue;
        if (matches.length && !evidence.length && row.values[matches[0]] !== row.values[key])
          evidence.push(matches[0],key);
        matches.push(key);
      }
      if (evidence.length && !naive) break;
    }
    const reason = evidence.length ? "conflict" : (!naive && keys.length < order.length) ?
      "budget" : unknown ? "needs_review" : matches.length ? "agreement" : "missing";
    return {reason, keys, pages, n:order.length, order, evidence:reason==="agreement" ? matches.slice().sort() : evidence,
      value:reason==="agreement" ? row.values[matches[0]] : null};
  }

  function judge(row, result) {
    if (["needs_review","budget"].includes(result.reason)) return "open";
    const reference = row.gold || row.values;
    const distinct = new Set(Object.values(reference)).size;
    const ids = result.evidence;
    if (result.reason === "agreement" && distinct === 1 && ids.length===Object.keys(reference).length
        && ids.every(k => reference[k]===result.value)) return "right";
    if (result.reason === "missing" && distinct===0) return "right";
    if (result.reason === "conflict" && distinct>1 && ids.length===2
        && ids.every(k=>Object.prototype.hasOwnProperty.call(reference,k))
        && reference[ids[0]]!==reference[ids[1]]) return "right";
    return "wrong";
  }

  function total(rows, mode, limit, page, naive = false) {
    const counts = {right:0, wrong:0, open:0, reads:0, pages:0, conflicts:0, worst:0, conflictReads:0};
    for (const row of rows) {
      const r = run(row,mode,limit,page,naive);
      const verdict = judge(row,r);
      counts[verdict]++;
      counts.reads += r.keys.length;
      counts.pages += r.pages;
      counts.worst = Math.max(counts.worst,r.keys.length);
      if (new Set(Object.values(row.gold || row.values)).size>1) counts.conflictReads += r.keys.length;
      if (r.reason==="conflict" && verdict==="right") counts.conflicts++;
    }
    return counts;
  }
  return {run, judge, total};
})();
if (typeof module !== "undefined") module.exports = Witness;
