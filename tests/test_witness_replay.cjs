const assert = require("node:assert/strict");
const test = require("node:test");
const {readFileSync} = require("node:fs");
const {join} = require("node:path");
const root = join(__dirname,"..");
const text = rel=>readFileSync(join(root,rel),"utf8");
const code = text("scripts/witness_replay.js");
const {total, run} = require("../scripts/witness_replay.js");
const html = text("docs/witness.html");
const data = JSON.parse(html.match(/<script type="application\/json" id="data">([\s\S]*?)<\/script>/)[1]);
const report = JSON.parse(text("experiments/witness/summary.json"));

test("export is standalone and uses the checked engine",()=>{
  assert(html.includes(code));
  assert(!/<script[^>]+src=|<link[^>]+href=|fetch\s*\(/i.test(html));
});
test("compare every page/budget/order against the Python scorer",()=>{
  let checked = 0;
  for(const [name, sets] of Object.entries({...report.policy,zones:{zones:report.zones}})){
    for(const [index, results] of Object.entries(sets)){
      for(const [variant, expected] of Object.entries(results.methods)){
        const [method,cap,page] = variant.split("/");
        const strategy = index==="zones" ? (method==="prefix" ? "id":method) :
                         index==="scope_hints" ? "scope":"date";
        const actual = total(data[name],strategy,cap==="all" ? Infinity:+cap.slice(1),
                             +page.slice(1),method==="prefix");
        assert.deepEqual(actual,{right:expected.correct, wrong:expected.wrong, open:expected.unresolved,
          reads:expected.reads, pages:expected.pages, conflicts:expected.proved_conflicts,
          worst:expected.worst, conflictReads:expected.conflict_reads}, name+" "+index+" "+variant);
        checked++;
      }
    }
  }
  assert.equal(checked,168);
});
test("unopened values do not affect the bounded result",()=>{
  const c = data.zones.find(r=>r.key==="CST"&&r.day==="2025-01-15");
  const head = run(c,"id",4,1);
  const changed = structuredClone(c);
  for(const k of c.orders.id.slice(4)) changed.values[k] = 0;
  assert.deepEqual(run(changed,"id",4,1),head);
  assert.equal(head.reason,"budget");
  assert.equal(run(c,"region",4,1).reason,"conflict");
});
