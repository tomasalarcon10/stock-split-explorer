// The dashboard's JavaScript must reproduce the event-study statistics of src/events.py on the same events:
// window CAR statistics (mean, median, t, BMP t, sign test) and the CAAR path, for several filters and both models.
const {chromium} = require("playwright"); const fs = require("fs"), path = require("path");
const root = path.resolve(__dirname, ".."); const M = JSON.parse(fs.readFileSync(path.join(root, "outputs/metrics.json")));
(async () => {
  let html = fs.readFileSync(path.join(root, "dashboard.html"), "utf8");
  if (fs.existsSync("/tmp/plotly.min.js")) html = html.replace(/<script src="https:\/\/cdn\.plot\.ly[^"]+"><\/script>/, () => "<script>" + fs.readFileSync("/tmp/plotly.min.js", "utf8") + "</script>");
  const tmp = path.join(require("os").tmpdir(), "sse_dash.html"); fs.writeFileSync(tmp, html);
  const b = await chromium.launch({executablePath: process.env.BP}); const p = await b.newPage({viewport: {width: 1500, height: 1100}});
  const errs = []; p.on("pageerror", e => errs.push(String(e))); await p.goto("file://" + tmp); await p.waitForTimeout(1000);
  const R = await p.evaluate(cases => cases.map(c => { const A = window.__api, ev = A.filterEvents(c.filter);
    const s = A.windowStats(ev, c.model, c.a, c.b); delete s.car; return {s, path: A.caarPath(ev, c.model)}; }), M.parity);
  let n = 0, bad = 0, worst = 0;
  const eq = (js, py, w, tol = 1e-9) => { n++; if (py === null || (typeof py === "number" && isNaN(py))) { if (!(js === null || isNaN(js))) { bad++; console.log("MISMATCH nan", w, js); } return; }
    const g = Math.abs(js - py) / Math.max(1e-6, Math.abs(py)); worst = Math.max(worst, g); if (!(g < tol)) { bad++; if (bad < 20) console.log("MISMATCH", w, js, py); } };
  M.parity.forEach((c, k) => { const w = JSON.stringify(c.filter) + ` ${c.model} [${c.a},${c.b}]`, J = R[k];
    for (const f of ["n", "mean_car", "median_car", "sd", "t", "bmp_t", "positive", "share_positive", "z_sign"]) eq(J.s[f], c.stats[f], `${w} ${f}`);
    for (const f of ["n", "aar", "caar", "aar_se"]) c.path[f].forEach((v, i) => eq(J.path[f][i], v, `${w} ${f}[${i}]`, 1e-8)); });
  await p.screenshot({path: path.join(root, "outputs/dashboard_screenshot.png"), fullPage: true});
  if (errs.length) { bad += errs.length; console.log(errs); }
  console.log(`dashboard: checked ${n} values on ${M.parity.length} filter and window combinations, mismatches ${bad}, worst relative gap ${worst.toExponential(1)}`);
  await b.close(); process.exit(bad ? 1 : 0);
})();
