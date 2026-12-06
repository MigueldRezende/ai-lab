#!/usr/bin/env node
/* Run the RL Black Box headless: node rl-cli.js --env maze --seeds 5 --steps 150000 --out results.json */
const RL = require('./rl.js');

const args = {};
for (let i = 2; i < process.argv.length; i += 2) args[process.argv[i].replace(/^--/, '')] = process.argv[i + 1];
const list = (v) => (v ? v.split(',') : undefined);
const num = (v) => (v == null ? undefined : Number(v));
const over = Object.fromEntries(Object.entries({
  env: args.env, algos: list(args.algos), schedules: list(args.schedules), seeds: num(args.seeds), steps: num(args.steps),
  nTrain: num(args.train), nEval: num(args.eval), trainMax: num(args.trainMax), lr: num(args.lr), dataSeed: num(args.data),
}).filter(([, v]) => v !== undefined));

const f = (s) => `${s.mean.toFixed(3)}${isFinite(s.ci) ? ' ±' + s.ci.toFixed(3) : ''}`;
const it = RL.runExperiment(over, (e) => {
  if (e.type === 'start') console.log(`${RL.ENVS[e.cfg.env].name}: ${e.specs.length} runs × ${e.cfg.steps} steps, ${e.cfg.nTrain} training levels (difficulty ≤ ${e.cfg.trainMax})\n`);
  if (e.type === 'done') {
    const r = e.result;
    console.log(`[${e.index + 1}/${e.total}] ${RL.armName(r).padEnd(34)} seed ${r.seed}  seen ${r.seen.toFixed(2)}  unseen ${r.unseen.toFixed(2)}  harder ${r.harder.toFixed(2)}  (${r.secs.toFixed(1)}s)`);
  }
});
let step;
while (!(step = it.next()).done);
const { summary, cfg, runs } = step.value;

console.log('\nLeaderboard (ranked by generalization = mean of unseen and harder):');
console.log(['Arm'.padEnd(34), 'Seen'.padEnd(14), 'Unseen'.padEnd(14), 'Harder'.padEnd(14), 'Gap'.padEnd(14), 'Generalization'].join(''));
for (const r of summary.rows) console.log([r.name.padEnd(34), f(r.seen).padEnd(14), f(r.unseen).padEnd(14), f(r.harder).padEnd(14), f(r.gap).padEnd(14), f(r.gen)].join(''));
const v = summary.verdict;
if (v?.runnerUp) console.log(`\nBest: ${v.best}. ${v.sig === null ? 'Need 2+ seeds to test significance.' : v.sig ? `Beats ${v.runnerUp} beyond seed noise (Welch t, 95%).` : `Not separable from ${v.runnerUp} with ${cfg.seeds} seeds.`}`);
for (const e of summary.effects) console.log(`  ${e.label}: ${e.delta >= 0 ? '+' : ''}${e.delta.toFixed(3)}${e.sig ? ' (significant)' : ''}`);
if (args.out) {
  require('fs').writeFileSync(args.out, JSON.stringify({ cfg, summary: { ...summary, rows: summary.rows.map(({ runs, ...r }) => r) }, runs }, null, 1));
  console.log(`\nWrote ${args.out}`);
}
