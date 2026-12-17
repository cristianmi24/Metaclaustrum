import { stepEngine, getInitialState, DEFAULT_PARAMS, ALL_STIMULI, CLAUSTRAL_ZONES } from '../src/cpccEngine';
import { ModelType } from '../src/types';

function run(model: ModelType, stimId: string, demo: boolean, ticks: number) {
  const stim = ALL_STIMULI.find(s => s.id === stimId)!;
  let st = getInitialState(stim);
  const p = { ...DEFAULT_PARAMS, demoGuarantees: demo };
  for (let i = 0; i < ticks; i++) st = stepEngine(st, model, stim, p, 20);
  return st;
}

const fmt = (z: number[]) => z.map(v => v.toFixed(2)).join(' | ');

console.log('=== MODO DEMO (garantías) — 60 ticks ===');
for (const s of ['stable_science', 'noisy_sensory', 'logical_paradox']) {
  const st = run('CPCC', s, true, 60);
  console.log(`${s.padEnd(18)} C=${st.C.toFixed(2)} impasse=${st.impasseDeclared} Cz=[${fmt(st.Czones)}] DEz=[${fmt(st.DEzones)}]`);
}
console.log('=== MODO EMERGENTE (sin boosts) — 60 ticks ===');
for (const s of ['stable_science', 'noisy_sensory', 'logical_paradox']) {
  const st = run('CPCC', s, false, 60);
  console.log(`${s.padEnd(18)} C=${st.C.toFixed(2)} impasse=${st.impasseDeclared} Cz=[${fmt(st.Czones)}] DEz=[${fmt(st.DEzones)}]`);
}
console.log('=== Selectividad zonal (demo, paradoja vs ruido, tick 60) ===');
const sp = run('CPCC', 'logical_paradox', true, 60);
const sn = run('CPCC', 'noisy_sensory', true, 60);
console.log('paradoja: semántica vs sensorial =', (sp.Czones[1] / Math.max(0.001, sp.Czones[0])).toFixed(1), 'x');
console.log('ruido:    sensorial vs semántica =', (sn.Czones[0] / Math.max(0.001, sn.Czones[1])).toFixed(1), 'x');
