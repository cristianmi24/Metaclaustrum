import { stepEngine, getInitialState, DEFAULT_PARAMS, ALL_STIMULI } from '../src/cpccEngine';
let st = getInitialState(ALL_STIMULI.find(s => s.id === 'logical_paradox')!);
const p = { ...DEFAULT_PARAMS, demoGuarantees: false };
for (let i = 0; i < 60; i++) {
  st = stepEngine(st, 'CPCC', ALL_STIMULI.find(s => s.id === 'logical_paradox')!, p, 20);
  if (i < 12) console.log(`t=${i+1} C=${st.C.toFixed(3)} Cz=[${st.Czones.map(v=>v.toFixed(3))}] DE=${st.DE.toFixed(3)} impasse=${st.impasseDeclared}`);
}
