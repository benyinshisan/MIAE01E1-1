// Editable English course deck. Author: 陈博文 2260031814.
// Set ARTIFACT_TOOL_ENTRY to the installed artifact_tool.mjs, then run with Node.
import fs from 'node:fs/promises';
import path from 'node:path';
import {pathToFileURL} from 'node:url';
const {Presentation,PresentationFile}=await import(pathToFileURL(process.env.ARTIFACT_TOOL_ENTRY).href);
const root=path.resolve(process.argv[2]||'.');
const out=path.resolve(process.argv[3]||'../local-validation/slides');
const draft=process.argv.includes('--draft');
await fs.mkdir(out,{recursive:true});
const read=async p=>JSON.parse(await fs.readFile(path.join(root,p),'utf8'));
const formal=draft?null:await read('docs/evidence/issue-57/formal/analysis/analysis.json');
const legacy=draft?null:await read('docs/evidence/issue-25/single-player-v1/summary.json');
const p=Presentation.create({slideSize:{width:1280,height:720}});
const ink='#142c3d',blue='#176d9b',muted='#536674',orange='#ce6d36',green='#33825f';
const notes=[];const tableOwners=[];const chartOwners=[];
function text(s,value,x,y,w,h,size=23,bold=false,color=ink,font='Arial'){
 const z=s.shapes.add({geometry:'textbox',position:{left:x,top:y,width:w,height:h},fill:'none',line:{fill:'none',width:0}});
 z.text=value;z.text.insets=0;z.text.style={fontFamily:font,fontSize:`${size}pt`,bold,color};return z;
}
function slide(title,speaker,seconds,narration,source='docs/course-report.md'){
 const s=p.slides.add();s.background.fill='#fbfcfd';
 text(s,title,64,46,1140,94,32,true);
 text(s,String(p.slides.items.length).padStart(2,'0'),1180,665,45,25,12,false,muted);
 s.speakerNotes.text=`Proposed speaker: ${speaker}. Time: ${seconds} seconds.\n\n${narration}\n\nSources: ${source}`;
 notes.push({slide:p.slides.items.length,title,speaker,seconds,narration,source});return s;
}
function para(s,value,y=180,size=24){text(s,value,72,y,1136,110,size);}
function table(s,values,y=182,widths,fsz=21,height=330){
 const n=values[0].length;
 const t=s.tables.add({rows:values.length,columns:n,left:72,top:y,width:1136,height,values,
  ...(widths?{columnWidths:widths}:{})});
 for(let r=0;r<values.length;r++)for(let c=0;c<n;c++){
  const cell=t.getCell(r,c);cell.text.style={fontFamily:'Arial',fontSize:`${fsz}pt`,bold:r===0,color:ink};
  cell.fill=r===0?'#e1ebf1':r%2?'#f5f8fa':'#ffffff';
 }
 tableOwners.push(p.slides.items.length);return t;
}
function chart(s,type,categories,series,position={},extra={}){
 const font={typeface:'Arial',fontSize:20};
 // Editable workbook values use six displayed decimals; raw CSV keeps precision.
 series=series.map(r=>({...r,values:r.values.map(v=>Number(Number(v).toFixed(6)))}));
 const c=s.charts.add(type,{position:{left:72,top:165,width:1120,height:410,...position},categories,series,
  hasLegend:true,legend:{position:'bottom',textStyle:font},
  xAxis:{textStyle:font,tickLabelPosition:'low'},yAxis:{textStyle:font,majorGridlines:{fill:'#dbe3e8',width:1,style:'solid'}},
  lineOptions:{smooth:false},
  chartFill:'#fbfcfd',plotAreaFill:'#fbfcfd',...extra});
 chartOwners.push(p.slides.items.length);return c;
}
function box(s,value,x,y,w=245,h=95){const b=s.shapes.add({geometry:'rect',position:{left:x,top:y,width:w,height:h},fill:'#e5eff5',line:{fill:blue,width:1}});text(s,value,x+16,y+15,w-32,h-24,21,true);return b;}
function arrow(s,x,y,w=48){s.shapes.add({geometry:'rightArrow',position:{left:x,top:y,width:w,height:25},fill:blue,line:{fill:'none',width:0}});}

let s=slide('DQN on Pong','黄俊皓',30,'Introduce the three-person project. We reproduce a pixel-based Atari agent, examine training duration, and test legal opponents that may expose policy weaknesses. The primary reproduction and the new adversarial question use different environments and outcome definitions.');
text(s,'Reproduction, training budget\nand adversarial play',72,198,1110,155,39,true);
text(s,'MIAE01 · Machine Learning Programming and Tools',72,404,1130,45,21,false,muted);
text(s,'陈博文 2260031814 · 沈坤龙 2260031685 · 黄俊皓 2260032112',72,486,1130,52,21,false,ink,'Microsoft YaHei');
text(s,'Report and experiment integration: 陈博文 2260031814',72,567,1130,40,17,false,muted,'Microsoft YaHei');

s=slide('Paper questions and project scope','黄俊皓',65,'Explain agent, environment, action and reward using Pong. The agent observes four processed images and chooses one of six actions. Ordinary points give plus or minus one. RQ1 asks about the published human score; RQ2 is our narrower operational probe of next-point Q ranking. The original paper covers 49 games; this project studies Pong.','Nature 2015, Extended Data Table 2 and Figure 2b; docs/replication-claims.md');
para(s,'Agent: choose an action from pixels. Environment: advance Pong and return reward.',169,24);
text(s,'RQ1',72,302,130,45,24,true,blue);text(s,'Does the reduced-budget agent exceed the published human score?',225,300,965,95,27);
text(s,'RQ2',72,436,130,45,24,true,blue);text(s,'Does the higher Q-value identify the action that wins the next point?',225,434,965,95,27);
text(s,'One game · Three archived runs · Explicit deviations from the paper',72,594,1120,40,19,false,muted);

s=slide('DQN learning loop','黄俊皓',105,'Walk through observation, behavior, replay, and target computation. The online network acts epsilon-greedily, while randomly sampled transitions train its value estimates. The target network holds a delayed copy. Training clips rewards; evaluation reports raw game scores. The implementation separates eight modules and has 1,687,206 parameters for Pong.','docs/architecture.md; miae01_dqn/network.py; agent.py; trainer.py; THIRD_PARTY_NOTICES.md');
box(s,'4 × 84 × 84\nobserved pixels',72,186);arrow(s,324,220);box(s,'Online Q network\n6 action values',382,186,290);arrow(s,683,220);box(s,'Action → Pong\nreward + next frame',741,186,450);
box(s,'Replay memory\n200k transitions',72,397,290);arrow(s,372,430);box(s,'Random batch\n32 transitions',430,397,280);arrow(s,722,430);box(s,'TD update\nfixed target network',782,397,408);
text(s,'Conv 32@8/4 → 64@4/2 → 64@3/1 → FC 512 → Q(s,a)',72,577,1130,45,21,true,blue);

s=slide('Reduced reproduction protocol','黄俊皓',85,'Distinguish agent decisions, emulator frames and gradient updates. The replay is 200,000 complete stacks. Target copies occur every 10,000 updates in this implementation, not every 10,000 decisions. This difference and the warm-up schedule remain explicit when interpreting archived experiments. The final evaluation avoids choosing the best checkpoint after seeing its score.','docs/deviations.md; docs/evidence/issue-28/');
table(s,[['Setting','Frozen project value'],['Training / replay','2.5M decisions / 200k entries'],['Optimizer','Centered RMSProp; lr 0.00025'],['Warm-up / target copy','12,500 decisions / 10,000 updates'],['Evaluation','30 games; ε = 0.05; raw score'],['Game limit','18,000 actual emulator frames'] ],165,[370,766],21,380);
text(s,'Archived seed 1: RTX 3080 Laptop. Seeds 2–3: RTX 4070 Ti SUPER.',72,595,1130,45,19,false,muted);

s=slide('Primary result: below the human reference','黄俊皓',105,'Show the full learning curves. The three final means are 8.467, minus 13.767 and minus 14.867. Their mean is minus 6.722 with sample standard deviation 13.165 across training runs. The paper reports 18.9 plus or minus 1.3 across evaluation games, which is a different variability measure. Our aggregate human-normalized score is 46.6 percent. State the operational verdict exactly.','docs/evidence/issue-28/learning_curve_per_seed.csv; Nature 2015 Extended Data Table 2');
const csv=(await fs.readFile(path.join(root,'docs/evidence/issue-28/learning_curve_per_seed.csv'),'utf8')).trim().split(/\r?\n/);const header=csv.shift().split(',');const data=csv.map(line=>Object.fromEntries(line.split(',').map((v,i)=>[header[i],v])));
const grouped=[1,2,3].map(seed=>data.filter(r=>+r.seed===seed));
chart(s,'line',grouped[0].map(r=>(+r.frame/4e6).toFixed(2)),grouped.map((rows,i)=>({name:`Seed ${i+1}`,values:rows.map(r=>+r.mean),line:{fill:[blue,orange,green][i],width:2}})).concat([{name:'Published human 9.3',values:grouped[0].map(()=>9.3),line:{fill:'#7a8188',width:1}}]),{top:155,height:402},{yAxis:{min:-22,max:22,textStyle:{typeface:'Arial',fontSize:18}}});
text(s,'Training decisions (millions)',460,565,540,30,16,false,muted);
text(s,'Not supported under our reduced-scale setting.',72,615,1130,45,23,true,blue);

s=slide('More training improves all three trajectories','沈坤龙',100,'Use the paired 2.5M midpoint within each 5M trajectory. Do not substitute the original laptop seed 1, whose result differs. All runs use the same 200k capacity and the recorded schedule. The paired mean gain is 29.856 points with SD 4.317 across seeds. All final means exceed the published human reference, while the mean 15.356 remains below paper DQN 18.9.','docs/evidence/issue-41/training_budget_comparison.csv; runs/pong-budget-5m-seed*/');
chart(s,'line',['2.5M midpoint','5M final'],[{name:'Seed 1',values:[-14.866667,17.933333],line:{fill:blue,width:3}},{name:'Seed 2',values:[-13.766667,18.1],line:{fill:orange,width:3}},{name:'Seed 3',values:[-14.866667,10.033333],line:{fill:green,width:3}},{name:'Human 9.3',values:[9.3,9.3],line:{fill:'#7a8188',width:1}}],{top:160,height:400},{yAxis:{min:-22,max:22,textStyle:{typeface:'Arial',fontSize:18}}});
text(s,'Paired gain: +29.856 ± 4.317 raw-score points across three runs.',72,599,1130,55,23,true,blue);

s=slide('Q ranking: a local decision diagnostic','沈坤龙',90,'Two actions branch from the same state and then follow the same greedy continuation. Of 256 unique forks, only 30 have opposite next-point outcomes. Nine rank the winning action higher. The family bootstrap interval is 14.3 to 46.7 percent. This is a concrete local counterexample to the operational ranking question, but it is not a proof that the full discounted-return estimator is globally miscalibrated.','docs/evidence/issue-44/; miae01_dqn/q_compare.py');
table(s,[['Probe quantity','Observed'],['Verified unique forks','256'],['Opposite next-point outcomes','30 pairs / 28 families'],['Winning action has higher Q','9 / 30'],['Family-bootstrap 95% interval','14.3%–46.7%']],176,[720,416],23,340);
text(s,'Next-point ranking is narrower than discounted long-horizon value.',72,579,1130,65,23,true,blue);

s=slide('Reproducibility depends on numerical settings','沈坤龙',85,'The four handed-off files match hashes already in Git. CPU replay reproduces all four archived games. Default CUDA reproduces only one; disabling TF32 in the same CUDA environment reproduces all four. This establishes a numerical sensitivity for those fixed games, not the sole explanation of the old training divergence. Exact checkpoint continuation is a separate property; the team supplied a two-VM L4 operator summary, with deleted raw records disclosed.','docs/evidence/issue-57/pilot/evidence/; docs/evidence/issue-40/handoff-audit.json');
table(s,[['Fixed-weight backend','Exact archived full-game replays'],['CPU','4 / 4'],['CUDA default','1 / 4'],['CUDA, TF32 disabled','4 / 4']],181,[570,566],25,275);
text(s,'New causal and search experiments use CPU with one thread per worker.',72,516,1130,65,23,true,blue);
text(s,'The L4 resume export is preserved; deleted VM comparison files are documented.',72,604,1130,42,17,false,muted);

s=slide('The 21:2 game needs an intervention test','沈坤龙',95,'The challenger wins the first ordinary point and the right policy appears to miss afterward. Replay maps the first point to frame 476, around 4.32 seconds in the sped-up recording. At that exact post-point fork, all eight tested actions still lead to the challenger winning the next point. The video therefore does not show that rapid switching is necessary. We move to independent families and compare actions from identical saved states.','docs/evidence/issue-56/causal-study-v1/video-diagnostic.json');
text(s,'21 : 2',72,180,430,130,70,true,blue);
text(s,'Observed score',82,317,430,45,20,false,muted);
text(s,'At the first-point fork, all eight tested action windows still win the next point.',555,180,625,190,30,true);
text(s,'Full emulator state + frame stack + policy RNG\nChange only a legal left-side action sequence\nCompare the next ordinary point',72,435,1110,160,25);

s=slide('Action sequences can reverse a point','沈坤龙',110,'Across 64 independent families, legal left action interventions can change the right action before the observed ball path differs. Beneficial and harmful reversals both occur. Constant UP has 14 beneficial versus 5 harmful reversals. Alternating versus blocked controls are the better test of direction switching itself, and neither directional contrast excludes zero. The intervals are exploratory and requested counts need not produce identical endpoints near paddle boundaries.','docs/evidence/issue-56/causal-study-v1/summary.json; cases/');
table(s,[['Intervention vs base','Loss → win','Win → loss'],['Hold','4','4'],['Constant UP','14','5'],['Constant DOWN','5','7'],['Alternate, UP first','3','8'],['Alternate, DOWN first','8','5']],155,[630,253,253],22,365);
text(s,'Alternation has no established average advantage over blocked motion.',72,575,1130,70,23,true,blue);

s=slide('Indago-style discovery and option learning','陈博文',110,'Explain the extension without claiming an exact reproduction of Indago in Pong. We replace environment configurations with 31 legal action macros and predict paired improvement relative to a fixed student. A family split trains the surrogate. Random choice, surrogate sampling and legal saliency-guided search select candidates. Real counterfactual outcomes preload an option selector, then ordinary online play teaches it when to execute macros. Deployment uses neither rollback nor future information.','Mondayindago/src/indago_lite/pong_behaviour.py; miae01_dqn/pong_option_learning.py; Biagiola and Tonella, TOSEM 2024');
box(s,'Observed context\n+ 31 legal macros',72,190,320);arrow(s,408,225);box(s,'Surrogate predicts\npaired improvement',472,190,330);arrow(s,820,225);box(s,'Real paired\nconfirmation',884,190,306);
text(s,'Random choice · Surrogate sampling · Discrete saliency-guided search',72,345,1130,66,23,true,blue);
box(s,'Confirmed outcomes\n+ online experience',72,461,500);arrow(s,601,496,75);box(s,'Learn when to act\nthen test complete games',715,461,475);

s=slide('Cross-target complete-match results','陈博文',110,'The method was fixed after the seed-1 pilot. Every target gets three independent method seeds and the same 100 sealed opening families. There are 27 training processes and 45 checkpoint evaluations. Read the three main arms here; the next slide accounts for search cost. All planned games remain in the denominator, including timeouts. These are fixed target checkpoints, not a sample over all possible DQN opponents.','docs/evidence/issue-57/formal/analysis/analysis.json; formal/behaviour-formal-v1/evaluation-freeze.json');
const rate=(target,arm)=>{if(!formal)return 'Awaiting audit';const r=formal.outcomes.find(r=>r.target===target&&r.arm===arm);return `${(100*r.win_rate).toFixed(1)}%\n[${(100*r.crossed_95[0]).toFixed(1)}, ${(100*r.crossed_95[1]).toFixed(1)}]`;};
table(s,[['250k adaptation decisions','Target 1','Target 2','Target 3'],...['ordinary','random','hc'].map((a,i)=>[['Ordinary learning','Random-search assistance','Indago-style assistance'][i],...([1,2,3].map(t=>rate(t,a)))])],177,[440,232,232,232],21,340);
text(s,'95% crossed-bootstrap intervals: method seeds and common opening families.',72,575,1130,58,19,false,muted);

s=slide('Search cost and learning benefit','陈博文',90,'For a fair total-cost comparison, ordinary learning continues to the actual number of emulator frames used by assisted training plus search. Cost includes cold-start collection, prefix replay and paired confirmation. We also keep surrogate fitting and query time separate. A local paired improvement is a useful discovery, but only complete-match improvement over this cost-matched control establishes the stronger efficiency claim.','docs/evidence/issue-57/formal/analysis/costs.csv; contrasts.csv; search.csv');
const diff=(target,a)=>{if(!formal)return 'Awaiting audit';const r=formal.contrasts.find(r=>r.target===target&&r.comparison===a+' minus ordinary-cost-'+a);return `${(100*r.difference).toFixed(1)} pp\n[${(100*r.crossed_95[0]).toFixed(1)}, ${(100*r.crossed_95[1]).toFixed(1)}]`;};
table(s,[['Assisted minus equal-cost ordinary','Target 1','Target 2','Target 3'],['Random',...[1,2,3].map(t=>diff(t,'random'))],['Indago-style',...[1,2,3].map(t=>diff(t,'hc'))]],185,[440,232,232,232],21,270);
text(s,'The ordinary control receives the extra interaction budget consumed by search.',72,522,1130,100,26,true,blue);

s=slide('Negative findings define the next experiment','陈博文',65,'The original single-player failure search is a separate requirement. With the original laptop checkpoint and greedy evaluation, this bounded dataset had no negative full-game scores. A surrogate cannot demonstrate failure-ranking value on this one-class result. This is archived as a negative study, not replaced by two-player misses. The new search study likewise reports its outcome whether or not Indago wins.','docs/evidence/issue-25/single-player-v1/; docs/evidence/issue-57/formal/analysis/');
para(s,legacy?`Single-player greedy policy: ${legacy.development_failures}/100 development failures; ${legacy.holdout_failures.random}/64 random and ${legacy.holdout_failures.sampling}/64 ranked failures.`:'Single-player greedy policy: fixed-opening audit pending.',185,28);
text(s,'A useful next study must expand the legal state distribution and preserve a fresh test set.',72,375,1120,135,30,true,blue);
text(s,'Full-game loss, local missed return and serve penalty remain distinct outcomes.',72,580,1130,70,22,false,muted);

s=slide('Conclusions and responsibilities','陈博文',95,'State the final conclusion without overclaiming. Reduced-budget reproduction does not support the human-level claim; longer training improves all three matched runs. Legal adversarial sequences change some paired point outcomes, while rapid switching has no established independent advantage. The cross-target test measures method usefulness against frozen targets. Discuss the three seeds, one game, bounded macro space and seed-1-trained base policy. Experiments stay in a simulator; provenance, licenses, shared evidence and AI use are disclosed.','docs/course-report.md; THIRD_PARTY_NOTICES.md; docs/course-delivery.md');
text(s,'Training budget changes performance; matched interventions make adversarial claims testable.',72,172,1120,165,34,true,blue);
text(s,'Limits: one game, three target policies, bounded action macros and a seed-1-developed base challenger.',72,390,1120,100,25);
text(s,'Responsibilities: simulated testing, traceable models and code, declared shared evidence, member review and AI disclosure.',72,528,1120,103,23);

s=slide('References and team contributions','陈博文',60,'Close with sources and the team division. Huang implemented replay and trainer and performed independent acceptance. Shen implemented environments, checkpoint continuation and budget/challenger experiments. Chen implemented network, agent/runner and evaluator integration, ran the original laptop and server investigations, and prepared the new causal and method study plus delivery artifacts. Speaker allocation is a proposal for rehearsal; all three must confirm the release candidate before v1.0.','Git history; Issue #13; docs/course-report.md contributions table; Issue #30');
text(s,'Mnih et al. Nature 2015 · Human-level control through deep reinforcement learning\nBiagiola & Tonella. TOSEM 2024 · Testing DRL agents with surrogate models',72,175,1120,155,23);
text(s,'黄俊皓 2260032112 — replay, trainer, independent acceptance\n沈坤龙 2260031685 — environments, resume, budget and challenger studies\n陈博文 2260031814 — network, integration, verification, causal study and delivery',72,385,1120,177,21,false,ink,'Microsoft YaHei');
text(s,'Evidence and reproducible entry points: github.com/benyinshisan/MIAE01E1-1',72,604,1130,36,17,false,muted);

// The spoken plan is exactly 20 minutes; scale proposed timing uniformly.
const total=notes.reduce((n,x)=>n+x.seconds,0);for(const n of notes)n.seconds=Math.round(n.seconds*1200/total);
notes.at(-1).seconds+=1200-notes.reduce((n,x)=>n+x.seconds,0);
for(let i=0;i<notes.length;i++)p.slides.items[i].speakerNotes.text=p.slides.items[i].speakerNotes.text.replace(/Time: \d+ seconds/,`Time: ${notes[i].seconds} seconds`);
await (await PresentationFile.exportPptx(p)).save(path.join(out,'candidate.pptx'));
for(const [i,sl] of p.slides.items.entries()){
 const blob=await p.export({slide:sl,format:'png',scale:1});await fs.writeFile(path.join(out,`slide-${String(i+1).padStart(2,'0')}.png`),new Uint8Array(await blob.arrayBuffer()));
}
await fs.writeFile(path.join(out,'speaker-plan.json'),JSON.stringify(notes,null,2));
await fs.writeFile(path.join(out,'native-requirements.json'),JSON.stringify({explicitTotalSlideCount:16,requiredNativeTableOwnerSlides:tableOwners,requiredNativeChartOwnerSlides:chartOwners,materializeLiteralChartWorkbooks:true},null,2));
console.log(JSON.stringify({slides:16,minutes:20,draft,output:out}));
