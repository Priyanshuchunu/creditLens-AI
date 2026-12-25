import React,{useEffect,useState} from 'react';
import {createRoot} from 'react-dom/client';
import {Activity,ArrowUpRight,BarChart3,BookOpen,ChartPie,FileStack,Focus,History,LayoutDashboard,Menu,Settings,SlidersHorizontal,Upload} from 'lucide-react';
import {Bar,BarChart,CartesianGrid,Cell,Legend,Line,LineChart,ResponsiveContainer,Tooltip,XAxis,YAxis} from 'recharts';
import './style.css';

const pages=[['Overview',LayoutDashboard],['Risk assessment',Focus],['Batch prediction',Upload],['Explainable AI',ChartPie],['What-if simulator',SlidersHorizontal],['Model performance',BarChart3],['Portfolio analytics',FileStack],['Model monitoring',Activity],['Prediction history',History],['Reports & settings',Settings]];
const subtitles=['Next-month credit card default model and recent scoring activity.','Estimate risk from six months of credit card activity.','Score up to 500 profiles with one CSV upload.','Inspect how financial inputs contribute to model output.','Compare two hypothetical profiles and explore payment sensitivity.','Compare four models on the held-out UCI test split.','Explore predictions recorded for the active model.','Track drift and evaluate predictions with recorded outcomes.','Review stored scores and record observed outcomes.','Export evaluation results and manage review policy.'];
const statuses=['PAY_0',...Array.from({length:5},(_,i)=>'PAY_'+(i+2))];
const fields=['LIMIT_BAL',...statuses,...Array.from({length:6},(_,i)=>'BILL_AMT'+(i+1)),...Array.from({length:6},(_,i)=>'PAY_AMT'+(i+1))];
const example=Object.fromEntries(fields.map((f,i)=>[f,i===0?120000:i<7?0:i<13?42000-(i-7)*2300:3200]));
const pct=v=>v==null?'—':(v*100).toFixed(1)+'%';
const dec=v=>v==null?'—':Number(v).toFixed(3);
const pretty=f=>f.replaceAll('_',' ').replace(/\b\w/g,c=>c.toUpperCase());
const colors=['#9788ff','#45d6b5','#f2b36b','#fa829f'];
const slug=s=>s.toLowerCase().replace(/[^a-z]+/g,'-');
const selectedPage=()=>Math.max(0,pages.findIndex(([label])=>slug(label)===location.hash.slice(1)));

async function api(path,body,method='POST'){
  const response=await fetch('/api/'+path,body===undefined?{}:{method,headers:{'Content-Type':'application/json'},body:JSON.stringify(body)});
  if(!response.ok){
    let error; try{error=(await response.json()).detail;}catch{}
    throw new Error(Array.isArray(error)?error.map(e=>e.field+' '+e.message).join(' · '):error||'Request failed ('+response.status+')');
  }
  return response.json();
}
function download(name,text,type='text/csv'){
  const url=URL.createObjectURL(new Blob([text],{type}));
  const anchor=document.createElement('a'); anchor.href=url; anchor.download=name; anchor.click();
  setTimeout(()=>URL.revokeObjectURL(url),1000);
}
function csv(text){
  const lines=text.trim().replace(/^\uFEFF/,'').split(/\r?\n/).filter(line=>line.trim());
  const header=lines.shift().split(',').map(cell=>cell.trim().replace(/^"|"$/g,''));
  if(header.length!==fields.length||new Set(header).size!==fields.length||!fields.every(f=>header.includes(f))) throw new Error('CSV headers must exactly match the template.');
  if(!lines.length||lines.length>500) throw new Error('Upload between 1 and 500 profiles.');
  return lines.map((line,index)=>{
    const cells=line.split(',').map(cell=>cell.trim().replace(/^"|"$/g,''));
    if(cells.length!==header.length||cells.some(cell=>!cell||!Number.isFinite(Number(cell)))) throw new Error('Check numeric fields on CSV row '+(index+2)+'.');
    return Object.fromEntries(header.map((key,i)=>[key,Number(cells[i])]));
  });
}
function Panel({title,children,className=''}){return <section className={'panel '+className}><h2>{title}</h2>{children}</section>}
function Stat({label,value,note}){return <section className="panel stat"><p>{label}</p><strong>{value}</strong><small>{note}</small></section>}
function Empty({children}){return <div className="empty">{children}</div>}
function Table({headers,rows}){return rows.length?<div className="table-scroll"><table><thead><tr>{headers.map(h=><th key={h}>{h}</th>)}</tr></thead><tbody>{rows.map((row,i)=><tr key={i}>{row.map((v,j)=><td key={j}>{v}</td>)}</tr>)}</tbody></table></div>:<Empty>No records to display.</Empty>}
const tooltip={contentStyle:{background:'#171e31',border:'1px solid #2a334c',borderRadius:8,color:'#ecedff'}};
function Bars({data,horizontal=false,range=false,axisOffset=0}){
  return <div className="chart" style={horizontal?{height:Math.max(235,data.length*28+50)}:{}}><ResponsiveContainer><BarChart data={data} layout={horizontal?'vertical':'horizontal'} margin={{left:horizontal?16:0,right:16,top:10,bottom:5}}>
    <CartesianGrid stroke="#252e42" vertical={horizontal} horizontal={!horizontal}/>{horizontal?<><XAxis type="number" tick={{fontSize:11}} tickFormatter={range?v=>dec(v+axisOffset):undefined}/><YAxis type="category" dataKey="name" tick={{fontSize:11}} width={132}/></>:<><XAxis dataKey="name" tick={{fontSize:10}}/><YAxis allowDecimals={false} width={44}/></>}
    <Tooltip {...tooltip} formatter={range?(_,key,item)=>[dec(item.payload.step),"Signed SHAP"]:undefined}/>{range?<><Bar isAnimationActive={false} dataKey="offset" stackId="shap" fill="transparent" tooltipType="none"/><Bar isAnimationActive={false} dataKey="value" stackId="shap" radius={3}>{data.map((d,i)=><Cell key={i} fill={d.color}/>)}</Bar></>:<Bar isAnimationActive={false} dataKey="value" radius={[4,4,0,0]}>{data.map((d,i)=><Cell key={i} fill={d.color||colors[0]}/>)}</Bar>}
  </BarChart></ResponsiveContainer></div>;
}
function Curve({rows,x,y}){return <div className="chart"><ResponsiveContainer><LineChart margin={{top:10,right:16,bottom:12,left:0}}><CartesianGrid stroke="#252e42"/>
  <XAxis type="number" dataKey={x} domain={[0,1]} tickFormatter={pct}/><YAxis type="number" domain={[0,1]} tickFormatter={pct} width={64}/><Tooltip {...tooltip} labelFormatter={pct}/><Legend iconSize={9} wrapperStyle={{fontSize:11}}/>
  <Line isAnimationActive={false} data={[{[x]:0,[y]:0},{[x]:1,[y]:1}]} dataKey={y} name="Reference" dot={false} stroke="#687695" strokeDasharray="4 5"/>
  {rows.map(([name,data],i)=><Line isAnimationActive={false} key={name} data={data} dataKey={y} name={name} dot={false} strokeWidth={2} stroke={colors[i%4]}/>)}</LineChart></ResponsiveContainer></div>}
function Distribution({values}){return <Bars data={values.map((v,i)=>({name:(i*10)+'–'+((i+1)*10)+'%',value:v}))}/>}
function Assessment({result}){
  if(!result)return <Empty>Run an assessment to view the result.</Empty>;
  return <div><div className="gauge" style={{'--score':result.score+'%'}}><div><strong>{pct(result.probability)}</strong><small>Default probability</small></div></div>
    <div className="resultline"><span className="badge">{result.tier}</span><strong>{result.score} / 100 risk score</strong></div><p>{result.summary}</p>
    <dl><dt>Manual-review threshold</dt><dd>{pct(result.threshold)}</dd>{result.indicators&&<><dt>Latest utilization</dt><dd>{pct(result.indicators.latest_utilization)}</dd><dt>Months behind</dt><dd>{result.indicators.months_behind}</dd><dt>Payment to bill</dt><dd>{pct(result.indicators.payment_to_bill)}</dd></>}</dl></div>;
}
function Profile({value,setValue,onSubmit,busy,label,children}){
  return <form onSubmit={e=>{e.preventDefault();onSubmit()}}><div className="row section-label"><h3>Credit profile · NT$</h3><button type="button" className="secondary" onClick={()=>setValue({...example})}>Load example</button></div>
   <label>Credit limit<input required type="number" min="1" max="10000000" value={value.LIMIT_BAL??''} onChange={e=>setValue({...value,LIMIT_BAL:e.target.value})}/></label>
   <p className="hint">Month 1 is most recent. Status accepts −2 to 9, with positive values indicating months overdue.</p>
   <div className="profile-table"><div className="profile-row profile-heading"><span>Month</span><span>Status</span><span>Bill</span><span>Payment</span></div>{statuses.map((status,i)=><div className="profile-row" key={status}><span>{i+1}</span>{[status,'BILL_AMT'+(i+1),'PAY_AMT'+(i+1)].map((f,j)=><input key={f} aria-label={'Month '+(i+1)+' '+['status','bill','payment'][j]} required type="number" step={j===0?'1':'any'} min={[-2,-10000000,0][j]} max={j===0?9:10000000} value={value[f]??''} onChange={e=>setValue({...value,[f]:e.target.value})}/>)}</div>)}</div>
   {children}<button disabled={busy}>{busy?'Working…':label}<ArrowUpRight size={16}/></button></form>;
}
function Waterfall({value}){
  let current=value.base;
  const segments=value.contributors.map(({feature,value:step})=>{const start=current; current+=step; return {name:pretty(feature),start,end:current,step,color:step>=0?'#fa829f':'#45d6b5'};});
  const min=Math.min(...segments.flatMap(v=>[v.start,v.end]));
  return <><p>{value.narrative}</p><p className="hint">Base {dec(value.base)} · Output {dec(value.output)} · {value.units}. Positive contributions are pink.</p>
    <Bars horizontal range axisOffset={min} data={segments.map(v=>({name:v.name,offset:Math.min(v.start,v.end)-min,value:Math.abs(v.end-v.start),step:v.step,color:v.color}))}/>
    <Table headers={['Feature','Signed contribution']} rows={value.contributors.slice(0,8).map(v=>[pretty(v.feature),dec(v.value)])}/></>;
}
function App(){
  const [page,setPage]=useState(selectedPage),[menu,setMenu]=useState(false),[model,setModel]=useState(null),[pageData,setPageData]=useState(null),[error,setError]=useState(''),[availability,setAvailability]=useState(''),[busy,setBusy]=useState(false),[loading,setLoading]=useState(true),[refresh,setRefresh]=useState(0);
  const [profile,setProfile]=useState({}),[result,setResult]=useState(null),[batch,setBatch]=useState([]),[file,setFile]=useState(null),[local,setLocal]=useState(null),[scenario,setScenario]=useState(null),[scenarioField,setScenarioField]=useState('PAY_AMT1'),[scenarioValue,setScenarioValue]=useState(5000),[outcomes,setOutcomes]=useState({}),[notice,setNotice]=useState('');
  const data=pageData?.page===page?pageData.value:null;
  const setData=value=>setPageData({page,value});
  useEffect(()=>{const listener=()=>{setPage(selectedPage());setMenu(false);setError('');setNotice('');};addEventListener('hashchange',listener);return()=>removeEventListener('hashchange',listener)},[]);
  useEffect(()=>{let active=true;api('metrics').then(value=>{if(active){setModel(value);setAvailability('');}}).catch(e=>{if(active)setAvailability(e.message)});return()=>{active=false}},[refresh]);
  useEffect(()=>{let active=true;setData(null);setLoading(true);const endpoint={0:'portfolio',3:'explain',6:'portfolio',7:'monitoring',8:'history',9:'policy'}[page];if(endpoint)api(endpoint).then(v=>{if(active)setData(v)}).catch(e=>{if(active)setError(e.message)}).finally(()=>{if(active)setLoading(false)});else setLoading(false);return()=>{active=false}},[page,refresh]);
  async function run(action){setBusy(true);setError('');setNotice('');try{await action()}catch(e){setError(e.message)}finally{setBusy(false)}}
  const champion=model?.models[model.champion];
  const profilePayload=()=>Object.fromEntries(fields.map(f=>[f,Number(profile[f])]));
  const portfolio=()=>data?.count?<div className="tiles"><Stat label="Scored profiles" value={data.count} note="Active model, up to 5,000 predictions"/><Stat label="Mean default probability" value={pct(data.average_probability)} note="Recorded scores"/><Stat label="Manual review" value={data.review_count} note="Threshold at time of scoring"/></div>:<Empty>Score a profile to populate portfolio analytics.</Empty>;
  const batchReport=()=>download('creditlens-batch.csv','id,probability,score,tier,review\n'+batch.map(r=>[r.id,r.probability,r.score,r.tier,r.review].join(',')).join('\n'));
  return <div className="shell"><aside className={menu?'sidebar open':'sidebar'}><div className="brand"><div className="mark"><Activity size={23}/></div><div>CreditLens <em>AI</em><small>Credit risk workspace</small></div></div>
    <nav>{pages.map(([label,Icon],i)=><a key={label} href={'#'+slug(label)} className={page===i?'active':''} aria-current={page===i?'page':undefined}><Icon size={17}/>{label}</a>)}</nav><div className="side-foot"><BookOpen size={15}/> Educational prototype</div></aside>
    <main><header className="topbar"><button aria-label="Toggle navigation" className="menu secondary" onClick={()=>setMenu(!menu)}><Menu/></button><span>Workspace <span className="crumb">/</span> {pages[page][0]}</span><span className="status"><i style={{background:model?'#45d6b5':'#edb16f'}}/>{model?'Model ready':availability?'Model unavailable':'Checking model…'}</span></header>
    <div className="content"><div className="intro"><div><h1>{page===0?'Risk overview':pages[page][0]}</h1><p>{subtitles[page]}</p></div>{page===0&&<a className="primary" href="#risk-assessment">New assessment <ArrowUpRight size={16}/></a>}</div>
    {availability&&<div className="alert" role="status">{availability}</div>}{error&&error!==availability&&<div className="alert" role="alert">{error}</div>}{notice&&<div className="success" role="status">{notice}</div>}
    {loading&&<div className="skeleton" aria-label="Loading data"/>}
    {page===0&&<><div className="tiles"><Stat label="Selected model" value={model?.champion||'—'} note="Selected by validation average precision"/><Stat label="Test ROC-AUC" value={dec(champion?.roc_auc)} note={champion?champion.n.toLocaleString()+' held-out records':'Held-out evaluation'}/><Stat label="Test average precision" value={dec(champion?.pr_auc)} note="Positive-class ranking"/><Stat label="Test Brier score" value={dec(champion?.brier)} note="Lower indicates better probability accuracy"/></div>
      <div className="grid-two"><Panel title="Held-out default probabilities">{model?<Distribution values={model.distribution}/>:<Empty>Evaluation results appear after training.</Empty>}</Panel><Panel title="Top model contributors">{model?<Bars horizontal data={model.global_shap.features.slice(0,7).map(f=>({name:pretty(f.feature),value:f.value}))}/>:<Empty>SHAP results appear after training.</Empty>}</Panel></div><Panel title="Recent scoring activity">{portfolio()}</Panel></>}
    {page===1&&<div className="grid-two"><Panel title="Applicant inputs"><Profile value={profile} setValue={setProfile} busy={busy} label="Run assessment" onSubmit={()=>run(async()=>setResult(await api('predict',profilePayload())))}/></Panel><Panel title="Risk estimate"><Assessment result={result}/></Panel></div>}
    {page===2&&<><Panel title="Upload profiles"><p>Use the template for column names and a synthetic example.</p><div className="row wrap"><button className="secondary" onClick={()=>download('creditlens-input.csv',fields.join(',')+'\n'+fields.map(f=>example[f]).join(','))}>Download template</button><input aria-label="Upload CSV" type="file" accept=".csv,text/csv" onChange={e=>setFile(e.target.files[0])}/><button disabled={!file||busy} onClick={()=>run(async()=>setBatch(await api('batch',csv(await file.text()))))}>{busy?'Scoring…':'Score batch'}</button></div></Panel><Panel title="Batch results">{batch.length>0&&<button className="secondary" onClick={batchReport}>Download results</button>}<Table headers={['Prediction ID','Probability','Risk tier','Review']} rows={batch.map(r=>[r.id,pct(r.probability),r.tier,r.review?'Suggested':'Below threshold'])}/></Panel></>}
    {page===3&&<><Panel title="Global importance">{data?<><p className="hint">Mean absolute SHAP · {data.units}</p><Bars horizontal data={data.features.slice(0,12).map(f=>({name:pretty(f.feature),value:f.value}))}/></>:<Empty>Waiting for an evaluation artifact.</Empty>}</Panel><div className="grid-two"><Panel title="Individual profile"><Profile value={profile} setValue={setProfile} busy={busy} label="Explain profile" onSubmit={()=>run(async()=>setLocal(await api('explain',profilePayload())))}/></Panel><Panel title="SHAP waterfall">{local?<Waterfall value={local}/>:<Empty>Run an explanation to see the waterfall.</Empty>}</Panel></div></>}
    {page===4&&<div className="grid-two"><Panel title="Baseline and scenario"><Profile value={profile} setValue={setProfile} busy={busy} label="Run simulation" onSubmit={()=>run(async()=>setScenario(await api('what-if',{baseline:profilePayload(),scenario:{...profilePayload(),[scenarioField]:Number(scenarioValue)}})))}><div className="policy-fields"><label>Scenario field<select value={scenarioField} onChange={e=>{setScenarioField(e.target.value);setScenarioValue(profile[e.target.value]??'')}}>{fields.map(field=><option key={field} value={field}>{pretty(field)}</option>)}</select></label><label>Scenario value<input required type="number" min={scenarioField==='LIMIT_BAL'?1:statuses.includes(scenarioField)?-2:scenarioField.startsWith('BILL')?-10000000:0} max={statuses.includes(scenarioField)?9:10000000} step={statuses.includes(scenarioField)?'1':'any'} value={scenarioValue} onChange={e=>setScenarioValue(e.target.value)}/></label></div></Profile></Panel><Panel title="Scenario impact">{scenario?<><div className="resultline"><strong>{pct(scenario.baseline.probability)} → {pct(scenario.scenario.probability)}</strong><span className="badge">{(scenario.delta*100).toFixed(2)} pp</span></div><p>{scenario.note}</p><h3>Lower-scoring payment scenarios</h3><Table headers={['Payment (NT$)','Probability','Crosses review threshold']} rows={scenario.alternatives.map(s=>[s.payment,pct(s.probability),s.crosses_review_threshold?'Yes':'No'])}/></>:<Empty>Run a simulation to compare outcomes.</Empty>}</Panel></div>}
    {page===5&&<><Panel title="Held-out test metrics"><Table headers={['Model','ROC-AUC','Avg. precision','Precision','Recall','F1','Brier']} rows={Object.entries(model?.models||{}).map(([name,r])=>[name,...['roc_auc','pr_auc','precision','recall','f1','brier'].map(k=>dec(r[k]))])}/></Panel>{model&&<><div className="grid-two"><Panel title="ROC · false positive vs. true positive rate"><Curve rows={Object.entries(model.models).map(([n,v])=>[n,v.roc])} x="fpr" y="tpr"/></Panel><Panel title="Calibration · predicted vs. observed rate"><Curve rows={Object.entries(model.models).map(([n,v])=>[n,v.calibration])} x="predicted" y="observed"/></Panel></div><Panel title="Confusion matrices"><Table headers={['Model','True negative','False positive','False negative','True positive']} rows={Object.entries(model.models).map(([n,v])=>[n,...v.confusion.flat()])}/></Panel></>}</>}
    {page===6&&<>{portfolio()}{data?.count>0&&<div className="grid-two"><Panel title="Recorded default probabilities"><Distribution values={data.distribution}/></Panel><Panel title="Risk tier mix"><Bars data={Object.entries(data.tiers).map(([name,value],i)=>({name,value,color:colors[i]}))}/></Panel></div>}</>}
    {page===7&&data&&<><div className="tiles"><Stat label="Monitoring population" value={data.count} note={'Drift minimum '+data.minimum}/><Stat label="Probability PSI" value={dec(data.probability_psi)} note={'Alert threshold '+data.threshold}/><Stat label="Observed labels" value={data.label_count} note="Outcomes recorded in prediction history"/></div><Panel title="Input drift">{data.drift.length?<Table headers={['Input','PSI','Status']} rows={[...data.drift].sort((a,b)=>b.psi-a.psi).map(d=>[pretty(d.feature),dec(d.psi),d.alert?'Review':'Within threshold'])}/>:<Empty>Collect more predictions to estimate input drift.</Empty>}</Panel><Panel title="Observed performance">{data.observed_performance?<><p>Operating threshold {pct(data.performance_threshold)}</p><Table headers={['ROC-AUC','Avg. precision','Precision','Recall','F1','Brier']} rows={[[...['roc_auc','pr_auc','precision','recall','f1','brier'].map(k=>dec(data.observed_performance[k]))]]}/></>:<Empty>Record outcomes in Prediction history.</Empty>}</Panel></>}
    {page===8&&<Panel title="Latest predictions"><Table headers={['Time','Prediction ID','Probability','Tier','Observed outcome']} rows={(data||[]).map(r=>[new Date(r.created).toLocaleString(),r.id,pct(r.probability),r.tier,<div className="row" key={r.id}><select aria-label={'Outcome for '+r.id} value={outcomes[r.id]??r.label??''} onChange={e=>setOutcomes({...outcomes,[r.id]:e.target.value})}><option value="">Unlabeled</option><option value="0">No default</option><option value="1">Default</option></select><button className="secondary" disabled={busy||(outcomes[r.id]??'')===''} onClick={()=>run(async()=>{await api('history/'+r.id+'/label',{defaulted:Number(outcomes[r.id])},'PUT');setRefresh(x=>x+1);setNotice('Outcome recorded.')})}>Save</button></div>])}/></Panel>}
    {page===9&&<><div className="grid-two"><Panel title="Evaluation report"><p>Export test metrics, preprocessing diagnostics, subgroup metrics and global SHAP.</p><button disabled={!model} onClick={()=>download('creditlens-evaluation.json',JSON.stringify(model,null,2),'application/json')}>Download report</button></Panel><Panel title="Risk policy">{data&&<form onSubmit={e=>{e.preventDefault();run(async()=>{await api('policy',data,'PUT');setNotice('Policy saved.')})}}><div className="policy-fields">{Object.keys(data).map(key=><label key={key}>{pretty(key)}<input type="number" step="any" value={data[key]??''} placeholder={key==='review'?'Use model threshold':''} onChange={e=>setData({...data,[key]:e.target.value===''?null:Number(e.target.value)})}/></label>)}</div><button disabled={busy}>Save policy</button></form>}</Panel></div><Panel title="Held-out fairness audit"><p>Recorded demographic groups are used for offline evaluation. Group differences may reflect data, measurement and sampling effects.</p><Table headers={['Attribute','Group','Records','Prevalence','Recall','False positive rate','Brier']} rows={Object.entries(model?.fairness||{}).flatMap(([attribute,groups])=>Object.entries(groups).map(([group,m])=>[pretty(attribute),group,m.n,pct(m.prevalence),pct(m.recall),pct(m.false_positive_rate),dec(m.brier)]))}/></Panel></>}
    <footer>Educational decision-support prototype · Estimates require human interpretation · <a href="/docs" target="_blank" rel="noreferrer">API docs</a></footer>
    </div></main></div>;
}
createRoot(document.getElementById('root')).render(<App/>);
