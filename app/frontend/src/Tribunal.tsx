import { useState } from 'react';
import { createRoot } from 'react-dom/client';
import { ChatBubble } from './pages/ChatPage';
import { ReportView } from './components/AgenticCalibrationAnalyticsPanel';
import type { CalibrationExperiment, ConversationMessage, StrategyProfile } from './types';
import './styles.css';

type Demo = { id: string; messages: ConversationMessage[]; reports: CalibrationExperiment[] };
const strategies = new Map<string, StrategyProfile>();

function Portal({ data }: { data: Demo }) {
  const [selected, select] = useState(0);
  const experiment = data.reports[selected];
  const chat = location.pathname === '/chat';
  const link = (active: boolean) => 'block rounded-xl px-4 py-3 font-semibold ' + (active ? 'bg-[#bd412f] text-white' : 'text-stone-200 hover:bg-white/10');
  return <div className="min-h-screen md:grid md:grid-cols-[14rem_minmax(0,1fr)]">
    <aside className="app-sidebar flex flex-wrap items-center gap-2 p-3 text-sm text-white md:sticky md:top-0 md:h-screen md:flex-col md:items-stretch">
      <strong className="w-full p-3 font-mono text-base">RAG Optimizer</strong>
      <nav className="flex flex-wrap gap-1 md:flex-col" aria-label="Demostración">
        <a className={link(chat)} aria-current={chat ? 'page' : undefined} href={'/chat?conversation_id=' + data.id}>Chat · BM25</a>
        <a className={link(!chat)} aria-current={!chat ? 'page' : undefined} href="/home#agentic-analytics">Reportes y comparador</a>
      </nav>
      <form className="md:mt-auto" method="post" action="/logout"><button className={link(false)}>Cerrar sesión</button></form>
    </aside>
    {chat ? <main className="chat-panel-surface min-w-0 text-white">
      <header className="flex flex-wrap items-center justify-between gap-2 border-b border-white/15 p-5">
        <h1 className="font-semibold">EnterpriseRAG Experimental 500×5000</h1>
        <span className="text-sm text-stone-300">Conversación guardada · Solo lectura</span>
      </header>
      <section className="chat-start-surface space-y-6 p-4 md:p-8" aria-label="Chat RAG">
        {data.messages.map(m => <ChatBubble key={m.id} strategyMap={strategies}
          item={{ role: m.role, id: String(m.id), content: m.content, strategyId: m.strategy_id ?? '', response: m.response }} />)}
      </section>
    </main> : <main id="agentic-analytics" className="min-w-0 p-3 md:p-7">
      <section className="panel min-w-0 space-y-5 p-3 md:p-5">
        <header><p className="eyebrow">Analytics de calibración</p><h1 className="mt-1 text-2xl font-bold text-ink">Reportes</h1></header>
        <div><label className="field-label" htmlFor="analytics-reference-report">Informe de referencia</label>
          <select className="field max-w-xl" id="analytics-reference-report" value={selected} onChange={e => select(Number(e.target.value))}>
            {data.reports.map((r, i) => <option key={i} value={i}>{r.result?.report_label}</option>)}
          </select>
        </div>
        <ReportView key={selected} experiment={experiment} report={experiment.report} />
      </section>
    </main>}
  </div>;
}

const root = createRoot(document.getElementById('root')!);
window.addEventListener('pageshow', e => { if (e.persisted) location.reload(); });
fetch('/demo.json').then(async response => {
  if (response.status === 401) return location.replace('/login');
  if (!response.ok) throw new Error();
  root.render(<Portal data={await response.json()} />);
}).catch(() => root.render(<p role="alert">No se pudo cargar la demostración. <a href="/">Volver a intentar</a></p>));
