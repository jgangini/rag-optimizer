import { useDeferredValue, useMemo, useState, type ReactNode } from 'react';
import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query';
import { NavLink, Outlet, useLocation, useNavigate } from 'react-router-dom';

import { ragApi } from '../api';
import type { ConversationSummary } from '../types';
import { SearchChatsModal } from './SearchChatsModal';
import { Footer } from './Footer';

type IconName = 'home' | 'new-chat' | 'search' | 'calibration' | 'settings';
type NavigationItem = {
  id: string;
  label: string;
  description: string;
  icon: IconName;
  to?: string;
  action?: 'new-chat' | 'search-chats';
};

const navigation: NavigationItem[] = [
  { id: 'home', to: '/home', label: 'Home', description: 'Guía del laboratorio', icon: 'home' },
  { id: 'search-chats', action: 'search-chats', label: 'Buscar chats', description: 'Abrir historial', icon: 'search' },
  { id: 'new-chat', action: 'new-chat', label: 'Nuevo chat', description: 'Iniciar consulta', icon: 'new-chat' },
];

function NavIcon({ name }: { name: IconName }) {
  const common = 'h-5 w-5 fill-none stroke-current';
  if (name === 'home') {
    return <svg aria-hidden="true" viewBox="0 0 24 24" className={common} strokeWidth="1.8"><path d="m3.5 11 8.5-7 8.5 7v9h-6v-6h-5v6h-6z" strokeLinecap="round" strokeLinejoin="round" /></svg>;
  }
  if (name === 'new-chat') {
    return (
      <svg aria-hidden="true" viewBox="0 0 24 24" className="h-5 w-5 fill-current">
        <path fillRule="evenodd" clipRule="evenodd" d="M19.186 2.09c.521.25 1.136.612 1.625 1.101.49.49.852 1.104 1.1 1.625.313.654.11 1.408-.401 1.92l-7.214 7.213c-.31.31-.688.541-1.105.675l-4.222 1.353a.75.75 0 0 1-.943-.944l1.353-4.221a2.75 2.75 0 0 1 .674-1.105l7.214-7.214c.512-.512 1.266-.714 1.92-.402zm.211 2.516a3.608 3.608 0 0 0-.828-.586l-6.994 6.994a1.002 1.002 0 0 0-.178.241L9.9 14.102l2.846-1.496c.09-.047.171-.107.242-.178l6.994-6.994a3.61 3.61 0 0 0-.586-.828zM4.999 5.5A.5.5 0 0 1 5.47 5l5.53.005a1 1 0 0 0 0-2L5.5 3A2.5 2.5 0 0 0 3 5.5v12.577c0 .76.082 1.185.319 1.627.224.419.558.754.977.978.442.236.866.318 1.627.318h12.154c.76 0 1.185-.082 1.627-.318.42-.224.754-.559.978-.978.236-.442.318-.866.318-1.627V13a1 1 0 1 0-2 0v5.077c0 .459-.021.571-.082.684a.364.364 0 0 1-.157.157c-.113.06-.225.082-.684.082H5.923c-.459 0-.57-.022-.684-.082a.363.363 0 0 1-.157-.157c-.06-.113-.082-.225-.082-.684V5.5z" />
      </svg>
    );
  }
  if (name === 'search') {
    return <svg aria-hidden="true" viewBox="0 0 24 24" className={common} strokeWidth="1.8"><circle cx="10.5" cy="10.5" r="6.5" /><path d="m15.5 15.5 5 5" strokeLinecap="round" /></svg>;
  }
  if (name === 'settings') {
    return (
      <svg aria-hidden="true" viewBox="0 0 32 32" className="h-5 w-5 fill-current">
        <path d="M30.015 12.97l-2.567-0.569c-0.2-0.64-0.462-1.252-0.762-1.841l1.389-2.313c0.518-0.829 0.78-2.047 0-2.829l-1.415-1.414c-0.78-0.781-2.098-0.64-2.894-0.088l-2.251 1.434c-0.584-0.303-1.195-0.563-1.829-0.768l-0.576-2.598c-0.172-0.953-1.005-1.984-2.11-1.984h-2c-1.104 0-1.781 1.047-2 2l-0.642 2.567c-0.678 0.216-1.328 0.492-1.948 0.819l-2.308-1.47c-0.795-0.552-2.114-0.692-2.894 0.088l-1.415 1.414c-0.781 0.782-0.519 2 0 2.828l1.461 2.435c-0.274 0.552-0.517 1.123-0.705 1.72l-2.566 0.569c-0.953 0.171-1.984 1.005-1.984 2.109v2c0 1.105 1.047 1.782 2 2l2.598 0.649c0.179 0.551 0.404 1.080 0.658 1.593l-1.462 2.438c-0.518 0.828-0.78 2.047 0 2.828l1.415 1.414c0.78 0.782 2.098 0.64 2.894 0.089l2.313-1.474c0.623 0.329 1.277 0.608 1.96 0.823l0.64 2.559c0.219 0.953 0.896 2 2 2h2c1.105 0 1.938-1.032 2.11-1.985l0.577-2.604c0.628-0.203 1.23-0.459 1.808-0.758l2.256 1.438c0.796 0.552 2.114 0.692 2.895-0.089l1.415-1.414c0.78-0.782 0.518-2 0-2.828l-1.39-2.317c0.279-0.549 0.521-1.12 0.716-1.714l2.599-0.649c0.953-0.219 2-0.895 2-2v-2c0-1.104-1.031-1.938-1.985-2.11zM30.001 16.939c-0.085 0.061-0.245 0.145-0.448 0.192l-3.708 0.926-0.344 1.051c-0.155 0.474-0.356 0.954-0.597 1.428l-0.502 0.986 1.959 3.267c0.125 0.2 0.183 0.379 0.201 0.485l-1.316 1.314c-0.127-0.040-0.271-0.092-0.341-0.14l-3.292-2.099-1.023 0.529c-0.493 0.256-0.999 0.468-1.503 0.631l-1.090 0.352-0.824 3.723c-0.038 0.199-0.145 0.36-0.218 0.417h-1.8c-0.061-0.085-0.145-0.245-0.191-0.448l-0.921-3.681-1.066-0.338c-0.549-0.173-1.097-0.404-1.63-0.684l-1.028-0.543-3.293 2.099c-0.135 0.091-0.279 0.143-0.409 0.143l-1.311-1.276c0.018-0.104 0.072-0.274 0.181-0.449l2.045-3.408-0.487-0.98c-0.227-0.462-0.407-0.895-0.547-1.325l-0.343-1.052-3.671-0.918c-0.231-0.052-0.398-0.139-0.485-0.2v-1.86c0.001 0.001 0.002 0.001 0.005 0.001 0.034 0 0.198-0.117 0.335-0.142l3.772-0.835 0.346-1.103c0.141-0.449 0.333-0.917 0.588-1.43l0.487-0.98-2.024-3.373c-0.125-0.201-0.184-0.38-0.201-0.485l1.315-1.314c0.128 0.041 0.271 0.093 0.34 0.14l3.354 2.138 1.027-0.542c0.527-0.278 1.073-0.507 1.622-0.682l1.063-0.338 0.912-3.649c0.053-0.231 0.138-0.398 0.2-0.485h1.859c-0.014 0.020 0.115 0.195 0.142 0.339l0.84 3.794 1.089 0.352c0.511 0.165 1.023 0.38 1.523 0.639l1.023 0.532 3.224-2.053c0.135-0.092 0.279-0.143 0.409-0.143l1.313 1.276c-0.017 0.104-0.072 0.276-0.181 0.45l-1.98 3.296 0.505 0.988c0.273 0.533 0.48 1.033 0.635 1.529l0.346 1.104 3.697 0.82c0.224 0.041 0.398 0.171 0.434 0.241zM16.013 9.99c-3.321 0-6.023 2.697-6.023 6.010s2.702 6.010 6.023 6.010 6.023-2.697 6.023-6.009c0-3.313-2.702-6.010-6.023-6.010zM16 20c-2.205 0-4-1.794-4-4s1.794-4 4-4c2.206 0 4 1.794 4 4s-1.794 4-4 4z" />
      </svg>
    );
  }
  return (
    <svg aria-hidden="true" viewBox="0 0 24 24" className={common} strokeWidth="1.8">
      <path d="M5 18V9m7 9V5m7 13v-6M3.5 18.5h17" strokeLinecap="round" />
      <circle cx="5" cy="7" r="2" />
      <circle cx="12" cy="3" r="2" />
      <circle cx="19" cy="10" r="2" />
    </svg>
  );
}

function SidebarToggleIcon({ collapsed }: { collapsed: boolean }) {
  return (
    <svg aria-hidden="true" viewBox="0 0 24 24" className="h-5 w-5 fill-none stroke-current" strokeWidth="1.5" strokeLinecap="round" strokeLinejoin="round">
      <path d="M21.97 15V9C21.97 4 19.97 2 14.97 2H8.96997C3.96997 2 1.96997 4 1.96997 9V15C1.96997 20 3.96997 22 8.96997 22H14.97C19.97 22 21.97 20 21.97 15Z" />
      <path d={collapsed ? 'M14.97 2V22' : 'M7.96997 2V22'} />
      <path d={collapsed ? 'M7.96997 9.43994L10.53 11.9999L7.96997 14.5599' : 'M14.97 9.43994L12.41 11.9999L14.97 14.5599'} />
    </svg>
  );
}

function navClassName(active: boolean, compact = false): string {
  return [
    compact
      ? 'sidebar-nav-compact flex h-11 w-11 items-center justify-center rounded-md p-0 text-[11px] font-semibold transition-colors duration-200'
      : 'flex min-h-12 w-full items-center gap-3 px-4 py-3 text-left text-xs font-medium transition-colors duration-200',
    active
      ? 'bg-[#c74634]/95 text-white shadow-[0_10px_24px_rgba(199,70,52,0.22)]'
      : 'text-gray-300 hover:bg-white/[0.07] hover:text-gray-100',
  ].join(' ');
}

function relativeTime(value: string): string {
  const date = new Date(value);
  if (Number.isNaN(date.getTime())) return '';
  const minutes = Math.max(1, Math.floor((Date.now() - date.getTime()) / 60_000));
  if (minutes < 60) return `${minutes} min`;
  const hours = Math.floor(minutes / 60);
  if (hours < 24) return `${hours} h`;
  const days = Math.floor(hours / 24);
  return days < 7 ? `${days} d` : date.toLocaleDateString('es', { day: '2-digit', month: '2-digit' });
}

function SidebarNavigation({
  children,
  onAction,
  collapsed,
}: {
  children?: ReactNode;
  onAction: (action: NonNullable<NavigationItem['action']>) => void;
  collapsed: boolean;
}) {
  const location = useLocation();
  return (
    <>
      <nav className="mt-5 space-y-0.5" aria-label="Navegación principal">
        {navigation.map((item) => {
          const active = item.to ? location.pathname === item.to : item.action === 'new-chat' && location.pathname === '/chat';
          if (item.to) {
            return (
              <NavLink key={item.id} to={item.to} className={navClassName(active, collapsed)} title={collapsed ? item.label : undefined}>
                <NavIcon name={item.icon} />
                {!collapsed ? <span className="min-w-0 truncate">{item.label}</span> : null}
              </NavLink>
            );
          }
          return (
            <button key={item.id} type="button" className={navClassName(active, collapsed)} onClick={() => onAction(item.action!)} title={collapsed ? item.label : undefined}>
              <NavIcon name={item.icon} />
              {!collapsed ? <span className="min-w-0 truncate">{item.label}</span> : null}
            </button>
          );
        })}
      </nav>
      {children}
    </>
  );
}

export function AppShell() {
  const navigate = useNavigate();
  const location = useLocation();
  const queryClient = useQueryClient();
  const [searchOpen, setSearchOpen] = useState(false);
  const [search, setSearch] = useState('');
  const [conversationToDelete, setConversationToDelete] = useState<ConversationSummary | null>(null);
  const [sidebarCollapsed, setSidebarCollapsed] = useState(false);
  const deferredSearch = useDeferredValue(search.trim());

  const recentConversations = useQuery({
    queryKey: ['conversations', 'recent'],
    queryFn: () => ragApi.listConversations(undefined, '', 20),
    retry: false,
  });
  const searchedConversations = useQuery({
    queryKey: ['conversations', 'search', deferredSearch],
    queryFn: () => ragApi.listConversations(undefined, deferredSearch, 50),
    enabled: searchOpen,
    retry: false,
  });
  const deleteConversation = useMutation({
    mutationFn: (conversationId: string) => ragApi.deleteConversation(conversationId),
    onSuccess: async (_, conversationId) => {
      if (location.pathname === '/chat' && new URLSearchParams(location.search).get('conversation_id') === conversationId) {
        navigate('/chat?new=1', { replace: true });
      }
      queryClient.setQueriesData<ConversationSummary[]>({ queryKey: ['conversations'] }, (items) =>
        items?.filter((item) => item.id !== conversationId),
      );
      setConversationToDelete(null);
      await queryClient.invalidateQueries({ queryKey: ['conversations'] });
    },
  });

  const recent = recentConversations.data ?? [];
  const chatLayout = location.pathname === '/chat';
  const searchItems = useMemo(() => searchedConversations.data ?? [], [searchedConversations.data]);

  const handleAction = (action: NonNullable<NavigationItem['action']>) => {
    if (action === 'search-chats') {
      setSearchOpen(true);
      return;
    }
    navigate('/chat?new=1');
  };

  const openConversation = (conversation: ConversationSummary) => {
    setSearchOpen(false);
    navigate(`/chat?conversation_id=${encodeURIComponent(conversation.id)}`);
  };

  const requestDeleteConversation = (conversation: ConversationSummary) => {
    deleteConversation.reset();
    setConversationToDelete(conversation);
  };

  return (
    <div className={'app-shell min-h-screen w-full min-w-0 overflow-x-hidden pb-9 transition-[padding] duration-300 ' + (sidebarCollapsed ? 'md:pl-16' : 'md:pl-[228px]')}>
      <a href="#main-content" className="skip-link">Saltar al contenido</a>

      <aside className={'app-sidebar fixed inset-y-0 left-0 z-40 hidden h-[calc(100vh-2.25rem)] flex-col px-2 pb-1 pt-5 text-white transition-[width] duration-300 md:flex ' + (sidebarCollapsed ? 'w-16' : 'w-[228px]')}>
        <div className={'flex h-10 items-center py-1 ' + (sidebarCollapsed ? 'justify-center px-0' : 'justify-between px-2')}>
          {!sidebarCollapsed ? <p className="min-w-0 truncate font-mono text-sm font-semibold">RAG Optimizer</p> : null}
          <button type="button" className="sidebar-toggle-button inline-flex items-center justify-center p-0 text-gray-300 transition-colors hover:text-white" onClick={() => setSidebarCollapsed((collapsed) => !collapsed)} aria-label={sidebarCollapsed ? 'Expandir barra lateral' : 'Plegar barra lateral'} title={sidebarCollapsed ? 'Expandir barra lateral' : 'Plegar barra lateral'}>
            <SidebarToggleIcon collapsed={sidebarCollapsed} />
          </button>
        </div>

        <SidebarNavigation onAction={handleAction} collapsed={sidebarCollapsed}>
          {!sidebarCollapsed ? <section className="mt-4 flex min-h-0 flex-1 flex-col" aria-labelledby="recent-chats-title">
            <h2 id="recent-chats-title" className="px-4 pb-2 text-sm font-medium text-white/90">Chats</h2>
            <div className="min-h-0 flex-1 overflow-y-auto px-2 pr-4">
              {recentConversations.isPending ? (
                <p className="px-2 py-2 text-xs text-gray-400">Cargando…</p>
              ) : recentConversations.error ? (
                <p className="px-2 py-2 text-xs text-red-300">No se pudo cargar el historial.</p>
              ) : recent.length === 0 ? (
                <p className="px-2 py-2 text-xs text-gray-400">Aún no hay chats.</p>
              ) : (
                <ul className="space-y-0.5">
                  {recent.map((conversation) => (
                    <li key={conversation.id}>
                      <button
                        type="button"
                        onClick={() => openConversation(conversation)}
                        className={'flex min-h-11 w-full items-center gap-2 rounded-xl px-3 py-2 text-left text-sm transition-colors ' + (location.pathname === '/chat' && location.search.includes(conversation.id) ? 'bg-white/10 text-white' : 'text-gray-100 hover:bg-white/5')}
                        title={conversation.title}
                      >
                        <span className="min-w-0 flex-1 truncate text-sm">{conversation.title || 'Chat sin título'}</span>
                        <span className="shrink-0 text-[11px] font-medium text-gray-400">{relativeTime(conversation.updated_at)}</span>
                      </button>
                    </li>
                  ))}
                </ul>
              )}
            </div>
          </section> : <div className="flex-1" />}
        </SidebarNavigation>

        <div className={'mt-auto flex border-t border-white/10 py-2 ' + (sidebarCollapsed ? 'justify-center px-0' : 'px-2')}>
          <NavLink
            to="/settings"
            className={navClassName(location.pathname === '/settings', sidebarCollapsed)}
            title={sidebarCollapsed ? 'Settings' : undefined}
          >
            <NavIcon name="settings" />
            {!sidebarCollapsed ? <span className="min-w-0 truncate">Settings</span> : null}
          </NavLink>
        </div>
      </aside>

      <div className="min-w-0">
        <nav className="grid grid-cols-4 border-b border-white/10 bg-[#201d1b] p-1 md:hidden" aria-label="Navegación móvil">
          {navigation.map((item) => {
            const active = item.to ? location.pathname === item.to : item.action === 'new-chat' && location.pathname === '/chat';
            const content = <><NavIcon name={item.icon} /><span className="max-w-full truncate">{item.label.replace(' chats', '')}</span></>;
            return item.to ? (
              <NavLink key={item.id} to={item.to} className={navClassName(active, true)}>{content}</NavLink>
            ) : (
              <button key={item.id} type="button" className={navClassName(active, true)} onClick={() => handleAction(item.action!)}>{content}</button>
            );
          })}
          <NavLink to="/settings" className={navClassName(location.pathname === '/settings', true)}>
            <NavIcon name="settings" /><span>Ajustes</span>
          </NavLink>
        </nav>

        <main
          id="main-content"
          className={chatLayout
            ? 'app-main-chat w-full min-w-0 overflow-hidden'
            : 'mx-auto w-full min-w-0 max-w-[96rem] px-4 py-6 sm:px-6 md:px-8 md:py-8'}
        >
          <Outlet />
        </main>
      </div>

      <Footer />

      <SearchChatsModal
        open={searchOpen}
        onClose={() => setSearchOpen(false)}
        conversations={searchItems}
        loading={searchedConversations.isPending}
        error={searchedConversations.error}
        search={search}
        onSearch={setSearch}
        onOpen={openConversation}
        onDelete={requestDeleteConversation}
        confirmation={conversationToDelete ? {
          title: conversationToDelete.title || 'Chat sin título',
          pending: deleteConversation.isPending,
          error: deleteConversation.error,
          onCancel: () => setConversationToDelete(null),
          onConfirm: () => deleteConversation.mutate(conversationToDelete.id),
        } : undefined}
      />
    </div>
  );
}
