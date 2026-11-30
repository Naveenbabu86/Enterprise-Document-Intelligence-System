let activeSession = null;
let knowledgeBases = [];
let datasetSelected = false;
let token = ""; // Intentionally only in JS memory; not localStorage.
let sessionKey = 'edis.activeSession';
let accountEnabled = false;
let conversationId = null;
const conversationIdPattern = /^[a-f0-9]{32}$/;
const runningOperations = new Map();
let conversationListRequest = 0;
const operationLabels = {
  'dataset-btn': 'Loading dataset',
  'ask-btn': 'Preparing a reply',
  'analyze-btn': 'Generating summary',
  'compare-btn': 'Comparing documents',
};
const $ = id => document.getElementById(id);
const headers = () => token ? { Authorization: `Bearer ${token}` } : {};
async function request(url, options = {}, { includeHeaders = false } = {}) {
  const response = await fetch(url, { ...options, headers: { ...headers(), ...(options.headers || {}) } });
  if (response.status === 401 && accountEnabled) window.location.replace('/login');
  let data;
  try { data = await response.json(); } catch { data = {}; }
  if (!response.ok) {
    const detail = Array.isArray(data.detail) ? data.detail.map(item => item.msg).join('; ') : data.detail;
    const error = new Error(detail || `HTTP ${response.status}`);
    error.status = response.status;
    throw error;
  }
  return includeHeaders ? { data, headers: response.headers } : data;
}
async function streamRequest(url, body, onEvent) {
  const response = await fetch(url, {
    method: 'POST',
    headers: { ...headers(), 'Content-Type': 'application/json', Accept: 'text/event-stream' },
    body: JSON.stringify(body),
  });
  if (response.status === 401 && accountEnabled) window.location.replace('/login');
  if (!response.ok) {
    let data = {};
    try { data = await response.json(); } catch {}
    throw new Error(data.detail || `HTTP ${response.status}`);
  }
  if (!response.body) throw new Error('The server did not start a chat stream.');

  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  let buffer = '';
  function dispatch(frame) {
    const data = frame.split(/\r?\n/).find(line => line.startsWith('data: '))?.slice(6);
    if (!data) return;
    const event = JSON.parse(data);
    if (event.type === 'error') throw new Error(event.message);
    onEvent(event);
  }
  try {
    while (true) {
      const { done, value } = await reader.read();
      buffer += decoder.decode(value || new Uint8Array(), { stream: !done });
      let boundary;
      while ((boundary = buffer.search(/\r?\n\r?\n/)) !== -1) {
        const frame = buffer.slice(0, boundary);
        const delimiter = buffer.slice(boundary).match(/^\r?\n\r?\n/)[0];
        buffer = buffer.slice(boundary + delimiter.length);
        dispatch(frame);
      }
      if (done) break;
    }
    if (buffer.trim()) dispatch(buffer);
  } catch (error) {
    await reader.cancel();
    throw error;
  }
}
async function waitForJob(jobId) {
  while (true) {
    const job = await request(`/api/jobs/${jobId}`);
    if (job.status === 'succeeded') return job;
    if (job.status === 'failed') throw new Error(job.detail);
    await new Promise(resolve => setTimeout(resolve, 1000));
  }
}
function show(id, value) { $(id).textContent = typeof value === 'string' ? value : JSON.stringify(value, null, 2); }
function busy(id, state) { $(id).disabled = state; }
const workspaceAccount = mountWorkspaceAccount(request, (workflow, instructions) => {
  const editor = instructionEditors.find(item => item.workflow === workflow);
  if (!editor.edited) {
    editor.input.value = instructions;
    if (instructions) $(`${editor.id}-panel`).open = true;
  }
});
function processing(id, state, label = operationLabels[id]) {
  const button = $(id);
  button.setAttribute('aria-busy', String(state));
  busy(id, state);
  if (id === 'ask-btn') {
    busy('new-chat-btn', state);
    busy('knowledge-base-select', state);
  }
  if (state) runningOperations.set(id, label);
  else runningOperations.delete(id);

  const labels = [...runningOperations.values()];
  $('processing-status').hidden = labels.length === 0;
  show('processing-message', labels.length > 1 ? `${labels.length} operations in progress` : labels[0] || '');
}
if ($('token-save')) {
  $('token-save').addEventListener('click', () => { token = $('token').value.trim(); $('token').value = ''; alert(token ? 'Token set for this browser tab.' : 'Token cleared.'); });
}
const workspaceTabs = [...document.querySelectorAll('.tab')];
const workspaceShell = document.querySelector('.app-shell');
const workspaceLayout = document.querySelector('.workspace-layout');
const workspaceSidebar = $('workspace-sidebar');
const sidebarToggle = $('workspace-sidebar-toggle');
const sidebarBackdrop = $('sidebar-backdrop');
const sidebarResizer = $('sidebar-resizer');
const mobileSidebarQuery = window.matchMedia('(max-width: 760px)');
const sidebarWidthStorageKey = 'edis.workspace.sidebarWidth';
const minimumSidebarWidth = 256;
const maximumSidebarWidth = 480;
const minimumMainWidth = 320;

function sidebarWidthLimit() {
  return Math.max(
    minimumSidebarWidth,
    Math.min(
      maximumSidebarWidth,
      workspaceLayout.clientWidth - minimumMainWidth - sidebarResizer.offsetWidth,
    ),
  );
}
function setSidebarWidth(width, persist = false) {
  const maximum = sidebarWidthLimit();
  const bounded = Math.round(Math.min(maximum, Math.max(minimumSidebarWidth, width)));
  workspaceLayout.style.setProperty('--sidebar-width', `${bounded}px`);
  sidebarResizer.setAttribute('aria-valuemax', String(maximum));
  sidebarResizer.setAttribute('aria-valuenow', String(bounded));
  if (persist) {
    try {
      window.localStorage.setItem(sidebarWidthStorageKey, String(bounded));
    } catch (error) {
      console.warn('Could not save sidebar width preference.', error);
    }
  }
  return bounded;
}
function savedSidebarWidth() {
  try {
    const width = Number(window.localStorage.getItem(sidebarWidthStorageKey));
    return Number.isFinite(width) && width > 0 ? width : 304;
  } catch (error) {
    console.warn('Could not read sidebar width preference.', error);
    return 304;
  }
}
function resizeSidebarFromPointer(clientX) {
  const layoutLeft = workspaceLayout.getBoundingClientRect().left;
  setSidebarWidth(clientX - layoutLeft - sidebarResizer.offsetWidth / 2);
}
setSidebarWidth(savedSidebarWidth());
let sidebarResizePointer = null;
sidebarResizer.addEventListener('pointerdown', event => {
  if (mobileSidebarQuery.matches || workspaceShell.classList.contains('sidebar-collapsed') || event.button !== 0) return;
  event.preventDefault();
  sidebarResizePointer = event.pointerId;
  workspaceLayout.classList.add('is-resizing');
  sidebarResizer.focus();
  sidebarResizer.setPointerCapture(event.pointerId);
  resizeSidebarFromPointer(event.clientX);
});
sidebarResizer.addEventListener('pointermove', event => {
  if (event.pointerId === sidebarResizePointer) resizeSidebarFromPointer(event.clientX);
});
function finishSidebarResize(event) {
  if (event.pointerId !== sidebarResizePointer) return;
  setSidebarWidth(workspaceSidebar.getBoundingClientRect().width, true);
  workspaceLayout.classList.remove('is-resizing');
  if (sidebarResizer.hasPointerCapture(event.pointerId)) sidebarResizer.releasePointerCapture(event.pointerId);
  sidebarResizePointer = null;
}
sidebarResizer.addEventListener('pointerup', finishSidebarResize);
sidebarResizer.addEventListener('pointercancel', finishSidebarResize);
sidebarResizer.addEventListener('lostpointercapture', finishSidebarResize);
sidebarResizer.addEventListener('keydown', event => {
  if (mobileSidebarQuery.matches || workspaceShell.classList.contains('sidebar-collapsed')) return;
  let width = workspaceSidebar.getBoundingClientRect().width;
  if (event.key === 'ArrowLeft') width -= 16;
  else if (event.key === 'ArrowRight') width += 16;
  else if (event.key === 'Home') width = minimumSidebarWidth;
  else if (event.key === 'End') width = sidebarWidthLimit();
  else return;
  event.preventDefault();
  setSidebarWidth(width, true);
});
window.addEventListener('resize', () => {
  if (!mobileSidebarQuery.matches && !workspaceShell.classList.contains('sidebar-collapsed')) {
    const currentWidth = Number.parseFloat(workspaceLayout.style.getPropertyValue('--sidebar-width'));
    setSidebarWidth(Number.isFinite(currentWidth) ? currentWidth : savedSidebarWidth());
  }
});
function setSidebarCollapsed(collapsed) {
  workspaceAccount.closeMenu();
  workspaceShell.classList.toggle('sidebar-collapsed', collapsed);
  sidebarToggle.setAttribute('aria-expanded', String(!collapsed));
  const label = collapsed
    ? 'Open navigation sidebar'
    : mobileSidebarQuery.matches ? 'Close navigation sidebar' : 'Collapse navigation sidebar';
  sidebarToggle.setAttribute('aria-label', label);
  sidebarToggle.title = label;
  sidebarBackdrop.hidden = !mobileSidebarQuery.matches || collapsed;
  if (collapsed && (workspaceSidebar.contains(document.activeElement) || sidebarBackdrop === document.activeElement)) {
    sidebarToggle.focus();
  } else if (!collapsed && mobileSidebarQuery.matches) {
    const activeTab = workspaceSidebar.querySelector('.tab.active');
    if (activeTab) activeTab.focus();
  }
}
setSidebarCollapsed(mobileSidebarQuery.matches);
sidebarToggle.addEventListener('click', () => {
  setSidebarCollapsed(!workspaceShell.classList.contains('sidebar-collapsed'));
});
sidebarBackdrop.addEventListener('click', () => setSidebarCollapsed(true));
document.addEventListener('keydown', event => {
  if (event.key === 'Escape' && !event.defaultPrevented && !document.querySelector('dialog[open], #conversation-menu:popover-open') &&
      mobileSidebarQuery.matches && !workspaceShell.classList.contains('sidebar-collapsed')) {
    setSidebarCollapsed(true);
  }
});
const syncSidebarMode = event => {
  setSidebarCollapsed(event.matches);
  if (!event.matches) setSidebarWidth(savedSidebarWidth());
};
if (mobileSidebarQuery.addEventListener) mobileSidebarQuery.addEventListener('change', syncSidebarMode);
else mobileSidebarQuery.addListener(syncSidebarMode);
function readSidebarPreference(key) {
  try {
    return window.localStorage.getItem(key) === 'true';
  } catch (error) {
    console.warn(`Could not read sidebar preference "${key}".`, error);
    return false;
  }
}
function saveSidebarPreference(key, expanded) {
  try {
    window.localStorage.setItem(key, String(expanded));
  } catch (error) {
    console.warn(`Could not save sidebar preference "${key}".`, error);
  }
}
function initializeSidebarDisclosure(toggleId, contentId, storageKey) {
  const toggle = $(toggleId);
  const content = $(contentId);
  function setExpanded(expanded, persist = false) {
    toggle.setAttribute('aria-expanded', String(expanded));
    content.classList.toggle('is-collapsed', !expanded);
    if (persist) saveSidebarPreference(storageKey, expanded);
  }
  setExpanded(readSidebarPreference(storageKey));
  toggle.addEventListener('click', () => {
    setExpanded(toggle.getAttribute('aria-expanded') !== 'true', true);
  });
}
initializeSidebarDisclosure(
  'knowledge-base-toggle',
  'knowledge-base-content',
  'edis.workspace.knowledgeBaseExpanded',
);
initializeSidebarDisclosure(
  'document-library-toggle',
  'document-library-content',
  'edis.workspace.documentLibraryExpanded',
);
function selectWorkspaceTab(tab) {
  for (const candidate of workspaceTabs) {
    const selected = candidate === tab;
    candidate.classList.toggle('active', selected);
    candidate.setAttribute('aria-selected', String(selected));
  }
  for (const panel of document.querySelectorAll('.panel')) {
    panel.classList.toggle('active', panel.id === tab.dataset.tab);
  }
  $('workspace-view-title').textContent = tab.dataset.title;
  $('workspace-view-description').textContent = tab.dataset.description;
  $('conversation-history').hidden = tab.dataset.tab !== 'chat';
}
const initialTab = new URLSearchParams(window.location.search).get('tab');
const requestedTab = workspaceTabs.find(tab => tab.dataset.tab === initialTab);
if (requestedTab) selectWorkspaceTab(requestedTab);
for (const tab of workspaceTabs) {
  tab.addEventListener('click', () => {
    selectWorkspaceTab(tab);
    const url = new URL(window.location.href);
    if (tab.dataset.tab === 'chat') url.searchParams.delete('tab');
    else url.searchParams.set('tab', tab.dataset.tab);
    window.history.replaceState(null, '', url);
    if (mobileSidebarQuery.matches) setSidebarCollapsed(true);
  });
}
const chatFiles = $('chat-files');
chatFiles.addEventListener('change', () => {
  const count = chatFiles.files.length;
  if (!count) return;
  clearDatasetSelection();
  show('knowledge-base-status', `${count} file${count === 1 ? '' : 's'} selected. Enter a name and choose Create.`);
});
$('upload-btn').addEventListener('click', () => chatFiles.click());
$('dataset-btn').addEventListener('click', async () => {
  setSourceButtons(true);
  busy('knowledge-base-create', true);
  processing('dataset-btn', true);
  show('knowledge-base-status', 'Reading the dataset folder…');
  try {
    const { files } = await request('/api/dataset/files');
    chatFiles.value = '';
    datasetSelected = true;
    $('dataset-selection').hidden = false;
    show('dataset-file-count', `${files.length} dataset file${files.length === 1 ? '' : 's'} selected`);
    $('dataset-file-list').replaceChildren(...files.map(file => resultNode('li', null, file)));
    show('knowledge-base-status', 'Enter a name and choose Create to index the selected files.');
    $('knowledge-base-name').focus();
  } catch (error) {
    clearDatasetSelection();
    show('knowledge-base-status', `Could not load dataset: ${error.message}`);
  } finally {
    processing('dataset-btn', false);
    busy('knowledge-base-create', false);
    setSourceButtons(false);
  }
});
function clearDatasetSelection() {
  datasetSelected = false;
  $('dataset-selection').hidden = true;
  $('dataset-file-list').replaceChildren();
}
$('dataset-clear').addEventListener('click', () => {
  clearDatasetSelection();
  show('knowledge-base-status', 'Dataset selection cleared.');
});
function setSourceButtons(state) {
  busy('chat-files', state);
  busy('upload-btn', state);
  busy('dataset-btn', state);
}
function chatStatus(message, error = false) {
  $('chat-status').dataset.error = String(error);
  show('chat-status', message);
}
function conversationKey() {
  return `${sessionKey}.conversation.${activeSession ?? 'general'}`;
}
function savedConversationId() {
  let id;
  try { id = sessionStorage.getItem(conversationKey()); } catch {}
  return conversationIdPattern.test(id) ? id : null;
}
function startConversation(id) {
  conversationId = id ?? [...crypto.getRandomValues(new Uint8Array(16))]
    .map(byte => byte.toString(16).padStart(2, '0')).join('');
  try { sessionStorage.setItem(conversationKey(), conversationId); } catch {}
}
async function loadKnowledgeBases(selectedId = activeSession) {
  const { sessions } = await request('/api/sessions');
  knowledgeBases = sessions;
  const select = $('knowledge-base-select');
  const options = [new Option('General chat', '')];
  for (const session of knowledgeBases) {
    const option = new Option(`${session.name} · ${session.documents.length} files`, session.session_id);
    options.push(option);
  }
  select.replaceChildren(...options);
  const selected = knowledgeBases.some(session => session.session_id === selectedId) ? selectedId : '';
  select.value = selected;
  $('knowledge-base-delete').disabled = !selected;
  return knowledgeBases;
}
function renderDocumentLibrary(documents = []) {
  const list = $('document-library-list');
  list.replaceChildren();
  if (!activeSession) {
    show('document-library-status', 'Select a knowledge base to view its files.');
    return;
  }
  show('document-library-status', documents.length ? `${documents.length} indexed document${documents.length === 1 ? '' : 's'}.` : 'No documents in this knowledge base yet.');
  for (const document of documents) {
    const item = resultNode('li', 'document-library-entry');
    const details = document.pages === 1 ? '1 page' : `${document.pages} pages`;
    const content = resultNode('div');
    content.append(resultNode('strong', null, document.name), resultNode('span', null, `${details} · ${document.chunks} chunks`));
    const remove = resultNode('button', 'button button-small button-danger document-delete', 'Remove');
    remove.type = 'button';
    remove.setAttribute('aria-label', `Remove ${document.name}`);
    remove.addEventListener('click', () => deleteIndexedDocument(document));
    item.append(content, remove);
    list.append(item);
  }
}
function activateSession(sessionId, history = [], documents = []) {
  const currentId = activeSession === sessionId ? conversationId : null;
  activeSession = sessionId;
  try { sessionStorage.setItem(sessionKey, sessionId); } catch {}
  $('knowledge-base-select').value = sessionId;
  $('knowledge-base-delete').disabled = false;
  renderDocumentLibrary(documents);
  const latestId = history.findLast(turn => conversationIdPattern.test(turn.conversation_id))?.conversation_id;
  startConversation(currentId ?? savedConversationId() ?? latestId);
  show('chat-intro', 'AI can make mistakes. Verify important information.');
  renderConversation(history.filter(turn => turn.conversation_id === conversationId));
  chatStatus('');
  loadConversations();
}
function showRestoredSession(session) {
  activateSession(session.session_id, session.history, session.documents);
  show('session-status', `Using ${session.name} with ${session.documents.length} indexed documents.`);
}
async function refreshActiveKnowledgeBase() {
  if (!activeSession) return;
  const sessionId = activeSession;
  const session = await request(`/api/sessions/${sessionId}`);
  if (activeSession !== sessionId) return;
  await loadKnowledgeBases(sessionId);
  if (activeSession !== sessionId) return;
  activateSession(session.session_id, session.history, session.documents);
}
async function deleteIndexedDocument(document) {
  const sessionId = activeSession;
  if (!sessionId || !window.confirm(`Remove "${document.name}" from this knowledge base?`)) return;
  show('document-library-status', `Removing ${document.name}…`);
  try {
    await request(`/api/sessions/${sessionId}/documents/${document.sha256}`, { method: 'DELETE' });
    if (activeSession !== sessionId) return;
    await refreshActiveKnowledgeBase();
    show('session-status', `${document.name} was removed from the knowledge base.`);
  } catch (error) {
    show('document-library-status', `Could not remove document: ${error.message}`);
  }
}
function conversationPath(sessionId, id = '') {
  const scope = sessionId ? `?${new URLSearchParams({ session_id: sessionId })}` : '';
  return `/api/conversations${id ? `/${id}` : ''}${scope}`;
}
async function loadConversations() {
  const status = $('conversation-list-status');
  const list = $('conversation-list');
  const pending = ++conversationListRequest;
  const requestedSession = activeSession;
  closeConversationMenu();
  list.replaceChildren();
  show('conversation-list-status', 'Loading chats…');
  try {
    const { conversations } = await request(conversationPath(requestedSession));
    if (pending !== conversationListRequest || requestedSession !== activeSession) return;
    if (!conversations.length) {
      show('conversation-list-status', 'No saved chats yet.');
      return;
    }
    show('conversation-list-status', `${conversations.length} saved chat${conversations.length === 1 ? '' : 's'}.`);
    for (const conversation of conversations) {
      const item = resultNode('li', 'conversation-entry');
      const button = resultNode('button', 'conversation-open', conversation.title);
      button.dataset.conversationId = conversation.conversation_id;
      button.type = 'button';
      button.title = `${conversation.title} · ${conversation.message_count} messages`;
      if (conversation.conversation_id === conversationId) button.setAttribute('aria-current', 'true');
      button.addEventListener('click', () => openConversation(conversation.conversation_id));
      const more = resultNode('button', 'conversation-more', '⋯');
      more.type = 'button';
      more.title = 'Chat options';
      more.setAttribute('popovertarget', 'conversation-menu');
      more.setAttribute('aria-label', `Options for chat: ${conversation.title}`);
      more.setAttribute('aria-controls', 'conversation-menu');
      more.setAttribute('aria-expanded', 'false');
      more.addEventListener('click', event => {
        event.preventDefault();
        toggleConversationMenu(more, conversation, requestedSession);
      });
      item.append(button, more);
      list.append(item);
    }
  } catch (error) {
    if (pending === conversationListRequest && requestedSession === activeSession) {
      show('conversation-list-status', `Could not load chat history: ${error.message}`);
    }
  }
}
async function openConversation(id) {
  if ($('ask-btn').disabled) return;
  const requestedSession = activeSession;
  try {
    const { history } = await request(conversationPath(requestedSession, id));
    if (requestedSession !== activeSession) return;
    startConversation(id);
    renderConversation(history);
    chatStatus('');
    loadConversations();
  } catch (error) {
    chatStatus(`Could not open this conversation: ${error.message}`, true);
  }
}
const conversationMenu = $('conversation-menu');
let conversationMenuTarget;
function closeConversationMenu() {
  if (conversationMenu.matches(':popover-open')) conversationMenu.hidePopover();
}
document.querySelector('.workspace-sidebar-scroll').addEventListener('scroll', closeConversationMenu);
window.addEventListener('resize', closeConversationMenu);
function toggleConversationMenu(button, conversation, sessionId) {
  if (conversationMenu.matches(':popover-open')) {
    const sameChat = conversationMenuTarget.button === button;
    conversationMenu.hidePopover();
    if (sameChat) return;
  }
  conversationMenuTarget?.button.setAttribute('aria-expanded', 'false');
  conversationMenuTarget = { button, conversation, sessionId };
  conversationMenu.showPopover({ source: button });
  const anchor = button.getBoundingClientRect();
  const popup = conversationMenu.getBoundingClientRect();
  const fitsBeside = anchor.right + popup.width + 12 <= window.innerWidth;
  const left = fitsBeside ? anchor.right + 4 : Math.min(anchor.right - popup.width, window.innerWidth - popup.width - 8);
  const top = fitsBeside ? Math.min(anchor.top, window.innerHeight - popup.height - 8)
    : anchor.bottom + popup.height + 8 <= window.innerHeight ? anchor.bottom + 4 : anchor.top - popup.height - 4;
  conversationMenu.style.left = `${Math.max(8, left)}px`;
  conversationMenu.style.top = `${Math.max(8, top)}px`;
  button.setAttribute('aria-expanded', 'true');
  conversationMenu.querySelector('button').focus({ preventScroll: true });
}
conversationMenu.addEventListener('toggle', () => {
  if (conversationMenu.matches(':popover-open')) return;
  conversationMenuTarget?.button.setAttribute('aria-expanded', 'false');
  conversationMenuTarget = undefined;
});
for (const option of conversationMenu.querySelectorAll('button')) {
  option.addEventListener('click', () => {
    const { button, conversation, sessionId } = conversationMenuTarget;
    conversationMenu.hidePopover();
    button.focus();
    openConversationAction(option.dataset.conversationAction, conversation, sessionId);
  });
}
const conversationDialog = $('conversation-action-dialog');
const conversationTitle = $('conversation-new-title');
const conversationSubmit = $('conversation-action-submit');
let conversationAction;
function openConversationAction(action, conversation, sessionId) {
  const deleting = action === 'delete';
  conversationAction = { deleting, conversation, sessionId };
  show('conversation-action-title', deleting ? 'Delete chat?' : 'Rename chat');
  $('conversation-rename-fields').hidden = deleting;
  conversationTitle.disabled = deleting;
  conversationTitle.required = !deleting;
  conversationTitle.value = conversation.title;
  $('conversation-delete-message').hidden = !deleting;
  show('conversation-delete-message', `“${conversation.title}” will be removed from your chat history.`);
  show('conversation-action-submit', deleting ? 'Delete chat' : 'Save name');
  conversationSubmit.classList.toggle('button-danger', deleting);
  conversationSubmit.classList.toggle('button-primary', !deleting);
  $('conversation-action-error').hidden = true;
  conversationDialog.showModal();
  if (deleting) $('conversation-action-cancel').focus();
  else conversationTitle.select();
}
$('conversation-action-cancel').addEventListener('click', () => conversationDialog.close());
conversationDialog.addEventListener('cancel', event => {
  if (conversationSubmit.disabled) event.preventDefault();
});
$('conversation-action-form').addEventListener('submit', async event => {
  event.preventDefault();
  const { deleting, conversation, sessionId } = conversationAction;
  const id = conversation.conversation_id;
  const errorMessage = $('conversation-action-error');
  const title = conversationTitle.value.trim();
  if (!deleting && !title) {
    show('conversation-action-error', 'Enter a name for this chat.');
    errorMessage.hidden = false;
    conversationTitle.focus();
    return;
  }
  conversationSubmit.disabled = true;
  busy('conversation-action-cancel', true);
  errorMessage.hidden = true;
  try {
    const options = deleting ? { method: 'DELETE' } : {
      method: 'PUT', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ title }),
    };
    await request(conversationPath(sessionId, id), options);
    conversationDialog.close();
    if (activeSession !== sessionId) return;
    const deletedActiveChat = deleting && conversationId === id;
    if (deletedActiveChat) resetConversation();
    await loadConversations();
    if (deletedActiveChat) $('question').focus();
    else if (deleting) $('conversation-history').querySelector('summary').focus();
    else $('conversation-list').querySelector(`[data-conversation-id="${id}"]`)?.focus();
  } catch (error) {
    show('conversation-action-error', error.message);
    errorMessage.hidden = false;
  } finally {
    conversationSubmit.disabled = false;
    busy('conversation-action-cancel', false);
  }
});
$('knowledge-base-create').addEventListener('click', async () => {
  const name = $('knowledge-base-name').value.trim();
  if (!name) {
    show('knowledge-base-status', 'Enter a name for the knowledge base.');
    return;
  }
  const useDataset = datasetSelected;
  const files = Array.from(chatFiles.files);
  if (!useDataset && !files.length) {
    show('knowledge-base-status', 'Select files or load the dataset first.');
    return;
  }
  processing('knowledge-base-create', true, 'Creating and indexing knowledge base');
  busy('knowledge-base-name', true);
  busy('dataset-clear', true);
  setSourceButtons(true);
  show('knowledge-base-status', 'Creating knowledge base…');
  try {
    let started;
    if (useDataset) {
      const query = new URLSearchParams({ name });
      started = await request(`/api/dataset/knowledge-bases?${query}`, { method: 'POST' });
    } else {
      const body = new FormData();
      body.append('name', name);
      files.forEach(file => body.append('files', file));
      started = await request('/api/sessions/from-uploads', { method: 'POST', body });
    }
    show('knowledge-base-status', 'Indexing selected files…');
    const { result } = await waitForJob(started.job_id);
    clearDatasetSelection();
    chatFiles.value = '';
    $('knowledge-base-name').value = '';
    const session = await request(`/api/sessions/${result.session_id}`);
    await loadKnowledgeBases(session.session_id);
    showRestoredSession(session);
    const skipped = result.skipped_files?.length;
    show('knowledge-base-status', `${name} is ready. ${result.added_documents} indexed${skipped ? `, ${skipped} skipped` : ''}.`);
  } catch (error) {
    show('knowledge-base-status', `Could not create knowledge base: ${error.message}`);
  } finally {
    processing('knowledge-base-create', false);
    busy('knowledge-base-name', false);
    busy('dataset-clear', false);
    setSourceButtons(false);
  }
});
$('knowledge-base-name').addEventListener('keydown', event => {
  if (event.key === 'Enter') {
    event.preventDefault();
    $('knowledge-base-create').click();
  }
});
$('knowledge-base-select').addEventListener('change', async event => {
  const sessionId = event.target.value;
  if (!sessionId) {
    activeSession = null;
    try { sessionStorage.removeItem(sessionKey); } catch {}
    $('knowledge-base-delete').disabled = true;
    renderDocumentLibrary();
    show('session-status', 'General chat selected. Upload or select a knowledge base to ask about documents.');
    await restoreGeneralChat();
    return;
  }
  show('knowledge-base-status', 'Opening knowledge base…');
  try {
    const session = await request(`/api/sessions/${sessionId}`);
    activateSession(session.session_id, session.history, session.documents);
    show('knowledge-base-status', '');
    show('session-status', `${session.name} is ready.`);
  } catch (error) {
    show('knowledge-base-status', `Could not open knowledge base: ${error.message}`);
    await loadKnowledgeBases();
  }
});
$('knowledge-base-delete').addEventListener('click', async () => {
  if (!activeSession) return;
  const selected = knowledgeBases.find(session => session.session_id === activeSession);
  const name = selected?.name || 'this knowledge base';
  if (!window.confirm(`Permanently delete "${name}" and all its documents and chat history?`)) return;
  busy('knowledge-base-delete', true);
  try {
    await request(`/api/sessions/${activeSession}`, { method: 'DELETE' });
    activeSession = null;
    try { sessionStorage.removeItem(sessionKey); } catch {}
    await loadKnowledgeBases();
    renderDocumentLibrary();
    await restoreGeneralChat();
    show('session-status', `${name} was deleted.`);
  } catch (error) {
    show('knowledge-base-status', `Could not delete knowledge base: ${error.message}`);
  } finally {
    $('knowledge-base-delete').disabled = !activeSession;
  }
});
async function restoreGeneralChat() {
  renderConversation([]);
  loadConversations();
  const savedId = savedConversationId();
  startConversation(savedId);
  if (savedId) {
    const { history } = await request(`/api/chat/history/${savedId}`);
    renderConversation(history);
  }
  chatStatus('');
}
async function restoreSession() {
  processing('ask-btn', true, 'Checking for saved documents');
  setSourceButtons(true);
  chatStatus('Checking for saved documents…');
  try {
    const account = await request('/api/auth/session');
    accountEnabled = account.enabled;
    if (accountEnabled) {
      if (!account.account_id) {
        window.location.replace('/login');
        return;
      }
      sessionKey = `edis.activeSession.${account.account_id}`;
    }
    workspaceAccount.load();
    await loadKnowledgeBases();
    let sessionId;
    try { sessionId = sessionStorage.getItem(sessionKey); } catch {}
    if (sessionId && knowledgeBases.some(session => session.session_id === sessionId)) {
      const session = await request(`/api/sessions/${sessionId}`);
      showRestoredSession(session);
      return;
    }
    if (sessionId) {
      try { sessionStorage.removeItem(sessionKey); } catch {}
    }
    activeSession = null;
    $('knowledge-base-select').value = '';
    $('knowledge-base-delete').disabled = true;
    renderDocumentLibrary();
    await restoreGeneralChat();
  } catch (error) {
    chatStatus(`Could not restore your session: ${error.message}`, true);
  } finally {
    if (!conversationId) startConversation(savedConversationId());
    processing('ask-btn', false);
    setSourceButtons(false);
  }
}
window.addEventListener('pageshow', event => {
  if (event.persisted && accountEnabled) window.location.reload();
});
function chatMessage(role) {
  const isUser = role === 'user';
  const bubble = resultNode('article', `chat-message chat-message-${isUser ? 'user' : 'assistant'}`);
  bubble.append(resultNode('strong', 'chat-author', isUser ? 'You' : 'EDIS'));
  return bubble;
}
function fillChatMessage(bubble, text, sources = []) {
  bubble.querySelector('.typing-indicator')?.remove();
  bubble.querySelectorAll('.chat-message-text, .sources').forEach(node => node.remove());
  bubble.append(resultNode('p', 'chat-message-text', text));
  if (!sources.length) return;
  const sessionId = activeSession;
  const citations = resultNode('div', 'sources');
  for (const source of sources) {
    const card = resultNode('details', 'source');
    card.append(
      resultNode('summary', null, `${source.document} · Page ${source.page}`),
      resultNode('p', null, source.excerpt)
    );
    const preview = resultNode('button', 'button button-small button-secondary', 'Preview source page');
    preview.type = 'button';
    preview.addEventListener('click', () => previewSource(source, sessionId));
    card.append(preview);
    citations.append(card);
  }
  bubble.append(citations);
}
function scrollChatToBottom() {
  const transcript = $('chat-history');
  transcript.scrollTop = transcript.scrollHeight;
}
function renderConversation(history) {
  const transcript = $('chat-history');
  const intro = $('chat-intro');
  transcript.replaceChildren(intro);
  for (const turn of history) {
    const bubble = chatMessage(turn.role);
    fillChatMessage(bubble, turn.content, turn.sources);
    transcript.append(bubble);
  }
  intro.hidden = history.length > 0;
  scrollChatToBottom();
}
function highlightSourceText(text, excerpt) {
  const container = $('source-preview-text');
  container.replaceChildren();
  const needle = excerpt?.trim();
  const index = needle ? text.toLocaleLowerCase().indexOf(needle.toLocaleLowerCase()) : -1;
  if (index < 0) {
    container.textContent = text || 'No extracted text is available for this page.';
    return;
  }
  container.append(document.createTextNode(text.slice(0, index)));
  const mark = document.createElement('mark');
  mark.textContent = text.slice(index, index + needle.length);
  container.append(mark, document.createTextNode(text.slice(index + needle.length)));
}
let sourcePreviewRequest;
async function previewSource(source, sessionId) {
  sourcePreviewRequest?.abort();
  sourcePreviewRequest = new AbortController();
  const { signal } = sourcePreviewRequest;
  const dialog = $('source-preview-dialog');
  show('source-preview-title', `${source.document} · Page ${source.page}`);
  show('source-preview-status', 'Loading source page…');
  $('source-preview-text').replaceChildren();
  if (!dialog.open) dialog.showModal();
  try {
    if (!sessionId) throw new Error('This citation has no knowledge base.');
    let digest = source.sha256;
    if (!digest) {
      const session = await request(`/api/sessions/${sessionId}`, { signal });
      const matches = session.documents.filter(document => document.name === source.document);
      if (matches.length !== 1) throw new Error('This citation could not be matched to a single document.');
      digest = matches[0].sha256;
    }
    const page = await request(`/api/sessions/${sessionId}/documents/${digest}/pages/${source.page}`, { signal });
    if (signal.aborted) return;
    show('source-preview-status', `Extracted text · Page ${page.page}`);
    highlightSourceText(page.text, source.excerpt);
  } catch (error) {
    if (signal.aborted) return;
    const fallback = source.excerpt ? ' Showing the saved citation excerpt.' : '';
    show('source-preview-status', `Could not preview the full page: ${error.message}${fallback}`);
    show('source-preview-text', source.excerpt || '');
  }
}
$('source-preview-close').addEventListener('click', () => $('source-preview-dialog').close());
$('source-preview-dialog').addEventListener('close', () => {
  if (!$('source-preview-dialog').open) sourcePreviewRequest?.abort();
});
$('new-chat-btn').addEventListener('click', () => {
  if ($('new-chat-btn').disabled) return;
  resetConversation();
  loadConversations();
  $('question').focus();
});
function resetConversation() {
  startConversation();
  renderConversation([]);
  chatStatus('');
  $('question').value = '';
}
async function askQuestion() {
  if ($('ask-btn').disabled) return;
  const input = $('question');
  const question = input.value.trim();
  if (question.length < 2 || question.length > 2000) {
    return chatStatus('Enter a question between 2 and 2,000 characters.', true);
  }
  processing('ask-btn', true);
  setSourceButtons(true);
  chatStatus('Preparing your reply…');
  input.value = '';
  input.focus();
  $('chat-intro').hidden = true;
  const userMessage = chatMessage('user');
  fillChatMessage(userMessage, question);
  const reply = chatMessage('assistant');
  const typing = resultNode('div', 'typing-indicator');
  typing.setAttribute('aria-hidden', 'true');
  typing.append(document.createElement('i'), document.createElement('i'), document.createElement('i'));
  reply.append(typing);
  const transcript = $('chat-history');
  transcript.append(userMessage, reply);
  scrollChatToBottom();
  try {
    const url = activeSession
      ? `/api/sessions/${activeSession}/chat/stream`
      : '/api/chat/stream';
    let complete = false;
    await streamRequest(url, { question, top_k: 4, conversation_id: conversationId }, event => {
      if (event.type === 'delta') {
        reply.querySelector('.typing-indicator')?.remove();
        let text = reply.querySelector('.chat-message-text');
        if (!text) {
          text = resultNode('p', 'chat-message-text', '');
          reply.append(text);
        }
        text.textContent += event.text;
        scrollChatToBottom();
      } else if (event.type === 'reset') {
        reply.querySelector('.chat-message-text')?.remove();
        reply.querySelector('.sources')?.remove();
        if (!reply.querySelector('.typing-indicator')) reply.append(typing);
      } else if (event.type === 'done') {
        fillChatMessage(reply, event.response.answer, event.response.sources);
        complete = true;
        loadConversations();
        scrollChatToBottom();
      }
    });
    if (!complete) throw new Error('The chat stream closed before the reply was complete.');
    const atBottom = transcript.scrollHeight - transcript.scrollTop - transcript.clientHeight < 24;
    if (atBottom) transcript.scrollTop += reply.getBoundingClientRect().top - transcript.getBoundingClientRect().top;
    chatStatus('');
  } catch (e) {
    reply.remove();
    chatStatus(`Could not answer: ${e.message}`, true);
    if (!input.value) {
      input.value = question;
      userMessage.remove();
      $('chat-intro').hidden = Boolean(transcript.querySelector('.chat-message'));
    } else {
      userMessage.append(resultNode('p', 'chat-status', 'Reply failed. Send this message again to retry.'));
    }
  } finally {
    processing('ask-btn', false);
    setSourceButtons(false);
  }
}
$('chat-form').addEventListener('submit', event => {
  event.preventDefault();
  askQuestion();
});
restoreSession();
$('question').addEventListener('keydown', event => {
  if (event.key === 'Enter' && !event.shiftKey && !event.isComposing) {
    event.preventDefault();
    askQuestion();
  }
});

function resultNode(tag, className, text) {
  const element = document.createElement(tag);
  if (className) element.className = className;
  if (text !== undefined) element.textContent = text;
  return element;
}

function resultMeta(entries) {
  const list = resultNode('dl', 'result-meta');
  for (const [label, value] of entries) {
    const item = resultNode('div');
    item.append(resultNode('dt', null, label), resultNode('dd', null, String(value)));
    list.append(item);
  }
  return list;
}

function resultList(title, items, ordered = false, collapsible = false) {
  const section = resultNode(collapsible ? 'details' : 'section', 'result-section');
  section.append(resultNode(collapsible ? 'summary' : 'h4', null, title));
  const list = resultNode(ordered ? 'ol' : 'ul', 'result-list');
  if (items.length) {
    for (const item of items) list.append(resultNode('li', null, item));
    section.append(list);
  } else {
    section.append(resultNode('p', 'result-text', 'None reported.'));
  }
  return section;
}

function addResultReview(output, reviewId, run) {
  const panel = resultNode('section', 'result-section review-panel');
  const label = resultNode('label', null, 'Review note');
  const note = resultNode('textarea');
  note.rows = 2;
  note.maxLength = 2000;
  note.placeholder = 'Describe how the result should change';
  label.append(note);

  const approve = resultNode('button', 'button button-small button-primary', 'Approve');
  const requestChanges = resultNode('button', 'button button-small button-secondary', 'Request changes');
  approve.type = requestChanges.type = 'button';
  const actions = resultNode('div', 'review-actions');
  actions.append(approve, requestChanges);
  const status = resultNode('p', 'review-status', 'Pending review');
  status.setAttribute('role', 'status');

  async function save(decision) {
    const text = note.value.trim();
    if (decision === 'changes_requested' && !text) {
      status.dataset.error = 'true';
      status.textContent = 'Describe the changes you want.';
      note.focus();
      return;
    }

    approve.disabled = requestChanges.disabled = note.disabled = true;
    processing(run.buttonId, true, 'Saving review');
    status.dataset.error = 'false';
    status.textContent = 'Saving review…';
    let changesSaved = false;
    try {
      const review = await request(`/api/reviews/${reviewId}`, {
        method: 'PUT',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ status: decision, note: text }),
      });
      note.value = review.note;
      if (review.status === 'changes_requested') {
        changesSaved = true;
        status.textContent = 'Changes saved. Generating revised result…';
        processing(run.buttonId, true, 'Generating revised result');
        await generateDocumentResult(run, reviewId);
      } else {
        status.textContent = 'Approved';
      }
    } catch (error) {
      status.dataset.error = 'true';
      status.textContent = changesSaved
        ? `Changes saved. Could not generate the revised result: ${error.message} Click Request changes to retry.`
        : `Could not save review: ${error.message}`;
    } finally {
      processing(run.buttonId, false);
      approve.disabled = requestChanges.disabled = note.disabled = false;
    }
  }

  approve.addEventListener('click', () => save('approved'));
  requestChanges.addEventListener('click', () => save('changes_requested'));
  panel.append(resultNode('h4', null, 'Review result'), label, actions, status);
  output.append(panel);
}

async function generateDocumentResult(run, revisionOf = null) {
  const body = new FormData();
  for (const [field, file] of run.files) body.append(field, file);
  body.append('custom_instructions', run.instructions);
  body.append('background', 'true');
  if (revisionOf) body.append('revision_of', revisionOf);
  const { data, headers } = await request(run.url, { method: 'POST', body }, { includeHeaders: true });
  const done = data.job_id ? await waitForJob(data.job_id) : { result: data, review_id: headers.get('X-Review-ID') };
  run.render(done.result);
  addReportDownloadButtons($(run.outputId), done.review_id);
  addResultReview($(run.outputId), done.review_id, run);
}

function renderAnalysis(result, filename, output = $('analyze-result')) {
  const title = resultNode('h3', 'result-title', result.title || filename);
  const summary = resultNode('section');
  summary.append(
    resultNode('h4', null, 'Summary'),
    resultNode('p', 'result-text', result.summary || 'No summary returned.')
  );
  const topics = resultNode('section');
  topics.append(resultNode('h4', null, 'Key topics'));
  if (result.keywords.length) {
    const tags = resultNode('ul', 'result-tags');
    for (const keyword of result.keywords) tags.append(resultNode('li', null, keyword));
    topics.append(tags);
  } else {
    topics.append(resultNode('p', 'result-text', 'No topics returned.'));
  }
  const coverage = /\.pdf$/i.test(filename) ? ['PDF pages', result.page_count] : ['Format', 'Unpaginated'];
  output.replaceChildren(
    title, resultMeta([['Language', result.language || 'Unknown'], coverage]), summary, topics
  );
}

function renderComparison(result, referenceName, actualName, output = $('compare-result')) {
  const files = resultNode('div', 'compare-files');
  files.append(
    resultNode('span', null, `Reference: ${referenceName}`),
    resultNode('span', null, `Second document: ${actualName}`)
  );
  if (result.comparison_kind === 'sections' && result.overview) {
    const { overview, differences, similarities } = result.overview;
    output.replaceChildren(
      resultNode('h3', 'result-title', 'Document comparison'),
      files,
      resultMeta([['Reference sections', result.reference_sections.length], ['Second document sections', result.actual_sections.length]]),
      resultNode('p', 'result-text', overview),
      resultList('Key differences', differences),
      resultList('Common ground', similarities),
      resultList('Reference section summaries', result.reference_sections, true, true),
      resultList('Second document section summaries', result.actual_sections, true, true)
    );
    return;
  }

  const byPage = result.comparison_kind === 'pages';
  const changed = result.changes.filter(item => item.changed);
  const title = changed.length ? 'Differences found' : 'No text differences found';
  const children = [resultNode('h3', 'result-title', title), files];
  if (byPage) children.push(resultMeta([
    ['Reference pages', result.reference_pages],
    ['Second document pages', result.actual_pages],
    ['Pages with differences', changed.length],
  ]));
  for (const item of changed) {
    const section = resultNode('section', 'result-section');
    let heading = 'Key differences';
    if (byPage) {
      const { reference_page: reference, actual_page: actual } = item;
      heading = `Page ${item.page}`;
      if (reference != null && actual != null && reference !== actual) {
        heading = `Reference page ${reference} → second document page ${actual}`;
      } else if (reference == null && actual != null) {
        heading = `Second document page ${actual} added`;
      } else if (reference != null && actual == null) {
        heading = `Reference page ${reference} removed`;
      }
    }
    section.append(
      resultNode('h4', null, heading),
      resultNode('p', 'result-text', item.summary)
    );
    children.push(section);
  }
  output.replaceChildren(...children);
}

const instructionEditors = ['analysis', 'compare'].map(workflow => {
  const id = `${workflow}-instructions`;
  const editor = { workflow, id, input: $(id), edited: false };
  editor.input.addEventListener('input', () => { editor.edited = true; });
  $(`${id}-save`).addEventListener('click', async () => {
    editor.edited = true;
    const instructions = editor.input.value.trim();
    const button = $(`${id}-save`);
    button.disabled = true;
    instructionStatus(editor, 'Saving default…');
    try {
      await request(`/api/instructions/${workflow}`, {
        method: 'PUT',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ instructions }),
      });
      editor.edited = editor.input.value.trim() !== instructions;
      instructionStatus(editor, instructions ? 'Default saved.' : 'Default cleared.');
    } catch (error) {
      instructionStatus(editor, `Could not save default: ${error.message}`, true);
    } finally {
      button.disabled = false;
    }
  });
  return editor;
});

function instructionStatus(editor, message, error = false) {
  $(`${editor.id}-status`).dataset.error = String(error);
  show(`${editor.id}-status`, message);
}

async function loadInstructionDefaults() {
  try {
    const defaults = await request('/api/instructions');
    for (const editor of instructionEditors) {
      const saved = defaults[editor.workflow];
      if (!editor.edited && saved) {
        editor.input.value = saved;
        $(`${editor.id}-panel`).open = true;
      }
    }
  } catch (error) {
    for (const editor of instructionEditors) {
      if (!editor.edited) instructionStatus(editor, `Could not load your saved default: ${error.message}`, true);
    }
  }
}

const instructionDefaultsReady = loadInstructionDefaults();

$('analyze-btn').addEventListener('click', async () => {
  const file = $('analyze-file').files[0]; if (!file) return show('analyze-result', 'Choose a document.');
  processing('analyze-btn', true);
  show('analyze-result', 'Generating your summary. Large files can take several minutes.');
  try {
    await instructionDefaultsReady;
    await generateDocumentResult({
      url: '/api/analyze', outputId: 'analyze-result', buttonId: 'analyze-btn',
      files: [['file', file]], instructions: $('analysis-instructions').value.trim(),
      render: data => renderAnalysis(data, file.name),
    });
  }
  catch(e) { show('analyze-result', `Error: ${e.message}`); }
  finally { processing('analyze-btn', false); }
});
$('compare-btn').addEventListener('click', async () => {
  const a = $('reference-file').files[0], b = $('updated-file').files[0];
  if (!a || !b) return show('compare-result', 'Choose both documents.');
  processing('compare-btn', true);
  show('compare-result', 'Comparing documents. Large files can take several minutes.');
  try {
    await instructionDefaultsReady;
    await generateDocumentResult({
      url: '/api/compare', outputId: 'compare-result', buttonId: 'compare-btn',
      files: [['reference', a], ['actual', b]], instructions: $('compare-instructions').value.trim(),
      render: data => renderComparison(data, a.name, b.name),
    });
  }
  catch(e) { show('compare-result', `Error: ${e.message}`); }
  finally { processing('compare-btn', false); }
});

const reportsPageSize = 20;
const reportStatusLabels = {
  pending: 'Pending review', approved: 'Approved', changes_requested: 'Changes requested',
};
const reportWorkflowLabels = { analysis: 'Analysis & Summary', compare: 'Compare' };
let reportOffset = 0;
let nextReportOffset = null;
let reportListRequest = 0;
let reportDetailRequest = 0;
let reportFilters = new URLSearchParams();

function reportListEntry(report) {
  const item = resultNode('li');
  const button = resultNode('button', 'button button-secondary report-list-entry');
  button.type = 'button';
  const details = [reportWorkflowLabels[report.workflow], reportStatusLabels[report.status], new Date(report.created_at).toLocaleString()];
  if (report.revises_review_id) details.push('Revision');
  button.append(resultNode('strong', null, report.filenames.join(' / ')), resultNode('span', null, details.join(' · ')));
  button.addEventListener('click', () => openSavedReport(report.review_id));
  item.append(button);
  return item;
}

function addReportDownloadButtons(container, reviewId) {
  const actions = resultNode('div', 'report-downloads');
  for (const [format, label] of [['pdf', 'Download PDF'], ['docx', 'Download Word']]) {
    const button = resultNode('button', 'button button-small button-secondary', label);
    button.type = 'button';
    button.addEventListener('click', async () => {
      button.disabled = true;
      try {
        const response = await fetch(`/api/reports/${reviewId}/download?format=${format}`, {
          headers: headers(),
        });
        if (response.status === 401 && accountEnabled) window.location.replace('/login');
        if (!response.ok) {
          let data = {};
          try { data = await response.json(); } catch {}
          throw new Error(data.detail || `HTTP ${response.status}`);
        }
        const blob = await response.blob();
        const disposition = response.headers.get('Content-Disposition') || '';
        const encodedName = disposition.match(/filename\*=UTF-8''([^;]+)/i)?.[1];
        const filename = encodedName ? decodeURIComponent(encodedName) : `report.${format}`;
        const url = URL.createObjectURL(blob);
        const link = resultNode('a');
        link.href = url;
        link.download = filename;
        document.body.append(link);
        link.click();
        link.remove();
        window.setTimeout(() => URL.revokeObjectURL(url), 1000);
      } catch (error) {
        status.textContent = `Could not download report: ${error.message}`;
        status.dataset.error = 'true';
      } finally {
        button.disabled = false;
      }
    });
    actions.append(button);
  }
  const status = resultNode('p', 'report-download-status');
  status.setAttribute('role', 'status');
  actions.append(status);
  container.append(actions);
}

function searchReports() {
  const query = $('report-query').value.trim();
  const workflow = $('report-workflow').value;
  reportFilters = new URLSearchParams();
  if (query) reportFilters.set('q', query);
  if (workflow) reportFilters.set('workflow', workflow);
  return loadReports();
}

async function loadReports(offset = 0) {
  const pending = ++reportListRequest;
  const params = new URLSearchParams(reportFilters);
  params.set('offset', offset);
  params.set('limit', reportsPageSize);
  show('report-list-status', 'Loading reports…');
  $('report-list').replaceChildren();
  $('report-pagination').hidden = true;
  try {
    const { reports, next_offset: next } = await request(`/api/reports?${params}`);
    if (pending !== reportListRequest) return;
    reportOffset = offset;
    nextReportOffset = next;
    $('report-list').replaceChildren(...reports.map(reportListEntry));
    const emptyMessage = reportFilters.size ? 'No saved reports match.' : 'No saved reports yet.';
    show('report-list-status', reports.length ? '' : emptyMessage);
    $('report-previous').disabled = offset === 0;
    $('report-next').disabled = next === null;
    $('report-pagination').hidden = offset === 0 && next === null;
  } catch (error) {
    if (pending === reportListRequest) show('report-list-status', `Could not load reports: ${error.message}`);
  }
}

async function openSavedReport(reviewId) {
  const pending = ++reportDetailRequest;
  const output = $('saved-report');
  show('saved-report', 'Opening report…');
  try {
    const report = await request(`/api/reports/${reviewId}`);
    if (pending !== reportDetailRequest) return;
    const [first, second] = report.filenames;
    if (report.workflow === 'analysis') renderAnalysis(report.result, first, output);
    else renderComparison(report.result, first, second, output);

    addReportDownloadButtons(output, report.review_id);
    const metadata = [
      ['Generated', new Date(report.created_at).toLocaleString()],
      ['Review status', reportStatusLabels[report.status]],
    ];
    if (report.workflow === 'analysis') metadata.unshift(['Document', first]);
    if (report.reviewed_at) metadata.push(['Reviewed', new Date(report.reviewed_at).toLocaleString()]);
    output.prepend(resultMeta(metadata));
    if (report.note) {
      const note = resultNode('section', 'result-section');
      note.append(resultNode('h4', null, 'Review note'), resultNode('p', 'result-text', report.note));
      output.append(note);
    }
    if (report.revises_review_id) {
      const previous = resultNode('button', 'button button-small button-secondary', 'Open previous version');
      previous.type = 'button';
      previous.addEventListener('click', () => openSavedReport(report.revises_review_id));
      output.append(previous);
    }
  } catch (error) {
    if (pending === reportDetailRequest) show('saved-report', `Could not open report: ${error.message}`);
  }
}

$('report-search').addEventListener('submit', event => {
  event.preventDefault();
  searchReports();
});
$('report-previous').addEventListener('click', () => loadReports(Math.max(0, reportOffset - reportsPageSize)));
$('report-next').addEventListener('click', () => {
  if (nextReportOffset !== null) loadReports(nextReportOffset);
});
workspaceTabs.find(tab => tab.dataset.tab === 'reports')?.addEventListener('click', searchReports);
if (initialTab === 'reports') searchReports();
