function mountWorkspaceAccount(request, onInstructionsSaved) {
  const byId = id => document.getElementById(id);
  const setText = (id, value) => { byId(id).textContent = value; };
  const account = byId('workspace-account');
  const toggle = byId('workspace-account-toggle');
  const menu = byId('workspace-account-menu');
  const dialog = byId('workspace-settings');
  const passwordForm = byId('settings-password-form');
  const themeForm = byId('settings-theme-form');
  const systemTheme = window.matchMedia('(prefers-color-scheme: light)');
  const workflows = ['analysis', 'compare'];
  const providers = { groq: 'Groq', openai: 'OpenAI', google: 'Google Gemini' };
  let theme = 'dark';
  let instructionsRequest = 0;

  function applyTheme() {
    document.documentElement.dataset.workspaceTheme = theme === 'system' ? (systemTheme.matches ? 'light' : 'dark') : theme;
  }
  systemTheme.addEventListener('change', applyTheme);

  async function load() {
    try {
      const data = await request('/api/auth/account');
      const { profile, limits } = data;
      const plan = data.plan ?? 'No subscription configured';
      const label = data.account_label;
      const initials = label.trim().split(/[\s_-]+/u).filter(Boolean).slice(0, 2).map(word => Array.from(word)[0]).join('');
      setText('workspace-account-avatar', initials.toLocaleUpperCase() || 'ED');
      setText('workspace-account-username', label);
      setText('workspace-account-plan', plan);
      toggle.setAttribute('aria-label', `Account menu for ${label}`);
      setText('settings-username-label', profile ? 'Username' : 'Account');
      setText('settings-username', label);
      setText('settings-name', profile?.name ?? 'Not provided');
      setText('settings-email', profile?.email ?? 'Not provided');
      setText('settings-plan', plan);
      setText('settings-chat-provider', providers[data.providers.chat] ?? 'Unavailable');
      setText('settings-workflow-provider', providers[data.providers.analysis_and_compare] ?? 'Unavailable');
      setText('settings-minute-limit', limits.requests_per_minute);
      setText('settings-day-limit', limits.requests_per_day);
      setText('settings-job-limit', limits.background_jobs);
      for (const id of ['workspace-account-session-actions', 'settings-password-form', 'settings-theme-form']) byId(id).hidden = !profile;
      for (const id of ['settings-password-unavailable', 'settings-theme-unavailable']) byId(id).hidden = Boolean(profile);
      theme = profile?.theme ?? 'dark';
      byId('settings-theme').value = theme;
      applyTheme();
      toggle.disabled = false;
    } catch {
      setText('workspace-account-username', 'Account unavailable');
    }
  }

  function closeMenu(restoreFocus = false) {
    if (menu.hidden) return;
    menu.hidden = true;
    toggle.setAttribute('aria-expanded', 'false');
    if (restoreFocus) toggle.focus();
  }

  toggle.addEventListener('click', () => {
    if (!menu.hidden) return closeMenu();
    menu.hidden = false;
    toggle.setAttribute('aria-expanded', 'true');
    menu.querySelector('button').focus();
  });
  document.addEventListener('pointerdown', event => {
    if (!account.contains(event.target)) closeMenu(menu.contains(document.activeElement));
  });
  document.addEventListener('keydown', event => {
    if (event.key === 'Escape' && !menu.hidden) {
      event.preventDefault();
      closeMenu(true);
    }
  });

  function showSection(section) {
    for (const panel of dialog.querySelectorAll('[data-settings-panel]')) panel.hidden = panel.dataset.settingsPanel !== section;
    for (const button of dialog.querySelectorAll('.workspace-settings-nav button')) {
      if (button.dataset.settingsSection === section) button.setAttribute('aria-current', 'true');
      else button.removeAttribute('aria-current');
    }
    if (section !== 'password') passwordForm.reset();
    dialog.querySelector('[data-settings-panel]:not([hidden]) h3').focus();
    if (section === 'instructions') loadInstructions();
  }
  for (const button of menu.querySelectorAll('[data-account-section]')) {
    button.addEventListener('click', () => {
      closeMenu(true);
      dialog.showModal();
      showSection(button.dataset.accountSection);
    });
  }
  for (const button of dialog.querySelectorAll('[data-settings-section]')) {
    button.addEventListener('click', () => showSection(button.dataset.settingsSection));
  }
  byId('workspace-settings-close').addEventListener('click', () => dialog.close());
  dialog.addEventListener('close', () => {
    passwordForm.reset();
    setText('settings-password-status', '');
    toggle.focus();
  });

  function putJson(url, body) {
    return request(url, { method: 'PUT', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) });
  }
  function onSave(form, statusId, save) {
    form.addEventListener('submit', async event => {
      event.preventDefault();
      const button = form.querySelector('button[type="submit"]');
      button.disabled = true;
      setText(statusId, 'Saving…');
      try { setText(statusId, await save()); }
      catch (error) { setText(statusId, error.message); }
      finally { button.disabled = false; }
    });
  }
  onSave(themeForm, 'settings-theme-status', async () => {
    const nextTheme = byId('settings-theme').value;
    await putJson('/api/auth/account/theme', { theme: nextTheme });
    theme = nextTheme;
    applyTheme();
    return 'Theme saved.';
  });
  onSave(passwordForm, 'settings-password-status', async () => {
    await request('/api/auth/account/password', { method: 'PUT', body: new URLSearchParams(new FormData(passwordForm)) });
    passwordForm.reset();
    return 'Password updated.';
  });

  function instructionsEditor(workflow) {
    const id = `settings-instructions-${workflow}`;
    return { id, input: byId(id), form: byId(`${id}-form`), status: `${id}-status` };
  }
  async function loadInstructions() {
    const pending = ++instructionsRequest;
    for (const workflow of workflows) {
      const { form, input, status } = instructionsEditor(workflow);
      form.querySelector('button').disabled = true;
      input.disabled = true;
      setText(status, 'Loading saved default…');
    }
    try {
      const defaults = await request('/api/instructions');
      if (pending !== instructionsRequest) return;
      for (const workflow of workflows) {
        const { form, input, status } = instructionsEditor(workflow);
        input.value = defaults[workflow] ?? '';
        input.disabled = false;
        form.querySelector('button').disabled = false;
        setText(status, '');
      }
    } catch (error) {
      if (pending !== instructionsRequest) return;
      for (const workflow of workflows) setText(instructionsEditor(workflow).status, error.message);
    }
  }
  for (const workflow of workflows) {
    const { form, input, status } = instructionsEditor(workflow);
    onSave(form, status, async () => {
      const instructions = input.value.trim();
      await putJson(`/api/instructions/${workflow}`, { instructions });
      onInstructionsSaved(workflow, instructions);
      return instructions ? 'Default saved.' : 'Default cleared.';
    });
  }

  const signOut = byId('sign-out');
  signOut.addEventListener('click', async () => {
    const errorMessage = byId('sign-out-error');
    signOut.disabled = true;
    errorMessage.hidden = true;
    try {
      await request('/api/auth/logout', { method: 'POST' });
      window.location.replace('/login');
    } catch (error) {
      errorMessage.textContent = `Could not sign out: ${error.message}`;
      errorMessage.hidden = false;
      signOut.disabled = false;
    }
  });

  return { load, closeMenu };
}
