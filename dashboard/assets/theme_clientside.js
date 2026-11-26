// Light/dark theme, entirely in the browser.
//
// The theme used to be applied by two server callbacks, so a dark-mode user
// saw the light page until the first round trip finished, and every toggle
// cost a request. Now:
//
//   1. On script load (before Dash renders anything) the stored preference is
//      read from localStorage and applied to <body>, so the first paint is
//      already in the right theme.
//   2. `dash_clientside.theme.sync` is the one callback that keeps the toggle,
//      the `theme-store`, <body>, `#app-container` and the Mantine provider in
//      step. No server callback takes `theme-store` as an input.

window.dash_clientside = window.dash_clientside || {};

(function () {
  var STORE_KEY = 'theme-store';  // dcc.Store(id="theme-store", storage_type="local")
  var MANTINE_KEY = 'mantine-color-scheme-value';  // Mantine's own localStorage key
  var DARK_CLASS = 'dark-theme';

  function storedDark() {
    try {
      var data = JSON.parse(window.localStorage.getItem(STORE_KEY));
      return !!(data && data.dark === true);
    } catch (e) {
      return false;  // no storage, or nothing stored yet
    }
  }

  // The class goes on <body>, not only on #app-container: Mantine renders
  // popovers (the date picker) in a portal outside the app container, and the
  // page background is the body's.
  function applyToDocument(isDark) {
    if (document.body) document.body.classList.toggle(DARK_CLASS, isDark);
    try {
      // Mantine reads this on mount, so its components start in the right
      // scheme too instead of flashing light.
      window.localStorage.setItem(MANTINE_KEY, isDark ? 'dark' : 'light');
    } catch (e) { /* storage unavailable: the callback still sets the scheme */ }
  }

  applyToDocument(storedDark());

  // Inputs: theme-store.data, theme-toggle.checked.
  // Outputs: theme-toggle.checked, app-container.className, theme-store.data,
  //          mantine-provider.forceColorScheme.
  function sync(storeData, toggleChecked) {
    var noUpdate = window.dash_clientside.no_update;
    var triggered = (window.dash_clientside.callback_context || {}).triggered || [];
    var byToggle = triggered.some(function (t) {
      return t.prop_id === 'theme-toggle.checked';
    });
    var byStore = triggered.some(function (t) {
      return t.prop_id === 'theme-store.data';
    });
    // The toggle decides only when the user just clicked it. On load (nothing
    // or everything triggered) the stored preference decides.
    var storeDark = !!(storeData && storeData.dark === true);
    var isDark = (byToggle && !byStore) ? !!toggleChecked : storeDark;

    applyToDocument(isDark);
    return [
      toggleChecked === isDark ? noUpdate : isDark,
      isDark ? DARK_CLASS : '',
      // Rewriting an unchanged store would redraw every chart for nothing.
      (storeData && storeData.dark === isDark) ? noUpdate : { dark: isDark },
      isDark ? 'dark' : 'light'
    ];
  }

  // The filter-panel button says what it will do and whether the panel is open.
  // Input: collapse.is_open. Outputs: collapse-button aria-expanded, aria-label.
  function describeCollapseButton(isOpen) {
    return [
      isOpen ? 'true' : 'false',
      isOpen ? 'Hide global filters' : 'Show global filters'
    ];
  }

  window.dash_clientside.theme = { sync: sync };
  window.dash_clientside.shell = { describe_collapse_button: describeCollapseButton };
})();
