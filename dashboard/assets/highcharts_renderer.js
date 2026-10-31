// Minimal Highcharts loader and renderer for Dash

window.dash_clientside = window.dash_clientside || {};
window.dash_clientside.highcharts = (function () {
  // Use local files from assets folder to avoid CDN blocking issues
  // Dash serves files from the assets folder at the root path
  var HC_URL = '/assets/highcharts.js';
  var MODULE_URLS = [
    '/assets/sunburst.js',
    '/assets/treemap.js',
    '/assets/venn.js'
    // Note: accessibility module is optional
  ];
  var loading = false;
  var loaded = false;
  var queue = [];
  var chartRegistry = {};

  function loadScript(src, cb) {
    var s = document.createElement('script');
    s.src = src;
    s.async = true;
    // No need for crossOrigin for local files
    s.onload = function() { cb(null); };
    s.onerror = function(err) {
      console.warn('Failed to load Highcharts script (may be optional):', src);
      cb(err);
    };
    document.head.appendChild(s);
  }

  function ensureHighchartsLoaded(cb) {
    if (window.Highcharts && loaded) { cb(); return; }
    queue.push(cb);
    if (loading) return;
    loading = true;
    loadScript(HC_URL, function (err) {
      if (err) {
        console.error('Failed to load Highcharts core library. Charts will not render.');
        loading = false;
        return;
      }
      // Wait for Highcharts to be fully initialized before loading modules
      // Modules need Highcharts to be available in the global scope
      function waitForHighcharts(callback, attempts) {
        attempts = attempts || 0;
        if (window.Highcharts && typeof window.Highcharts.chart === 'function') {
          callback();
        } else if (attempts < 50) {
          // Wait up to 1 second (50 * 20ms) for Highcharts to initialize
          setTimeout(function() { waitForHighcharts(callback, attempts + 1); }, 20);
        } else {
          console.error('Highcharts library loaded but not fully initialized after timeout.');
          loading = false;
        }
      }
      waitForHighcharts(function() {
        function loadNext(i) {
          if (i >= MODULE_URLS.length) {
            loaded = true;
            loading = false;
            var q = queue.slice(); queue.length = 0;
            q.forEach(function (f) { try { f(); } catch (e) { console.error('Error in Highcharts callback:', e); } });
            return;
          }
          // Load modules - failures are non-fatal as some modules are optional
          loadScript(MODULE_URLS[i], function(moduleErr) {
            // Continue loading other modules even if one fails
            loadNext(i+1);
          });
        }
        loadNext(0);
      });
    });
  }

  var currentThemeOptions = null;

  function applyTheme(themeData) {
    if (!window.Highcharts) return;
    var isDark = !!(themeData && themeData.dark === true);
    var text = isDark ? '#e0e0e0' : '#000000';
    var grid = isDark ? '#333333' : '#eeeeee';
    var bg = isDark ? '#1e1e1e' : 'white';
    var tooltipBg = isDark ? '#2a2a2a' : 'rgba(255,255,255,0.95)';
    var tooltipBorder = isDark ? '#444444' : '#cccccc';
    var opts = {
      chart: {
        backgroundColor: bg,
        plotBackgroundColor: bg,
        style: { fontFamily: 'Segoe UI, sans-serif' }
      },
      // Categorical, not a green ramp. The previous seven colours were all
      // near-identical greens (#1DB954 #1ed760 #21e065 #5eb859 #7dd069 #9be082
      // #b5e8a3), which made a 5-15 line trend chart or a sunburst's sibling
      // slices unreadable, and was not colourblind-safe. Spotify green stays
      // first so single-series charts look unchanged; the rest is Okabe-Ito,
      // which is distinguishable under all common colour vision deficiencies.
      colors: [
        '#1DB954', '#E69F00', '#56B4E9', '#CC79A7',
        '#0072B2', '#D55E00', '#009E73', '#7D5BA6'
      ],
      title: { style: { color: text } },
      subtitle: { style: { color: text } },
      legend: {
        itemStyle: { color: text },
        itemHoverStyle: { color: text },
        itemHiddenStyle: { color: isDark ? '#9a9a9a' : '#666666' }
      },
      xAxis: {
        gridLineColor: grid,
        lineColor: grid,
        tickColor: grid,
        labels: { style: { color: text } },
        title: { style: { color: text } }
      },
      yAxis: {
        gridLineColor: grid,
        lineColor: grid,
        tickColor: grid,
        labels: { style: { color: text } },
        title: { style: { color: text } }
      },
      tooltip: {
        backgroundColor: tooltipBg,
        borderColor: tooltipBorder,
        style: { color: text }
      },
      plotOptions: {
        series: {
          dataLabels: {
            style: { color: text, textOutline: 'none' }
          }
        }
      },
      credits: { enabled: false }
    };
    // Remembered so renderChart can merge it OVER the server's options.
    // Highcharts gives an explicit per-chart option precedence over a global
    // one, so a colour baked into the server payload would otherwise survive a
    // theme switch and leave a white chart in dark mode.
    currentThemeOptions = opts;
    try { window.Highcharts.setOptions(opts); } catch (e) {}
  }

  // Dash patterns cycled across line series, so the chart does not rely on
  // colour alone to tell series apart (WCAG 1.4.1, and it helps on a
  // projector or in print).
  var DASH_STYLES = ['Solid', 'ShortDash', 'Dot', 'DashDot', 'LongDash', 'ShortDot'];

  function applyLineDashStyles(options) {
    if (!options || !Array.isArray(options.series) || options.series.length < 3) return;
    var chartType = (options.chart && options.chart.type) || 'line';
    if (chartType !== 'line' && chartType !== 'spline' && chartType !== 'area') return;
    options.series.forEach(function (s, i) {
      if (s && typeof s === 'object' && !s.dashStyle) {
        s.dashStyle = DASH_STYLES[i % DASH_STYLES.length];
      }
    });
  }

  // The Highcharts accessibility module is not vendored, so give the
  // container an accessible name at least. Without this a chart is an
  // unlabelled <div> to a screen reader.
  function describeForScreenReaders(targetId, options) {
    try {
      var el = document.getElementById(targetId);
      if (!el) return;
      var title = (options.title && options.title.text) || '';
      var count = Array.isArray(options.series) ? options.series.length : 0;
      var kind = (options.chart && options.chart.type) || 'chart';
      el.setAttribute('role', 'img');
      el.setAttribute(
        'aria-label',
        (title ? title + '. ' : '') + kind + ' with ' + count + ' data series.'
      );
    } catch (e) {}
  }

  function destroyChart(containerId) {
    var prev = chartRegistry[containerId];
    if (prev && typeof prev.destroy === 'function') {
      try { prev.destroy(); } catch (e) {}
    }
    delete chartRegistry[containerId];
  }

  // Narrow screens. The server sizes bar-chart label margins (up to 210px)
  // and chart heights for a desktop card, which on a phone leaves almost no
  // plot area. Below 600px wide, let Highcharts size the label margin itself,
  // shrink the labels and cap the height.
  function addResponsiveRules(options) {
    if (!options || options.responsive) return options;
    var height = (options.chart && options.chart.height) || 400;
    options.responsive = {
      rules: [{
        condition: { maxWidth: 600 },
        chartOptions: {
          chart: { marginLeft: null, height: Math.min(height, 320) },
          xAxis: { labels: { style: { fontSize: '9px' } } },
          legend: { itemStyle: { fontSize: '10px' } }
        }
      }]
    };
    return options;
  }

  function renderChart(containerId, options) {
    if (!window.Highcharts || !options || !containerId) return;
    var rootId = containerId + '-root';
    var el = document.getElementById(rootId) || document.getElementById(containerId);
    if (!el) return;
    var targetId = el.id;
    destroyChart(targetId);
    try {
      // Enable function revival for tooltip formatters and other callbacks
      // This is safe because the options come from the server, not user input
      var wasEnabled = window.BSW_ENABLE_EVAL;
      window.BSW_ENABLE_EVAL = true;
      // Revive any function-like strings in options (e.g., tooltip.formatter)
      options = reviveFunctions(options);
      window.BSW_ENABLE_EVAL = wasEnabled;
      // Theme wins over whatever the server baked in.
      if (currentThemeOptions && Highcharts.merge) {
        options = Highcharts.merge(options, currentThemeOptions);
      }
      applyLineDashStyles(options);
      addResponsiveRules(options);
      describeForScreenReaders(targetId, options);
      chartRegistry[targetId] = Highcharts.chart(targetId, options);
    } catch (e) {
      console.error('Error rendering chart:', e);
    }
  }

  // Dash clientside callback target: returns a dummy to satisfy Output,
  // performs rendering as a side effect.
  function noUpd() { return window.dash_clientside && window.dash_clientside.no_update; }

  function render_single(/* themeData, options, ...rest, containerId */) {
    var args = Array.prototype.slice.call(arguments);
    var themeData = args[0];
    var options = args[1];
    var containerId = args[args.length - 1];
    ensureHighchartsLoaded(function () {
      applyTheme(themeData);
      renderChart(containerId || 'top-tracks-container', options);
    });
    return noUpd();
  }

  function render_venn(/* themeData, options, ...rest, containerId */) {
    var args = Array.prototype.slice.call(arguments);
    var themeData = args[0];
    var options = args[1];
    var containerId = args[args.length - 1];
    ensureHighchartsLoaded(function () {
      applyTheme(themeData);
      if (!options) return;
      var rootId = containerId + '-root';
      var el = document.getElementById(rootId) || document.getElementById(containerId);
      if (!el) return;
      destroyChart(el.id);
      try {
        options = JSON.parse(JSON.stringify(options));
        // Enable function revival for tooltip formatters
        var wasEnabled = window.BSW_ENABLE_EVAL;
        window.BSW_ENABLE_EVAL = true;
        // Ensure any function-like strings are revived before rendering
        options = reviveFunctions(options);
        window.BSW_ENABLE_EVAL = wasEnabled;
        options.chart = options.chart || {}; options.chart.type = 'venn';
        options.plotOptions = options.plotOptions || {};
        options.plotOptions.series = options.plotOptions.series || {};
        options.plotOptions.series.point = options.plotOptions.series.point || {};
        options.plotOptions.series.point.events = options.plotOptions.series.point.events || {};
        options.plotOptions.series.point.events.click = function () {
          // set_props writes the store directly. This used to stash the value
          // on window and let a dcc.Interval poll for it every 600ms, forever,
          // including while the user was on another tab.
          try {
            var key = (this && this.name_key) ? this.name_key
                    : (this && this.name ? this.name : null);
            if (window.dash_clientside && window.dash_clientside.set_props) {
              window.dash_clientside.set_props('social-selected-region', { data: key });
            } else {
              window.__SOCIAL_SELECTED_REGION = key;  // pre-2.17 fallback
            }
          } catch (ex) {}
        };
        chartRegistry[el.id] = Highcharts.chart(el.id, options);
      } catch (e) {}
    });
    return noUpd();
  }

  return {
    render_single: render_single,
    render_venn: render_venn
  };
})();

// --- Utility: revive function-like strings in an options object -------------
// Converts values like "function(){...}" or "() => {...}" into actual functions.
// SECURITY NOTE: Function revival using eval/Function is disabled by default due to XSS risks.
// Set window.BSW_ENABLE_EVAL = true to explicitly opt-in to function revival.
// LONG-TERM RECOMMENDATION: Replace stringified functions with IDs mapped to a safe
// client-side registry to avoid XSS vulnerabilities entirely.
function reviveFunctions(obj) {
  if (!obj || typeof obj !== 'object') return obj;

  function revive(value) {
    if (typeof value === 'string') {
      var s = value.trim();
      var looksLikeFn = s.indexOf('function') === 0 || s.indexOf('() =>') === 0 || s.indexOf('(function') === 0;
      if (looksLikeFn) {
        // Skip revival if opt-in flag is not set to prevent XSS
        if (!window.BSW_ENABLE_EVAL) {
          return value;
        }
        try {
          /* eslint no-new-func: 0 */
          // Use Function constructor instead of eval to avoid global scope pollution
          // Wrap in return statement to allow function expression parsing
          // Example: new Function('return ' + s)()
          return new Function('return (' + s + ')')();
        } catch (e) {
          return value;
        }
      }
    } else if (value && typeof value === 'object') {
      return reviveFunctions(value);
    }
    return value;
  }

  if (Array.isArray(obj)) {
    for (var i = 0; i < obj.length; i++) {
      obj[i] = revive(obj[i]);
    }
    return obj;
  }

  var out = obj;
  for (var k in out) {
    if (!Object.prototype.hasOwnProperty.call(out, k)) continue;
    out[k] = revive(out[k]);
  }
  return out;
}
