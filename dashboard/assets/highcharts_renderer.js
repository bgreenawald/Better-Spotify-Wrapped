// Minimal Highcharts loader and renderer for Dash

window.dash_clientside = window.dash_clientside || {};
window.dash_clientside.highcharts = (function () {
  // Highcharts and its modules are normal Dash assets: Dash serves every .js
  // file in assets/ as a <script> tag, in alphabetical order (highcharts.js,
  // this file, sunburst.js, venn.js), all before the first clientside callback
  // runs. So by the time anything here is called, window.Highcharts is
  // normally defined and nothing needs loading.
  //
  // This file used to inject the same scripts again on first use, which
  // defined Highcharts twice (Highcharts error #16). The injection below is
  // now only a fallback for a page where the tags are missing (for example
  // assets_ignore excluding them), and it loads only what is absent.
  var HC_URL = '/assets/highcharts.js';
  var MODULES = [
    // sunburst.js bundles the treemap series it extends; there is no
    // separate treemap.js.
    { url: '/assets/sunburst.js', seriesType: 'sunburst' },
    { url: '/assets/venn.js', seriesType: 'venn' }
  ];
  var LOAD_TIMEOUT_MS = 10000;
  var loading = false;
  var queue = [];
  var chartRegistry = {};

  function loadScript(src, cb) {
    var done = false;
    function finish(err) {
      if (done) return;
      done = true;
      window.clearTimeout(timer);
      cb(err);
    }
    var s = document.createElement('script');
    s.src = src;
    s.async = false;
    s.onload = function () { finish(null); };
    s.onerror = function () { finish(new Error('Failed to load ' + src)); };
    var timer = window.setTimeout(function () {
      finish(new Error('Timed out loading ' + src));
    }, LOAD_TIMEOUT_MS);
    document.head.appendChild(s);
  }

  function highchartsReady() {
    return !!(window.Highcharts && typeof window.Highcharts.chart === 'function');
  }

  // Run or drop everything waiting on the fallback load. Either way the queue
  // is emptied: a failed load used to leave its callbacks queued forever.
  function drainQueue(err) {
    var waiting = queue.slice();
    queue.length = 0;
    loading = false;
    if (err) {
      console.error(
        'Highcharts could not be loaded; ' + waiting.length + ' chart(s) not rendered.', err
      );
      return;
    }
    waiting.forEach(function (f) {
      try { f(); } catch (e) { console.error('Error in Highcharts callback:', e); }
    });
  }

  function ensureHighchartsLoaded(cb) {
    if (highchartsReady()) { cb(); return; }
    queue.push(cb);
    if (loading) return;
    loading = true;
    loadScript(HC_URL, function (err) {
      if (err || !highchartsReady()) {
        drainQueue(err || new Error('highcharts.js loaded but did not define Highcharts'));
        return;
      }
      var missing = MODULES.filter(function (m) {
        return !(window.Highcharts.seriesTypes && window.Highcharts.seriesTypes[m.seriesType]);
      });
      function loadNext(i) {
        if (i >= missing.length) { drainQueue(null); return; }
        loadScript(missing[i].url, function (moduleErr) {
          // A missing module only breaks the chart type it provides.
          if (moduleErr) console.warn(moduleErr.message);
          loadNext(i + 1);
        });
      }
      loadNext(0);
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
    try {
      window.Highcharts.setOptions(opts);
    } catch (e) {
      console.warn('Could not apply chart theme:', e);
    }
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
  //
  // The name comes from, in order: `accessibility.description` in the options
  // (a callback that knows what it drew can say so), then the heading of the
  // card the chart sits in. `title.text` is not the name: every chart sends
  // `title: {text: null}` except the empty state, whose title is its message
  // ("No plays match..."), so that is appended as the description.
  function chartLabel(el, options) {
    var described = options.accessibility && options.accessibility.description;
    if (described) return String(described);
    var card = el.closest ? el.closest('.card') : null;
    var heading = card ? card.querySelector('.card-title') : null;
    return heading ? (heading.textContent || '').trim() : '';
  }

  function describeForScreenReaders(el, options) {
    try {
      var series = Array.isArray(options.series) ? options.series : [];
      var kind = (options.chart && options.chart.type)
        || (series[0] && series[0].type) || 'chart';
      var parts = [];
      var label = chartLabel(el, options);
      if (label) parts.push(label);
      var message = options.title && options.title.text;
      if (message) parts.push(String(message));
      if (series.length) {
        var points = series.reduce(function (n, s) {
          return n + (s && Array.isArray(s.data) ? s.data.length : 0);
        }, 0);
        parts.push(
          kind + ' chart, ' + series.length + ' series, ' + points + ' data points'
        );
      }
      el.setAttribute('role', 'img');
      el.setAttribute('aria-label', parts.join('. ') + '.');
    } catch (e) {
      console.warn('Could not label chart for screen readers:', e);
    }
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

  // UI that belongs to one set of chart options and is stale once they
  // change. Top Albums lists the clicked album's tracks under the chart; after
  // a filter change that album may be gone or have different counts, so the
  // panel is closed. A re-render with the same options (theme switch, tab
  // switch) leaves it open.
  var lastOptionsJson = {};

  function resetDependentUi(targetId, options) {
    if (targetId.indexOf('top-albums-container') !== 0) return;
    var signature = options ? JSON.stringify(options) : '';
    if (lastOptionsJson[targetId] === signature) return;
    lastOptionsJson[targetId] = signature;
    window.__SELECTED_ALBUM = null;
    var details = document.getElementById('album-track-details');
    if (details) details.style.display = 'none';
  }

  // Draw `options` into a container, replacing whatever chart was there.
  // `prepare`, if given, adjusts the cloned options before the theme is merged.
  function renderChart(containerId, options, prepare) {
    if (!containerId) return;
    var rootId = containerId + '-root';
    var el = document.getElementById(rootId) || document.getElementById(containerId);
    if (!el) return;
    var targetId = el.id;
    // Destroy first, whatever comes next: with no options there is nothing to
    // show, and leaving the previous chart up made stale data look current.
    destroyChart(targetId);
    resetDependentUi(targetId, options);
    if (!options) {
      el.removeAttribute('aria-label');
      return;
    }
    if (!window.Highcharts) return;
    try {
      // `options` is Dash's own copy of the store's data. Resolving chart
      // functions and merging the theme both write to the object, so work on
      // a clone. It arrived as JSON, so a JSON round trip copies all of it.
      options = JSON.parse(JSON.stringify(options));
      // Swap {"__chartFn": name} markers for the registered functions.
      options = resolveChartFunctions(options);
      if (prepare) prepare(options);
      // Theme wins over whatever the server baked in.
      if (currentThemeOptions && Highcharts.merge) {
        options = Highcharts.merge(options, currentThemeOptions);
      }
      applyLineDashStyles(options);
      addResponsiveRules(options);
      describeForScreenReaders(el, options);
      chartRegistry[targetId] = Highcharts.chart(targetId, options);
    } catch (e) {
      console.error('Error rendering chart "' + targetId + '":', e);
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
    // No fallback container: drawing into a guessed one put the chart in the
    // wrong card.
    if (!containerId) return noUpd();
    ensureHighchartsLoaded(function () {
      applyTheme(themeData);
      renderChart(containerId, options);
    });
    return noUpd();
  }

  // The Venn diagram goes through the same path as every other chart (theme
  // merge, responsive rules, screen-reader label, error logging); it only adds
  // its chart type and the click that selects a region.
  function prepareVenn(options) {
    options.chart = options.chart || {};
    options.chart.type = 'venn';
    options.plotOptions = options.plotOptions || {};
    options.plotOptions.series = options.plotOptions.series || {};
    options.plotOptions.series.point = options.plotOptions.series.point || {};
    options.plotOptions.series.point.events = options.plotOptions.series.point.events || {};
    options.plotOptions.series.point.events.click = function () {
      // set_props writes the store directly; no polling interval is involved.
      var key = (this && this.name_key) ? this.name_key
              : (this && this.name ? this.name : null);
      try {
        window.dash_clientside.set_props('social-selected-region', { data: key });
      } catch (e) {
        console.error('Could not select Venn region:', e);
      }
    };
  }

  function render_venn(/* themeData, options, ...rest, containerId */) {
    var args = Array.prototype.slice.call(arguments);
    var themeData = args[0];
    var options = args[1];
    var containerId = args[args.length - 1];
    if (!containerId) return noUpd();
    ensureHighchartsLoaded(function () {
      applyTheme(themeData);
      renderChart(containerId, options, prepareVenn);
    });
    return noUpd();
  }

  return {
    render_single: render_single,
    render_venn: render_venn
  };
})();

// --- Chart functions --------------------------------------------------------
// Highcharts options travel from the server as JSON, which cannot carry
// functions. The server therefore names one: {"__chartFn": "albumTrackDetails"}
// in place of a tooltip formatter or click handler, and the renderer swaps the
// marker for the function registered under that name below.
//
// This replaces a blanket "revive" pass that ran `new Function` on every
// string in the options that looked like a function. Chart options contain
// track, album and artist names, so a name beginning with "(function" was
// executed as code. Nothing from the options is evaluated now: data can at
// most name a function that already exists here.
var CHART_FN_KEY = '__chartFn';

function escapeHtml(value) {
  return String(value == null ? '' : value)
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;')
    .replace(/'/g, '&#39;');
}

// Tooltip formatters below work both as `tooltip.formatter` (Highcharts calls
// it with `this.point`) and as `tooltip.pointFormatter` (`this` is the point).
function tooltipPoint(context) {
  return (context && context.point) || context || {};
}

function pointCustom(point) {
  return point.custom || (point.options && point.options.custom) || {};
}

// A number for display: `digits` fixed decimals, or as-is when `digits` is
// undefined. Anything that is not a finite number becomes `fallback`.
function formatNumber(value, digits, fallback) {
  var n = typeof value === 'number' ? value : parseFloat(value);
  if (!isFinite(n)) return fallback === undefined ? '' : fallback;
  return digits === undefined ? String(n) : n.toFixed(digits);
}

// "Label: value" lines joined with <br/>. Values are escaped here, so callers
// pass raw strings; a line whose value is empty is left out.
function tooltipLines(lines) {
  return lines
    .filter(function (line) { return line[1] !== '' && line[1] != null; })
    .map(function (line) { return line[0] + ': ' + escapeHtml(line[1]); })
    .join('<br/>');
}

var CHART_FUNCTIONS = {
  // Top Albums: clicking a bar lists that album's tracks under the chart.
  albumTrackDetails: function () {
    var custom = this.custom || {};
    var albumName = custom.album;
    var trackDetails = custom.track_details || [];

    var detailsDiv = document.getElementById('album-track-details');
    var titleDiv = document.getElementById('album-track-details-title');
    var tableDiv = document.getElementById('album-track-details-table');
    if (!detailsDiv || !titleDiv || !tableDiv) return;

    // Toggle if clicking the same album
    if (window.__SELECTED_ALBUM === albumName && detailsDiv.style.display !== 'none') {
      detailsDiv.style.display = 'none';
      window.__SELECTED_ALBUM = null;
      return;
    }

    window.__SELECTED_ALBUM = albumName;
    titleDiv.textContent = albumName + ' - ' + custom.artist;

    // Built with DOM nodes and textContent, never innerHTML: track names are
    // data and must not be parsed as markup.
    function cell(tag, text, align) {
      var el = document.createElement(tag);
      el.textContent = text;
      el.style.textAlign = align;
      el.style.padding = '8px';
      return el;
    }
    var table = document.createElement('table');
    table.style.width = '100%';
    table.style.borderCollapse = 'collapse';
    table.style.marginTop = '10px';
    var headRow = table.createTHead().insertRow();
    headRow.style.borderBottom = '2px solid #1DB954';
    headRow.appendChild(cell('th', 'Track', 'left'));
    headRow.appendChild(cell('th', 'Play Count', 'right'));
    var body = table.createTBody();
    trackDetails.forEach(function (track, idx) {
      var row = body.insertRow();
      row.style.backgroundColor = idx % 2 === 0 ? 'rgba(29, 185, 84, 0.05)' : 'transparent';
      row.appendChild(cell('td', track.track_name, 'left'));
      row.appendChild(cell('td', track.play_count, 'right'));
    });

    tableDiv.replaceChildren(table);
    detailsDiv.style.display = 'block';
  },

  // Genre sunburst tooltip.
  genreSunburstTooltip: function () {
    var custom = this.point.custom || {};
    var artists = custom.top_artists
      ? '<br/>Top Artists: ' + escapeHtml(custom.top_artists)
      : '';
    return escapeHtml(this.point.name) + '<br/>Tagged plays: ' + this.point.value + artists;
  },

  // Top Tracks bar. Point: {y, custom: {track, artist}}.
  topTrackTooltip: function () {
    var point = tooltipPoint(this);
    var custom = pointCustom(point);
    return tooltipLines([
      ['Track', custom.track],
      ['Artist', custom.artist],
      ['Plays', formatNumber(point.y, undefined, 0)]
    ]);
  },

  // Top Artists bar. Point: {y, custom: {artist, unique}}.
  topArtistTooltip: function () {
    var point = tooltipPoint(this);
    var custom = pointCustom(point);
    return tooltipLines([
      ['Artist', custom.artist],
      ['Unique Tracks', formatNumber(custom.unique)],
      ['Plays', formatNumber(point.y, undefined, 0)]
    ]);
  },

  // Top Albums bar. Point: {y, custom: {album, artist, mqpc}}.
  topAlbumTooltip: function () {
    var point = tooltipPoint(this);
    var custom = pointCustom(point);
    return tooltipLines([
      ['Album', custom.album],
      ['Artist', custom.artist],
      ['Album Score', formatNumber(point.y, 1, '0.0')],
      ['MQPC', formatNumber(custom.mqpc, 1)]
    ]);
  },

  // Social Venn region. Point: {name, value, sets}.
  vennTooltip: function () {
    var point = tooltipPoint(this);
    var options = point.options || {};
    var name = point.name || options.name;
    if (!name) {
      var sets = point.sets || options.sets;
      name = Array.isArray(sets) ? sets.join(' ∩ ') : '';
    }
    var value = formatNumber(point.value !== undefined ? point.value : options.value);
    return '<b>' + escapeHtml(name) + '</b>' + (value === '' ? '' : ': ' + value);
  },

  // "Most-played song per day" tooltip.
  dailyTopSongTooltip: function () {
    var custom = this.point.custom || {};
    return '<b>' + Highcharts.dateFormat('%Y-%m-%d', this.x) + '</b>'
      + '<br/>Top song plays: ' + this.y
      + '<br/>Top song(s): ' + escapeHtml(custom.top_songs || 'No plays')
      + '<br/>All plays that day: ' + (custom.total || 0);
  }
};

// Replace every {"__chartFn": name} marker in an options object, in place.
// An unknown name is dropped (and logged) rather than passed to Highcharts.
function resolveChartFunctions(obj) {
  if (!obj || typeof obj !== 'object') return obj;

  function resolve(value) {
    if (!value || typeof value !== 'object') return value;
    if (!Array.isArray(value) && typeof value[CHART_FN_KEY] === 'string') {
      var name = value[CHART_FN_KEY];
      if (Object.prototype.hasOwnProperty.call(CHART_FUNCTIONS, name)) {
        return CHART_FUNCTIONS[name];
      }
      console.error('Unknown chart function: ' + name);
      return undefined;
    }
    return resolveChartFunctions(value);
  }

  if (Array.isArray(obj)) {
    for (var i = 0; i < obj.length; i++) {
      obj[i] = resolve(obj[i]);
    }
    return obj;
  }
  for (var k in obj) {
    if (!Object.prototype.hasOwnProperty.call(obj, k)) continue;
    obj[k] = resolve(obj[k]);
  }
  return obj;
}

// Lets the pure functions above be exercised under node; ignored by browsers.
if (typeof module === 'object' && module.exports) {
  module.exports = {
    CHART_FUNCTIONS: CHART_FUNCTIONS,
    escapeHtml: escapeHtml,
    resolveChartFunctions: resolveChartFunctions
  };
}
