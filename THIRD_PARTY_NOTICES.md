# Third-party notices

The MIT license in `LICENSE` covers this project's own source code. It does
**not** cover the third-party files listed here, which are redistributed
unmodified and remain under their own terms.

## Highcharts (proprietary, not open source)

| File | Component | Version |
|---|---|---|
| `dashboard/assets/highcharts.js` | Highcharts JS core | 11.2.0 (2023-10-30) |
| `dashboard/assets/sunburst.js` | Highcharts sunburst module (bundles the treemap module it builds on) | 11.2.0 |
| `dashboard/assets/venn.js` | Highcharts venn module | 11.2.0 |

Copyright (c) Highsoft AS / Torstein Honsi. License: <https://www.highcharts.com/license>

Highcharts is commercial software owned by Highsoft AS. It is not MIT
licensed and nothing in this repository grants you a Highcharts license.
Highsoft permits some non-commercial use (personal projects, education,
non-profits) under its own non-commercial terms; any commercial use requires a
license purchased from Highsoft. Check the current terms at
<https://shop.highcharts.com/> before using, deploying or redistributing the
dashboard, and replace or remove these files if those terms do not fit your
use.

The project's own JavaScript in the same directory
(`highcharts_renderer.js`, `theme_clientside.js`) and `styles.css` are MIT.
