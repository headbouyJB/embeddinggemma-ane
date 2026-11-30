# Third-party text in `data/corpus.json`

`data/corpus.json` holds the 256 benchmark chunks and 10 queries used by this repo. The chunks are word windows (URLs removed) cut by `data/make_corpus.py` from the Markdown files below, read in this order: qmd's README and CHANGELOG, then the npm package READMEs in name order. The text is included only as benchmark input; each excerpt stays under its source's licence, and copyright stays with its authors.

The list comes from locating every chunk in the source tree. Versions are those installed in that tree when this list was made. `make_corpus.py` cannot regenerate `corpus.json` exactly, because the fork's README was edited after the corpus was cut (4 chunks differ from the current tree; checking out 2b9af1b restores the source text), so a version here may differ from the one the text was cut from.

| source | version | licence | copyright | file |
|---|---|---|---|---|
| qmd (`@tobilu/qmd`), README as modified in the headbouyJB/qmd fork at commit 2b9af1b (adds remote-rerank docs) | 2.9.0 | MIT | Copyright (c) 2024-2026 Tobi Lutke; fork additions by the repo author | `README.md`, `CHANGELOG.md` |
| `ansi-escapes` | 6.2.1 | MIT | Copyright (c) Sindre Sorhus <sindresorhus@gmail.com> (https://sindresorhus.com) | `node_modules/ansi-escapes/README.md` |
| `ansi-regex` | 6.6.0 | MIT | Copyright (c) Sindre Sorhus <sindresorhus@gmail.com> (https://sindresorhus.com) | `node_modules/ansi-regex/README.md` |
| `ansi-styles` | 6.2.3 | MIT | Copyright (c) Sindre Sorhus <sindresorhus@gmail.com> (https://sindresorhus.com) | `node_modules/ansi-styles/README.md` |
| `assertion-error` | 2.0.1 | MIT | Copyright (c) 2013 Jake Luer jake@qualiancy.com (http://qualiancy.com) | `node_modules/assertion-error/README.md` |
| `async-retry` | 1.3.3 | MIT | Copyright (c) 2021 Vercel, Inc. | `node_modules/async-retry/README.md` |
| `better-sqlite3` | 13.2.0 | MIT | Copyright (c) 2017 Joshua Wise | `node_modules/better-sqlite3/README.md` |
| `braces` | 3.0.3 | MIT | Copyright (c) 2014-present, Jon Schlinkert. | `node_modules/braces/README.md` |
| `bun-types` | 1.4.4 | MIT | no licence file in the package; package.json licence MIT; © Oven (the Bun project) | `node_modules/bun-types/README.md` |
| `bytes` | 3.1.2 | MIT | Copyright (c) 2012-2014 TJ Holowaychuk <tj@vision-media.ca> | `node_modules/bytes/README.md` |
| `cac` | 6.7.14 | MIT | Copyright (c) EGOIST <0x142857@gmail.com> (https://github.com/egoist) | `node_modules/cac/README.md` |
| `chai` | 5.3.3 | MIT | Copyright (c) 2017 Chai.js Assertion Library | `node_modules/chai/README.md` |
| `chalk` | 5.6.2 | MIT | Copyright (c) Sindre Sorhus <sindresorhus@gmail.com> (https://sindresorhus.com) | `node_modules/chalk/README.md` |
| `check-error` | 2.1.3 | MIT | Copyright (c) 2013 Jake Luer <jake@alogicalparadox.com> (http://alogicalparadox.com) | `node_modules/check-error/README.md` |
| `chmodrp` | 1.0.2 | MIT | Copyright (c) Leon Si <contact@leonzalion.com> (https://leonzalion.com) | `node_modules/chmodrp/README.md` |
| `chownr` | 3.0.0 | BlueOak-1.0.0 | Isaac Z. Schlueter (package author; BlueOak licence text has no copyright line) | `node_modules/chownr/README.md` |
| `ci-info` | 4.5.0 | MIT | Copyright (c) 2016 Thomas Watson Steen | `node_modules/ci-info/README.md` |
| `cli-cursor` | 5.0.0 | MIT | Copyright (c) Sindre Sorhus <sindresorhus@gmail.com> (https://sindresorhus.com) | `node_modules/cli-cursor/README.md` |
| `cli-spinners` | 2.9.2 | MIT | Copyright (c) Sindre Sorhus <sindresorhus@gmail.com> (https://sindresorhus.com) | `node_modules/cli-spinners/README.md` |
| `cliui` | 8.0.1 | ISC | Copyright (c) 2015, Contributors | `node_modules/cliui/README.md` |
| `cmake-js` | 8.0.0 | MIT | Copyright (c) 2015 Gábor Mező aka unbornchikken | `node_modules/cmake-js/README.md` |
| `color-convert` | 2.0.1 | MIT | Copyright (c) 2011-2016 Heather Arthur <fayearthur@gmail.com> | `node_modules/color-convert/README.md` |
| `color-name` | 1.1.4 | MIT | Copyright (c) 2015 Dmitry Ivanov | `node_modules/color-name/README.md` |
| `commander` | 10.0.1 | MIT | Copyright (c) 2011 TJ Holowaychuk <tj@vision-media.ca> | `node_modules/commander/README.md` |
| `cross-spawn` | 7.1.2 | MIT | Copyright (c) 2018 Made With MOXY Lda <hello@moxy.studio> | `node_modules/cross-spawn/README.md` |
| `debug` | 4.4.3 | MIT | Copyright (c) 2014-2017 TJ Holowaychuk <tj@vision-media.ca> | `node_modules/debug/README.md` |
| `deep-eql` | 5.0.2 | MIT | Copyright (c) 2013 Jake Luer <jake@alogicalparadox.com> (http://alogicalparadox.com) | `node_modules/deep-eql/README.md` |
| `deep-extend` | 0.6.0 | MIT | Copyright (c) 2013-2018, Viacheslav Lotsmanov | `node_modules/deep-extend/README.md` |
| `emoji-regex` | 8.0.0 | MIT | Copyright Mathias Bynens <https://mathiasbynens.be/> | `node_modules/emoji-regex/README.md` |
| `env-var` | 7.5.0 | MIT | Copyright (c) 2016, 2024 Evan Shortiss | `node_modules/env-var/README.md` |
| `es-module-lexer` | 1.7.0 | MIT | Copyright (C) 2018-2022 Guy Bedford | `node_modules/es-module-lexer/README.md` |
| `esbuild` | 0.28.2 | MIT | Copyright (c) 2020 Evan Wallace | `node_modules/esbuild/README.md` |
| `escalade` | 3.2.0 | MIT | Copyright (c) Luke Edwards <luke.edwards05@gmail.com> (lukeed.com) | `node_modules/escalade/README.md` |
| `estree-walker` | 3.0.3 | MIT | Copyright (c) 2015-20 [these people](https://github.com/Rich-Harris/estree-walker/graphs/contributors) | `node_modules/estree-walker/README.md` |
| `eventemitter3` | 5.0.4 | MIT | Copyright (c) 2014 Arnout Kazemier | `node_modules/eventemitter3/README.md` |
| `expect-type` | 1.4.0 | Apache-2.0 | Copyright 2024 Misha Kaletsky | `node_modules/expect-type/README.md` |
| `fast-glob` | 3.3.3 | MIT | Copyright (c) Denis Malinochkin | `node_modules/fast-glob/README.md` |
| `fastq` | 1.20.3 | ISC | Copyright (c) 2015-2020, Matteo Collina <matteo.collina@gmail.com> | `node_modules/fastq/README.md` |
| `fdir` | 6.5.0 | MIT | Copyright 2023 Abdullah Atta | `node_modules/fdir/README.md` |
| `filename-reserved-regex` | 3.0.0 | MIT | Copyright (c) Sindre Sorhus <sindresorhus@gmail.com> (https://sindresorhus.com) | `node_modules/filename-reserved-regex/README.md` |
| `filenamify` | 6.0.0 | MIT | Copyright (c) Sindre Sorhus <sindresorhus@gmail.com> (https://sindresorhus.com) | `node_modules/filenamify/README.md` |
| `fill-range` | 7.1.1 | MIT | Copyright (c) 2014-present, Jon Schlinkert. | `node_modules/fill-range/README.md` |
| `fs-extra` | 11.4.1 | MIT | Copyright (c) 2011-2024 JP Richardson | `node_modules/fs-extra/README.md` |
| `fsevents` | 2.3.3 | MIT | Copyright (C) 2010-2020 by Philipp Dunkel, Ben Noordhuis, Elan Shankar, Paul Miller | `node_modules/fsevents/README.md` |
| `get-caller-file` | 2.0.5 | ISC | Copyright 2018 Stefan Penner | `node_modules/get-caller-file/README.md` |
| `get-east-asian-width` | 1.7.0 | MIT | Copyright (c) Sindre Sorhus <sindresorhus@gmail.com> (https://sindresorhus.com) | `node_modules/get-east-asian-width/README.md` |
| `glob-parent` | 5.1.2 | ISC | Copyright (c) 2015, 2019 Elan Shanker | `node_modules/glob-parent/README.md` |
| `graceful-fs` | 4.2.12 | BlueOak-1.0.0 | Isaac Z. Schlueter, Ben Noordhuis, and contributors (BlueOak licence text has no copyright line) | `node_modules/graceful-fs/README.md` |
| `ignore` | 7.0.17 | MIT | Copyright (c) 2013 Kael Zhang <i@kael.me>, contributors | `node_modules/ignore/README.md` |
| `ini` | 1.3.8 | ISC | Copyright (c) Isaac Z. Schlueter and Contributors | `node_modules/ini/README.md` |
| `ipull` | 3.9.5 | MIT | Copyright (c) 2023 Ido S. | `node_modules/ipull/README.md` |
| `is-extglob` | 2.1.1 | MIT | Copyright (c) 2014-2016, Jon Schlinkert | `node_modules/is-extglob/README.md` |
| `is-fullwidth-code-point` | 5.1.0 | MIT | Copyright (c) Sindre Sorhus <sindresorhus@gmail.com> (https://sindresorhus.com) | `node_modules/is-fullwidth-code-point/README.md` |
| `is-glob` | 4.0.3 | MIT | Copyright (c) 2014-2017, Jon Schlinkert. | `node_modules/is-glob/README.md` |
| `is-interactive` | 2.0.0 | MIT | Copyright (c) Sindre Sorhus <sindresorhus@gmail.com> (https://sindresorhus.com) | `node_modules/is-interactive/README.md` |
| `is-number` | 7.0.0 | MIT | Copyright (c) 2014-present, Jon Schlinkert. | `node_modules/is-number/README.md` |
| `is-unicode-supported` | 2.1.0 | MIT | Copyright (c) Sindre Sorhus <sindresorhus@gmail.com> (https://sindresorhus.com) | `node_modules/is-unicode-supported/README.md` |
| `isexe` | 4.0.0 | BlueOak-1.0.0 | Isaac Z. Schlueter (package author; BlueOak licence text has no copyright line) | `node_modules/isexe/README.md` |
| `js-tokens` | 9.0.1 | MIT | Copyright (c) 2014, 2015, 2016, 2017, 2018, 2019, 2020, 2021, 2022, 2023, 2024 Simon Lydell | `node_modules/js-tokens/README.md` |
| `jsonfile` | 6.2.1 | MIT | Copyright (c) 2012-2015, JP Richardson <jprichardson@gmail.com> | `node_modules/jsonfile/README.md` |
| `lifecycle-utils` | 4.5.2 | MIT | Copyright (c) 2023 Gilad S. | `node_modules/lifecycle-utils/README.md` |
| `lodash.debounce` | 4.0.8 | MIT | Copyright jQuery Foundation and other contributors <https://jquery.org/> | `node_modules/lodash.debounce/README.md` |
| `log-symbols` | 7.0.1 | MIT | Copyright (c) Sindre Sorhus <sindresorhus@gmail.com> (https://sindresorhus.com) | `node_modules/log-symbols/README.md` |
| `loupe` | 3.2.1 | MIT | Copyright (c) 2011-2013 Jake Luer jake@alogicalparadox.com | `node_modules/loupe/README.md` |
| `lowdb` | 7.0.1 | MIT | Copyright (c) 2021 typicode | `node_modules/lowdb/README.md` |
| `magic-string` | 0.30.21 | MIT | Copyright 2018 Rich Harris | `node_modules/magic-string/README.md` |
| `merge2` | 1.4.1 | MIT | Copyright (c) 2014-2020 Teambition | `node_modules/merge2/README.md` |
| `micromatch` | 4.0.8 | MIT | Copyright (c) 2014-present, Jon Schlinkert. | `node_modules/micromatch/README.md` |
| `mimic-function` | 5.0.1 | MIT | Copyright (c) Sindre Sorhus <sindresorhus@gmail.com> (https://sindresorhus.com) | `node_modules/mimic-function/README.md` |
| `minimist` | 1.2.8 | MIT | James Halliday (package author; the MIT licence file has no copyright line) | `node_modules/minimist/README.md` |
| `minipass` | 7.1.3 | BlueOak-1.0.0 | Isaac Z. Schlueter (package author; BlueOak licence text has no copyright line) | `node_modules/minipass/README.md` |
| `minizlib` | 3.1.0 | MIT | Copyright (c) 2017-2023 Isaac Z. Schlueter and Contributors | `node_modules/minizlib/README.md` |
| `ms` | 2.1.3 | MIT | Copyright (c) 2020 Vercel, Inc. | `node_modules/ms/README.md` |

Licence counts: MIT 63 (including qmd), ISC 5, BlueOak-1.0.0 4, Apache-2.0 1.

## Test images for the EmbeddingGemma 2 image path (not in this repo)

No image is committed. `eg2/vision/make_images.py` draws 19 test images with Pillow (charts, rendered text pages, a form, a timetable, a receipt, a slide, shapes, synthetic scenes and edge cases); their text is written for this repo. If scikit-learn is installed, the same script also copies two photos that ship with scikit-learn (`sklearn/datasets/images/`) into `eg2/vision/data/` on your machine, where the image tests and benchmarks use them:

| file | source | licence | attribution, as given in scikit-learn's `sklearn/datasets/images/README.txt` |
|---|---|---|---|
| `sk_china.jpg` (from `china.jpg`) | Flickr, https://www.flickr.com/photos/danielbuechele/6061409035/ | CC BY 2.0 (https://creativecommons.org/licenses/by/2.0/) | "Some rights reserved by danielbuechele"; retrieved 21 August 2011 by Robert Layton |
| `sk_flower.jpg` (from `flower.jpg`) | Flickr, https://www.flickr.com/photos/vultilion/6056698931/ | CC BY 2.0 | the README's attribution line names danielbuechele, while its link points to the Flickr user vultilion; retrieved 21 August 2011 by Robert Layton |

These two photos are not redistributed here; they are read from your scikit-learn installation. Without scikit-learn they are skipped, and the cases that use them are left out.

## Licence texts

For each MIT and ISC source, the copyright line in the table above takes the place of the template's placeholder line (`Copyright (c) <year> <copyright holders>` for MIT, `Copyright <year> <owner>` for ISC).

### MIT

```
MIT License

Copyright (c) <year> <copyright holders>

Permission is hereby granted, free of charge, to any person obtaining a copy of this software and
associated documentation files (the "Software"), to deal in the Software without restriction, including
without limitation the rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is furnished to do so, subject to the
following conditions:

The above copyright notice and this permission notice shall be included in all copies or substantial
portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT
LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO
EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER
IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE
USE OR OTHER DEALINGS IN THE SOFTWARE.
```

### ISC

```
ISC License

Copyright <year> <owner> 

Permission to use, copy, modify, and/or distribute this software for any purpose with or without fee is hereby granted, provided that the above copyright notice and this permission notice appear in all copies.

THE SOFTWARE IS PROVIDED "AS IS" AND THE AUTHOR DISCLAIMS ALL WARRANTIES WITH REGARD TO THIS SOFTWARE INCLUDING ALL IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS. IN NO EVENT SHALL THE AUTHOR BE LIABLE FOR ANY SPECIAL, DIRECT, INDIRECT, OR CONSEQUENTIAL DAMAGES OR ANY DAMAGES WHATSOEVER RESULTING FROM LOSS OF USE, DATA OR PROFITS, WHETHER IN AN ACTION OF CONTRACT, NEGLIGENCE OR OTHER TORTIOUS ACTION, ARISING OUT OF OR IN CONNECTION WITH THE USE OR PERFORMANCE OF THIS SOFTWARE.
```

### BlueOak-1.0.0

```
# Blue Oak Model License

Version 1.0.0

## Purpose

This license gives everyone as much permission to work with
this software as possible, while protecting contributors
from liability.

## Acceptance

In order to receive this license, you must agree to its
rules.  The rules of this license are both obligations
under that agreement and conditions to your license.
You must not do anything with this software that triggers
a rule that you cannot or will not follow.

## Copyright

Each contributor licenses you to do everything with this
software that would otherwise infringe that contributor's
copyright in it.

## Notices

You must ensure that everyone who gets a copy of
any part of this software from you, with or without
changes, also gets the text of this license or a link to
<https://blueoakcouncil.org/license/1.0.0>.

## Excuse

If anyone notifies you in writing that you have not
complied with [Notices](#notices), you can keep your
license by taking all practical steps to comply within 30
days after the notice.  If you do not do so, your license
ends immediately.

## Patent

Each contributor licenses you to do everything with this
software that would otherwise infringe any patent claims
they can license or become able to license.

## Reliability

No contributor can revoke this license.

## No Liability

***As far as the law allows, this software comes as is,
without any warranty or condition, and no contributor
will be liable to anyone for any damages related to this
software or this license, under any kind of legal claim.***
```

### Apache-2.0

The full text is in `LICENSE` at the root of this repo.
