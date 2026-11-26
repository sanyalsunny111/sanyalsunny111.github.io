# Sunny Sanyal Research Blog

🔗 **Live site:** https://sanyalsunny111.github.io/

This is my personal research blog where I write about language models, efficient training, and exploratory ideas —  
from fully **novel** posts 🟥 to **not-so-novel** explorations 🟦.


## Homepage

The homepage has two pages in an academic layout, plus a link to the blog:

| Page | URL | Edit |
| --- | --- | --- |
| About | `/` | `data/about.yml` (bio, sections, footer links) |
| Research | `/research/` | `data/research.yml` (papers, figures, links) |

Text fields in both files accept Markdown. Paper figures live in `static/images/research/` and the portrait in `static/images/profile.jpg`.

The layout is in `layouts/index.html`, `layouts/_default/research.html` and `layouts/partials/academic/`; styles are in `assets/academic/`. The design is adapted from [agarwl.github.io](https://github.com/agarwl/agarwl.github.io) (MIT, see `assets/academic/LICENSE.txt`). Fonts in `static/css/fonts/` keep their own licenses.

Preview locally with `hugo server` (Hugo extended 0.119.0, the version the deploy workflow uses).
