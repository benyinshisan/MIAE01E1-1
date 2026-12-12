MIAE01 DQN report - arxiv-style edition

Authors: Bowen Chen / 陈博文 2260031814; Kunlong Shen / 沈坤龙 2260031685;
Junhao Huang / 黄俊皓 2260032112.

Open main.tex as the main document in Overleaf and select XeLaTeX.
The source uses TeX Gyre and bundled Noto Serif SC subsets for the author names.
The font subsets retain the SIL Open Font License in fonts/OFL.txt.
Font source: https://github.com/google/fonts/tree/main/ofl/notoserifsc
Local build: latexmk -xelatex main.tex
Alternative (fetches the TeX bundle on first run): tectonic -X compile main.tex

Contents: main.tex, main.bbl, references.bib, arxiv.sty, License.txt, figures/, and fonts/.
The style is the unmodified arxiv.sty from kourgeorge/arxiv-style:
https://github.com/kourgeorge/arxiv-style
Its MIT license is retained in License.txt. Document-specific typography,
headers, captions and author formatting are configured in main.tex.

Figures reproduce the Saturday project's archived experimental results.
The narrative incorporates the team's LivingPong presentation.
