# Paper

* The paper itself is `paper.pdf` at the top level of the repository, where the course guidelines expect it.
* `supplement.pdf` holds twelve further tables (S1 to S12) that the paper refers to.
* `paper.tex` is its source. It contains no result typed by hand: tables come from
  `../tables/*.tex` and the results quoted in the text from `../tables/numbers_*.tex`,
  all written by the notebooks. Figures come from `../figures/`.

## How to compile

The paper uses the SIAM article class, as the course asks. The class file is **not** in
this repository, because its licence does not allow distributing it on its own.

**On Overleaf**

1. Open the SIAM template named in the course rules
   (<https://www.overleaf.com/latex/templates/template-for-siam-journals/cbbdwqgfhrkd>).
2. Upload `paper.tex` and the folders `figures/` and `tables/` to that project,
   keeping the folder names.
3. Set `paper.tex` as the main document and compile.
4. Download the PDF and put it at the top level of the repository as `paper.pdf`.

**On a computer with LaTeX**

1. Put the SIAM class file (`siamart251216.cls`, `siamart220329.cls` or
   `siamart171218.cls`, from the SIAM macro package) into this folder.
2. Run `pdflatex paper.tex` twice from this folder.
3. Copy the new `paper.pdf` to the top level of the repository, replacing the old one.

`supplement.tex` needs no special class: `pdflatex supplement.tex` is enough, on
Overleaf or locally.

`paper.tex` looks for the three class versions in that order and uses the first one it
finds. It looks for figures and tables both in `../figures`, `../tables` (local use) and
in `figures`, `tables` (Overleaf).
