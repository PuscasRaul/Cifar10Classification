;; -*- lexical-binding: t; -*-

(TeX-add-style-hook
 "main"
 (lambda ()
   (TeX-add-to-alist 'LaTeX-provided-class-options
                     '(("article" "11pt")))
   (TeX-add-to-alist 'LaTeX-provided-package-options
                     '(("fontenc" "T1") ("lmodern" "") ("babel" "english" "main=romanian") ("amsmath" "") ("booktabs" "") ("float" "") ("microtype" "") ("tabularx" "") ("graphicx" "") ("geometry" "paperwidth=15cm" "paperheight=23cm" "margin=1.6cm") ("hyperref" "hidelinks")))
   (TeX-run-style-hooks
    "latex2e"
    "sections/Sectiunea1"
    "sections/Atribute"
    "sections/Sectiunea2"
    "sections/Rezultate"
    "article"
    "art11"
    "fontenc"
    "lmodern"
    "babel"
    "amsmath"
    "booktabs"
    "float"
    "microtype"
    "tabularx"
    "graphicx"
    "geometry"
    "hyperref")
   (LaTeX-add-bibliographies
    "references"))
 :latex)

