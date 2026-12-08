;; -*- lexical-binding: t; -*-

(TeX-add-style-hook
 "references"
 (lambda ()
   (LaTeX-add-bibitems
    "cifar"
    "dalaltriggs"
    "bagging"
    "randomforest"
    "featureextraction"))
 '(or :bibtex :latex))

