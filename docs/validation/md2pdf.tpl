\documentclass[12pt,a4paper]{article}

\usepackage[a4paper,text={16.5cm,25.2cm},centering]{geometry}
\usepackage{fontspec}
\usepackage{unicode-math}
\setmathfont{latinmodern-math.otf}
\setmainfont{DejaVuSerif.ttf}[BoldFont={DejaVuSerif-Bold.ttf}, ItalicFont={DejaVuSerif-Italic.ttf}, BoldItalicFont={DejaVuSerif-BoldItalic.ttf}]
\setsansfont{DejaVuSans.ttf}[BoldFont={DejaVuSans-Bold.ttf}, ItalicFont={DejaVuSans-Oblique.ttf}, BoldItalicFont={DejaVuSans-BoldOblique.ttf}]
\setmonofont{DejaVuSansMono.ttf}[BoldFont={DejaVuSansMono-Bold.ttf}, ItalicFont={DejaVuSansMono-Oblique.ttf}, BoldItalicFont={DejaVuSansMono-BoldOblique.ttf}]
\usepackage{amsmath}
\usepackage{bm}
\usepackage{graphicx}
\usepackage{microtype}
\usepackage{longtable}
\usepackage{booktabs}
\usepackage{pdflscape}
\usepackage{calc}
\usepackage{array}
\usepackage{seqsplit}
\def\tightlist{\setlength{\itemsep}{0pt}\setlength{\parskip}{0pt}}
\usepackage{hyperref}
{{#:tex_deps}}
{{{ :tex_deps }}}
{{/:tex_deps}}
\setlength{\parindent}{0pt}
\setlength{\parskip}{1.2ex}
\setlength{\emergencystretch}{2em}
\providecommand{\emdash}{\text{---}}
\def\endash{\text{--}}
\def\minus{-}
\def\^{\char94}
\def\guillemotleft{\text{<<}}
\def\guillemotright{\text{>>}}

\hypersetup
       {   pdfauthor = { {{{:author}}} },
           pdftitle={ {{{:title}}} },
           colorlinks=TRUE,
           linkcolor=black,
           citecolor=blue,
           urlcolor=blue
       }

{{#:title}}
\title{ {{{ :title }}} }
{{/:title}}

{{#:author}}
\author{ {{{ :author }}} }
{{/:author}}

{{#:date}}
\date{ {{{ :date }}} }
{{/:date}}

{{ :highlight }}
\lstset{
  basicstyle=\ttfamily\footnotesize,
  breaklines=true,
  breakatwhitespace=false,
  columns=fullflexible
}

\begin{document}

{{#:title}}\maketitle{{/:title}}

{{{ :body }}}

\end{document}
