% Local PREVIEW stand-in for IEEEtran.cls (conference mode). Not for submission:
% compile paper/main.tex on Overleaf, which ships the real IEEEtran class.
\NeedsTeXFormat{LaTeX2e}
\ProvidesClass{IEEEtran}[2026/12/07 preview stand-in]
\DeclareOption*{}
\ProcessOptions\relax
\LoadClass[10pt,twocolumn,letterpaper]{article}
\RequirePackage[letterpaper,top=0.75in,bottom=1in,left=0.625in,right=0.625in,columnsep=0.2in]{geometry}
\RequirePackage{mathptmx}
\RequirePackage{titlesec}
\RequirePackage[font=footnotesize,labelsep=period]{caption}
\pagestyle{empty}
\renewcommand\thesection{\Roman{section}}
\renewcommand\thesubsection{\Alph{subsection}}
\titleformat{\section}{\centering\scshape\normalsize}{\thesection.}{0.5em}{}
\titleformat{\subsection}{\itshape\normalsize}{\thesubsection.}{0.5em}{}
\titlespacing*{\section}{0pt}{1.2ex}{0.8ex}
\titlespacing*{\subsection}{0pt}{1ex}{0.5ex}
\renewcommand\thetable{\Roman{table}}
\captionsetup[table]{labelsep=newline,justification=centering,textfont=sc}
\newcommand\IEEEoverridecommandlockouts{}
\newcommand\IEEEauthorblockN[1]{{\large #1}\\}
\newcommand\IEEEauthorblockA[1]{{\normalsize\itshape #1}}
\renewcommand\maketitle{\twocolumn[{\centering{\fontsize{22}{26}\selectfont\@title\par}\vspace{1em}{\@author\par}\vspace{1.5em}}]\thispagestyle{empty}}
\renewenvironment{abstract}{\noindent\bfseries\itshape Abstract---\ignorespaces}{\par\medskip}
\newenvironment{IEEEkeywords}{\noindent\bfseries\itshape Index Terms---\ignorespaces}{\par\medskip}
\renewcommand\refname{References}
\renewcommand\section{\@startsection{section}{1}{0pt}{1.2ex}{0.8ex}{\centering\scshape\normalsize}}
\renewcommand\@seccntformat[1]{\csname the#1\endcsname.\hspace{0.5em}}
\let\oldthebibliography\thebibliography
\renewcommand\thebibliography[1]{\oldthebibliography{#1}\footnotesize\setlength\itemsep{0pt}}
