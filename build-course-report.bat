@echo off
xelatex -interaction=nonstopmode course_report.tex
bibtex course_report
xelatex -interaction=nonstopmode course_report.tex
xelatex -interaction=nonstopmode course_report.tex
