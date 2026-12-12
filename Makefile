PYTHON ?= python3

.PHONY: reproduce figures reports
reproduce:
	$(PYTHON) -m analysis.verify
figures: reproduce
	$(PYTHON) analysis/make_figures.py
	$(PYTHON) followup/plot_families.py build/followup-analysis.json report/figures/followup_families.pdf
	$(PYTHON) analysis/make_report_figures.py
reports: figures
	cd report && pdflatex -interaction=nonstopmode -halt-on-error milestone.tex
	cd report && pdflatex -interaction=nonstopmode -halt-on-error milestone.tex
	cd report && pdflatex -interaction=nonstopmode -halt-on-error final_report.tex
	cd report && pdflatex -interaction=nonstopmode -halt-on-error final_report.tex
