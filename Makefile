.PHONY: help install start stop check

help:
	@echo "make install   install what the studio needs, once (400 MB to download)"
	@echo "make start     start the studio and open its page"
	@echo "make stop      stop the studio"
	@echo "make check     run all the tests, the types and the build"
	@echo
	@echo "To try it with made-up training and scores, for free: make start ARGS=--simulate"

install:
	@studio/start --install-only $(ARGS)
	@echo "Installed. Now: make start"

start:
	@studio/start --browser $(ARGS)

stop:
	@studio/stop $(ARGS)

check:
	@scripts/check --all
	@studio/check
