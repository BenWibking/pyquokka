# Use the same release presets and build trees as the native tests.
.PHONY: 1d 2d
1d 2d:
	@echo "Building PyQuokka ($@, editable)..."
	@python -m pip install --quiet --require-virtualenv --no-index --no-deps --no-build-isolation \
		-Ccmake.args=--preset=$@-release -Cbuild-dir=build/$@-release -e .
