# Metatomic ecosystem regression tests

These tests run models from the metatomic ecosystem (uPET/PET-MAD, FlashMD,
ShiftML, …) that were **exported by previous versions of metatomic**, and check
that they still load and still produce the same outputs.

You can run the tests with:

```bash
tox -e regtests                           # all of them
tox -e regtests -- -k pet-mad-s-v1.5.0    # a single case
```

### Adding a model

`models.json` says *what* to build: the packages a model needs, and the code
that writes it out. Replace `<model-name>` with the name of the model.

```json
"<model-name>": {
    "dependencies": ["upet"],
    "source": "import upet; upet.save_upet(model='pet-mad', size='s', version='1.5.0')"
}
```

The `source` runs in an empty directory and must write exactly one `.pt` file;
its name does not matter.

```bash
python export-models.py --list
python export-models.py <model-name>
python export-models.py <model-name> --relock     # re-resolve the dependencies
```

This creates a virtual environment under `cache/venvs/`, installs the
dependencies in it, runs the ``source``, stores the model in
`build/<sha256>.pt`, and records in `models.lock` the exact version of *every*
package that was installed.

Once a model is in `models.lock`, building it again reuses those pinned versions
rather than resolving them afresh, so the same model can be rebuilt later even
as the upstream projects move on. Pass `--relock` to deliberately move to a
newer set of dependencies.

The next step is to upload the model so it can be used for tests. This requires
write access to the https://huggingface.co/metatensor/metatomic-regtests
repository. The address of the uploaded model is recorded in `models.lock`.

```bash
python export-models.py <model-name> --upload
```

### Adding a test case

Create `references/<case>/input.json`:

```json
{
  "model": "pet-mad-s-v1.5.0",
  "length_unit": "angstrom",
  "systems": [
    {
      "types": [14, ...],
      "positions": [
        [1.0, 2.0, 3.0],
        [...]
      ],
      "cell": [
        [9.0, 0.0, 0.0],
        [0.0, 9.0, 0.0],
        [0.0, 0.0, 9.0]
      ],
      "pbc": [true, false, true]
    }
  ],
  "selected_atoms": null,
  "outputs": {
    "energy": {
      "unit": "eV",
      "sample_kind": "system",
      "gradients": ["positions", "strain"],
      "reference": "energy.mts",
      "rtol": 1e-6,
      "atol": 1e-6
    }
  }
}

```

Then generate the reference outputs:

```bash
python update-references.py --list
python update-references.py <name-of-case>
```

`update-references.py` runs the same engine as the tests
(`metatomic_regtest/engine.py`), but in a virtual environment under
`build/venvs/references/` that holds released versions of metatomic-core and
metatomic-torch from PyPI. The references therefore do not depend on the code
being tested. `references/<case>/references.lock` records the exact version of
every package in that environment, and checksums of `input.json` and of the
reference files; `python update-references.py --check` compares these
checksums with the files, without running any model. As with `models.lock`,
regenerating a case reuses the locked versions, and `--relock` moves it to the
latest release:

```bash
python update-references.py --all --relock
```

To try the reference generation with a version of metatomic that is not
released yet, build a metatomic-torch wheel from this repository and let pip
find it through `PIP_FIND_LINKS`. Build it in an environment that has
metatomic-core and the torch version in `DEPENDENCIES` of
`update-references.py` installed, since the wheel only works with the torch it
was built against. The wheel depends on `../python/metatomic_core` by path, so
pip builds metatomic-core from this repository as well. Do not commit the
`references.lock` files this writes, since they record these local builds
instead of released versions.

```bash
pip install ../python/metatomic_core "torch==2.13.*" metatensor-torch setuptools cmake
pip wheel --no-deps --no-build-isolation ../python/metatomic_torch -w wheels/
PIP_FIND_LINKS=wheels/ python update-references.py <name-of-case> --relock
```
