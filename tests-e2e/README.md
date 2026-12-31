# Integration tests

[The offline chain](test_ngv3_chain.py) takes a synthetic conversation through
claim extraction, lexical grounding, embedding and topic formation.
[The request tests](test_openrouter_seam.py) verify the model request format
with injected responses.

After installing the [test dependencies](../README.md#run-the-offline-tests),
run these checks from the repository root.

```sh
python -m pytest -q tests-e2e/test_ngv3_chain.py tests-e2e/test_openrouter_seam.py
```

The [optional live probes](test_live_openrouter.py) send synthetic prompts to
OpenRouter and may incur charges. They require explicit consent, a live test
opt-in and an API key. Keep credentials out of the checkout.
