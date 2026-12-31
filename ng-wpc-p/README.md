# Claim extraction

Use `process_experience` for a turn of conversation and `process_document`
for a document. Both take a synthesizer and return claims with source
references. The [grounding check](src/cognition/ng_wpc_p/grounding.py)
compares claim wording with the supplied source text. Lexical overlap alone
cannot establish that a claim is true.

`IdentitySynthesizer` works offline. The [integration example](../tests-e2e/test_ngv3_chain.py)
also demonstrates how to inject a synthesizer that restates a source, inspect
the grounding result and pass the claims to the engine. Install the `formats`
extra for PDF decoding.
